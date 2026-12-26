"""Download the released checkpoints and the test data into <data>.

usage: python3 docker/eval/fetch_data.py <data> [ckpts] [modelnet] [shapenetpart] [pcn_ckpt]

ckpts         Google Drive files of the README (ModelNet40, SSL, ShapeNetPart), 0.87 GB
modelnet      authors' modelnet40_test_8192pts_fps.dat (Google Drive) and the original
              ModelNet40 text files (1.7 GB, needed for the training split of the linear SVM)
shapenetpart  the 2874 test shapes and the split lists, read by HTTP ranges out of a copy of
              shapenetcore_partanno_segmentation_benchmark_v0_normal.zip
pcn_ckpt      completion checkpoint, 0.58 GB (not used by the demo: its data need a captcha)

Only the Python standard library is used. An interrupted download is resumed.
"""
import concurrent.futures
import http.client
import io
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib

DRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
CKPTS = {
    "ckpts/Transformer_ft.pth": ("1LIyayrmyCppBu8jmVmA69bAhDWelASnw", 262651445),
    "ckpts/3D-OAE-2k.pth": ("1_s4mi-oKY21nOG7c9ZgNuwNJwH_2QfS_", 279114959),
    "ckpts/Transformer_seg.pth": ("1vdxFZmHbwucjdILmPftqO7YlUuIW70Er", 325287137),
}
PCN_CKPT = {"ckpts/Transformer_pointr.pth": ("1gCud4WI_zhVkuCXCIbiyKK4wx2yso66H", 575683105)}
TEST_DAT = {"modelnet/modelnet40_test_8192pts_fps.dat": ("13iIwx4_TCok1_Aq9qHN7EvbvTdVm8OJ3", None)}
# The original host (shapenet.cs.stanford.edu) did not answer in December 2026.
MODELNET_URL = ("https://huggingface.co/datasets/Pointcept/modelnet40_normal_resampled-compressed/"
                "resolve/main/modelnet40_normal_resampled.tar.gz")
MODELNET_SIZE = 1700496277
PART_URL = "https://www.kaggle.com/api/v1/datasets/download/mitkir/shapenet"
PART_ROOT = "shapenetcore_partanno_segmentation_benchmark_v0_normal"
ERRORS = (urllib.error.URLError, http.client.HTTPException, OSError)


def open_url(url, headers=None):
    if not url.startswith("https://"):
        raise ValueError("only https is allowed: " + url)
    request = urllib.request.Request(url, headers=headers or {})
    return urllib.request.urlopen(request, timeout=60)  # nosec B310


def remote_size(url):
    with open_url(url, {"Range": "bytes=0-0"}) as reply:
        return int(reply.headers["Content-Range"].split("/")[1])


def download(url, path, size=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    size = size or remote_size(url)
    for attempt in range(20):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == size:
            print("ok", path, size, flush=True)
            return
        try:
            with open_url(url, {"Range": "bytes=%d-" % have}) as reply, open(path, "ab") as out:
                if reply.status != 206:
                    raise OSError("server ignored the byte range")
                while True:
                    block = reply.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
        except ERRORS as error:
            print("retry %d of %s: %s" % (attempt + 1, path, error), flush=True)
            time.sleep(5)
    raise RuntimeError("could not download " + url)


class RemoteFile(io.RawIOBase):
    """Seekable read-only view of a file on a server that supports byte ranges."""

    def __init__(self, url):
        super().__init__()
        with open_url(url, {"Range": "bytes=0-0"}) as reply:
            self.url = reply.geturl()
            self.size = int(reply.headers["Content-Range"].split("/")[1])
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def fetch(self, start, count):
        for attempt in range(8):
            try:
                with open_url(self.url, {"Range": "bytes=%d-%d" % (start, start + count - 1)}) as reply:
                    return reply.read()
            except ERRORS:
                time.sleep(2 * attempt + 1)
        raise RuntimeError("range request failed")

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        data = self.fetch(self.position, count)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def read_member(remote, info):
    extra_room = 1024
    count = min(30 + extra_room + info.compress_size, remote.size - info.header_offset)
    raw = remote.fetch(info.header_offset, count)
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    start = 30 + name_len + extra_len
    data = raw[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        raise RuntimeError("CRC error in " + info.filename)
    return data


def fetch_part(data_dir):
    root = os.path.join(data_dir, "shapenetpart", PART_ROOT)
    remote = RemoteFile(PART_URL)
    members = {i.filename: i for i in zipfile.ZipFile(io.BufferedReader(remote, 1 << 20)).infolist()}

    def save(name):
        path = os.path.join(root, name)
        if not os.path.exists(path):
            data = read_member(remote, members[PART_ROOT + "/" + name])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path + ".part", "wb") as out:
                out.write(data)
            os.replace(path + ".part", path)

    save("synsetoffset2category.txt")
    for split in ("train", "val", "test"):
        save("train_test_split/shuffled_%s_file_list.json" % split)
    with open(os.path.join(root, "train_test_split/shuffled_test_file_list.json")) as handle:
        shapes = [entry.split("/", 1)[1] + ".txt" for entry in json.load(handle)]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for done, _ in enumerate(pool.map(save, shapes), 1):
            if done % 500 == 0:
                print("ShapeNetPart: %d of %d test shapes" % (done, len(shapes)), flush=True)
    print("ok", root, len(shapes), "test shapes")


def main():
    data_dir = sys.argv[1]
    parts = sys.argv[2:] or ["ckpts", "modelnet", "shapenetpart"]
    drive = {}
    if "ckpts" in parts:
        drive.update(CKPTS)
    if "pcn_ckpt" in parts:
        drive.update(PCN_CKPT)
    if "modelnet" in parts:
        drive.update(TEST_DAT)
    for name, (file_id, size) in drive.items():
        download(DRIVE.format(file_id), os.path.join(data_dir, name), size)
    if "modelnet" in parts:
        download(MODELNET_URL, os.path.join(data_dir, "modelnet/modelnet40_normal_resampled.tar.gz"), MODELNET_SIZE)
    if "shapenetpart" in parts:
        fetch_part(data_dir)


if __name__ == "__main__":
    main()
