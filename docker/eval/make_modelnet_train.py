"""Rebuild modelnet40_train_8192pts_fps.dat, which the authors' data folder does not contain.

usage: make_modelnet_train.py <data>/modelnet <repository>/data/ModelNet/modelnet40_normal_resampled

datasets/ModelNetDataset.py makes this file with farthest point sampling (10000 to 8192 points,
random first point) in NumPy, about one second a shape. The same sampling is done here with the
CUDA operator of pointnet2_ops, which starts at point 0, so a random point is moved to the front
first. As a check, the authors' own test file is recomputed from its first points.
"""
import os
import pickle  # nosec B403
import sys
import tarfile

import numpy as np
import torch
from pointnet2_ops import pointnet2_utils

POINTS = 8192


def read_split(archive, lists, split):
    """xyz of all shapes of a split, in the order of the authors' list file."""
    cache = os.path.join(os.path.dirname(archive), "raw_%s.npy" % split)
    with open(os.path.join(lists, "modelnet40_%s.txt" % split)) as handle:
        names = [line.strip() for line in handle if line.strip()]
    if not os.path.exists(cache):
        position = {name: i for i, name in enumerate(names)}
        clouds = np.zeros((len(names), 10000, 3), np.float32)
        found = 0
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = os.path.basename(member.name)[:-4]
                if member.isfile() and name in position:
                    text = tar.extractfile(member).read().replace(b"\n", b",").strip(b", ")
                    clouds[position[name]] = np.array(text.split(b","), dtype=np.float32).reshape(-1, 6)[:, :3]
                    found += 1
        if found != len(names):
            raise RuntimeError("%d of %d shapes found" % (found, len(names)))
        np.save(cache, clouds)
    return names, np.load(cache, mmap_mode="r")


def fps_indices(clouds, first, count=POINTS, batch=32):
    """Farthest point sampling of each cloud, starting at index first[i]."""
    result = []
    for start in range(0, len(clouds), batch):
        part = np.array(clouds[start:start + batch])
        begin = first[start:start + batch]
        rows = np.arange(len(part))
        order = np.tile(np.arange(part.shape[1]), (len(part), 1))
        order[rows, 0], order[rows, begin] = begin, 0
        part = np.take_along_axis(part, order[:, :, None], axis=1)
        index = pointnet2_utils.furthest_point_sample(torch.from_numpy(part).cuda(), count).cpu().numpy()
        result.append(np.take_along_axis(order, index.astype(np.int64), axis=1))
    return np.concatenate(result)


def check_against_authors(archive, lists, folder):
    names, clouds = read_split(archive, lists, "test")
    with open(os.path.join(folder, "modelnet40_test_8192pts_fps.dat"), "rb") as handle:
        points, _ = pickle.load(handle)  # nosec B301
    chosen = range(0, len(names), 25)
    first, same_points = [], 0
    for i in chosen:
        lookup = {row.tobytes(): j for j, row in enumerate(np.asarray(clouds[i]))}
        first.append(lookup.get(np.asarray(points[i][0, :3], np.float32).tobytes(), -1))
        same_points += all(np.asarray(row[:3], np.float32).tobytes() in lookup for row in points[i])
    first = np.array(first)
    subset = np.stack([clouds[i] for i in chosen])
    index = fps_indices(subset, np.maximum(first, 0))
    order, overlap = [], []
    for k, i in enumerate(chosen):
        authors = np.asarray(points[i][:, :3], np.float32)
        order.append((subset[k][index[k]] == authors).all(1).mean())
        ours = {row.tobytes() for row in subset[k][index[k]]}
        overlap.append(np.mean([row.tobytes() in ours for row in authors]))
    # The operator rounds differently from NumPy, so near ties are visited in another order.
    print("[eval] authors' test file: %d of %d checked shapes are made of the public points; the CUDA "
          "sampling picks %.2f %% of the same points (min %.2f %%), %.1f %% at the same position"
          % (same_points, len(first), 100 * np.mean(overlap), 100 * np.min(overlap), 100 * np.mean(order)))


def main():
    folder, lists = sys.argv[1:3]
    target = os.path.join(folder, "modelnet40_train_8192pts_fps.dat")
    archive = os.path.join(folder, "modelnet40_normal_resampled.tar.gz")
    if os.path.exists(target):
        print("[eval] found", target)
        return
    if "--parse-only" in sys.argv:
        for split in ("train", "test"):
            print("[eval] parsed", split, read_split(archive, lists, split)[1].shape)
        return
    check_against_authors(archive, lists, folder)
    names, clouds = read_split(archive, lists, "train")
    with open(os.path.join(lists, "modelnet40_shape_names.txt")) as handle:
        classes = {line.strip(): i for i, line in enumerate(handle)}
    first = np.random.RandomState(0).randint(0, clouds.shape[1], len(names))
    index = fps_indices(clouds, first)
    points = [np.array(clouds[i][index[i]]) for i in range(len(names))]
    labels = [np.array([classes[name.rsplit("_", 1)[0]]], np.int32) for name in names]
    with open(target + ".part", "wb") as handle:
        pickle.dump([points, labels], handle, protocol=4)
    os.replace(target + ".part", target)
    print("[eval] wrote", target, len(points), "shapes")


if __name__ == "__main__":
    main()
