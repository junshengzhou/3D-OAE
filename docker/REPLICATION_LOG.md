---
venue: ICRA
year: 2024
repo: junshengzhou__3D-OAE
url: https://github.com/junshengzhou/3D-OAE
commit: e397bb2
paper: "3D-OAE: Occlusion Auto-Encoders for Self-Supervised Learning on Point Clouds"
languages: Python, C++, CUDA
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/eval/, docker/knn_cuda/
base_image: ubuntu:20.04
gpu_required: "yes"
data: "downloaded: released checkpoints (0.87 GB), ModelNet40 (authors' test file 0.49 GB, public copy of the original 1.7 GB), ShapeNetPart test shapes (public copy, 0.13 GB)"
demo: "authors' test code on the released weights: ModelNet40 classification with and without voting, linear SVM on frozen features, ShapeNetPart segmentation; scores recomputed from saved predictions"
run_command: "docker build -t osrr/junshengzhou__3d-oae:demo . && docker run --rm --init --user $(id -u):$(id -g) -v <data>:/data osrr/junshengzhou__3d-oae:demo python3 docker/eval/fetch_data.py /data && docker run --rm --init --gpus all --shm-size=1g --user $(id -u):$(id -g) -v <data>:/data -v <out>:/out osrr/junshengzhou__3d-oae:demo"
result: partial
result_detail: "released weights: ModelNet40 92.71 % without voting (paper 93.4, which is a voted score), linear SVM 91.70 % (paper 92.3), ShapeNetPart mIoU 85.60 % (paper 85.7); demo FAIL on the first two against limits set beforehand; PCN and ScanObjectNN not tested"
fixes: "KNN_CUDA wheel is 404: exact search in PyTorch; PyTorch 1.10.2+cu113 for THC/THC.h in extensions/emd; pointnet2_ops architecture list set for Pascal to Ampere; open3d 0.9 not on PyPI for Python 3.8: 0.10; training file of ModelNet40 rebuilt; hard-coded PATH/shapenetpart and missing visuals_seg folder"
image_size: 4.9 GB
build_minutes: 18
work_minutes: 160
date: "2026-12-25"
---

## Summary

The released checkpoints were run with the authors' own test code on an NVIDIA Quadro P3000
(Pascal, 6 GB). No network was trained; only the linear SVM of the paper's linear evaluation was
fitted.

| Result | Paper | Here | Limit set before the runs | Verdict |
| --- | --- | --- | --- | --- |
| ModelNet40 classification, plain test (Table II) | 93.4 % | **92.71 %** (2288 of 2468, no spread) | +-0.5 | **FAIL** |
| the same, 10 votes as in the training code | 93.4 % | 92.67 to 93.11 %, mean 92.88 % (8 groups) | none | reported only |
| the same, best of 1 to 9 votes (`--test`) | 93.4 % | 93.19, 93.23, 93.11 % | none | reported only |
| Linear SVM on ModelNet40 (Table I) | 92.3 % | **91.70 %** (3 seeds x 3 fits, 91.41 to 92.18) | +-0.5 | **FAIL** (by 0.1) |
| ShapeNetPart, instance mIoU (Table IV) | 85.7 % | **85.60 %** (85.57 to 85.62) | +-0.3 | pass |
| PCN completion, CD-L1 (Table V) | 6.97 | not tested: the data link needs a captcha | | |
| ScanObjectNN, three variants | 89.16 / 88.64 / 83.17 % | not tested: the data need accepted terms | | |

The weights are the right ones: the plain accuracy is equal to the value stored in the checkpoint
to four decimals (92.7066). The same checkpoint stores 93.3549 as its best *voted* accuracy, so
**the 93.4 % of the paper and the README is a result with test-time voting, on the epoch whose
random votes scored best on the test set** (93.3549 % is 2304 of 2468 shapes). The paper and the
README do not mention voting; voted scores are common in this field. Without it the
released model gives 92.7 %.

The demo ends with `[demo] RESULT: FAIL`, because the plain accuracy misses the limit written
before the first run. The linear SVM misses its limit too, by 0.1 points.
The authors' own single fit per seed gives 92.18, 91.69 and 91.73 % (mean 91.87 %), which would be
inside the limit (91.8); the verdict follows the scoring script, which was written before the runs
and averages three fits per seed.

## Repository

PyTorch code derived from Point-BERT: `main_OAE.py` (pretraining, classification),
`main_OAE_seg.py` (part segmentation), `main_OAE_pcn.py` (completion). Two CUDA extensions are in
the repository (Chamfer distance, EMD); `pointnet2_ops` and `KNN_CUDA` are external. Five of the seven
Google Drive checkpoint links of the README were tried in December 2026 and all five worked.

## Steps

1. **Links.** Checkpoints: online, no login. The authors' ModelNet40 folder on Google Drive now
   holds only the test file; the Tsinghua Cloud link is gone (`Share link ... not found`). The
   training split is needed for the SVM, so the original text files came from the copy
   `Pointcept/modelnet40_normal_resampled-compressed` on Hugging Face, because
   `shapenet.cs.stanford.edu` did not answer.
   - Check of that copy: all 99 test shapes examined (every 25th) of the authors' file consist of
     points of the copy, and the authors' NumPy sampling started at the same point gives the
     authors' 8192 points in the same order for the 4 shapes tried.
2. **ShapeNetPart.** `DATASET.md` has no link for it. The original archive is on the same Stanford
   host, which was down, and its Internet Archive copy returns 404. The 2874 test shapes were read
   by byte ranges out of a public re-upload of the same archive on Kaggle (`mitkir/shapenet`, no
   login needed). Its provenance could not be checked against the original, but the number of
   shapes per category is the standard one, and the mIoU agrees with the one in the checkpoint.
3. **PCN.** The official link (`gateway.infinitescript.com`) asks for a captcha before it gives the
   file, and the Google Drive folders of the PCN and GRNet repositories return 404. Not tested. The
   completion checkpoint stores CD-L1 6.968, F-score 0.810 (its own claim, not a replication).
4. **ScanObjectNN.** Given out after accepting terms: not requested, no mirror used. Not tested.
5. **Pass criterion** written before the first build: the limits of the table above.
   After reading the checkpoints, and before any run, it was clear that A would fail
   (stored 92.71); the limit was not changed.
6. **Image.** Fixes, all inside the Docker files:
   - `KNN_CUDA-0.2-py3-none-any.whl` returns 404 and the GitHub account is gone. `docker/knn_cuda`
     does the same brute-force search with `torch.cdist` and `topk`.
   - `extensions/emd` includes `THC/THC.h`, so PyTorch 1.10.2 with CUDA 11.3 is used.
     First build: `fatal error: cusolverDn.h: No such file or directory`; solved with
     `libcusolver-dev-11-3`.
   - `pointnet2_ops` overwrites `TORCH_CUDA_ARCH_LIST`; the line is removed in the build stage.
   - `open3d==0.9` has no wheel for Python 3.8; 0.10 is used (only the completion metric needs it).
7. **Training split.** `modelnet40_train_8192pts_fps.dat` is rebuilt from the text files with the
   farthest point sampling of `pointnet2_ops` instead of the NumPy loop (about 1 s a shape).
   The operator rounds differently from NumPy, so near ties are visited in another order: in the
   first check only 44.5 % of the points were at the same position in the authors' test file
   (`logs/prepare.log`). The text of this check in `make_modelnet_train.py` was then reworded to
   report the overlap of the point sets as well. It was run later (see "Test of this branch"); the
   training file used here was made by the version before it, with the same sampling code.
8. **Runs.** `docker/eval/run_authors.py` calls `main_OAE.py --test`, `main_OAE_seg.py --test` and
   `runner_OAE_pretrain.validate()` unchanged and records the model outputs with a hook. The SVM
   validation is reachable upstream only from the training loop, so it is called directly, with
   the loaders of the training configuration (batch 256, shuffled, last batch dropped: 9728 of
   9843 training shapes). Batches are passed through the frozen model in pieces of 32 for memory.
   Seeds 0, 1, 2. `docker/eval/summary.py` recomputes all scores from the saved outputs.
9. **Checkpoint keys.** 160 of 160 (classification), 292 of 292 (SSL) and 221 of 221 tensors
   (segmentation) match in name and shape. The `strict=False` load of the segmentation model
   therefore skips nothing.

## Result

```
[demo] cls seed0: 2468 shapes, plain 92.71, votes 1..9 91.82 92.75 92.83 92.83 92.79 93.19 92.95 92.83 92.87, best 93.19
[demo] cls seed1: 2468 shapes, plain 92.71, votes 1..9 91.77 93.23 92.67 93.23 92.79 92.79 93.11 92.79 93.07, best 93.23
[demo] cls seed1: groups of 10 votes 92.95 92.75 92.95 92.67, all 45 votes 93.07
[demo] cls seed2: 2468 shapes, plain 92.71, votes 1..9 92.22 92.83 92.67 92.67 93.11 92.63 92.54 92.91 92.99, best 93.11
[demo] cls seed2: groups of 10 votes 93.03 92.67 92.91 93.11, all 45 votes 92.99
[demo] cls: mean 92.71 (min 92.71, max 92.71, 3 runs), paper 93.4, limit +-0.5: FAIL
[demo] svm seed0: fitted on 9728, tested on 2468 shapes, accuracy 92.18 92.10 91.53
[demo] svm seed1: fitted on 9728, tested on 2468 shapes, accuracy 91.45 91.69 91.65
[demo] svm seed2: fitted on 9728, tested on 2468 shapes, accuracy 91.57 91.41 91.73
[demo] svm: mean 91.70 (min 91.57, max 91.94, 3 runs), paper 92.3, limit +-0.5: FAIL
[demo] seg seed0: 2874 shapes, instance mIoU 85.62, class mIoU 84.03 (authors' IoU); 85.55, 83.47 (standard IoU)
[demo] seg seed1: 2874 shapes, instance mIoU 85.62, class mIoU 84.02 (authors' IoU); 85.49, 83.64 (standard IoU)
[demo] seg seed2: 2874 shapes, instance mIoU 85.57, class mIoU 83.95 (authors' IoU); 85.46, 83.36 (standard IoU)
[demo] seg: mean 85.60 (min 85.57, max 85.62, 3 runs), paper 85.7, limit +-0.3: ok
[demo] RESULT: FAIL
```

The authors' own printouts agree: `[TEST] acc = 92.7066` in the three runs,
`miouI = 0.8562 / 0.8562 / 0.8557`, SVM `acc = 0.9218 / 0.9169 / 0.9173`.

**Voting.** One vote draws 1024 of 1200 points and a random scale and shift. A single vote is worse
than the plain test (91.77 to 92.22 %), 10 votes are about 0.2 points better on average. None of
the 8 groups of 10 votes reached the 93.35 % stored in the checkpoint; that value is the maximum over
the epochs of a noisy score. `main_OAE.py --test` also reports the best of nine votings, chosen on
the test labels.

**Linear SVM.** `LinearSVC` with default settings stops before it converges, so its result depends on
the solver's random state: 10 more fits on the same features give 91.29 to 92.46 % (seed 0,
mean 91.80), 90.68 to 92.22 % (seed 1, mean 91.71) and 91.53 to 92.02 % (seed 2, mean 91.86).
A converged fit gives 91.94, 92.06 and 92.02 %. The checkpoint stores 92.34 %, which is inside this
spread, but the epoch (92 of 300) was also chosen as the best on the test set, so 92.3 % is the
upper end of what the released features give, not the average.

**Segmentation.** The authors' IoU leaves out parts that are not in the ground truth, even when they
were predicted. With the usual definition (absent and not predicted counts 1, predicted but absent
counts 0) the instance mIoU is 85.46 to 85.55 % and the class mIoU 83.36 to 83.64 %.

| IoU (%), seed 0 | aero | bag | cap | car | chair | ear. | guitar | knife | lamp | lap. | motor | mug | pistol | rock. | skate. | table |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper, Table IV | 83.4 | 85.0 | 83.8 | 79.3 | 80.1 | 80.1 | 91.9 | 87.2 | 82.5 | 95.3 | 76.0 | 95.1 | 85.6 | 63.5 | 80.5 | 83.6 |
| Here | 83.2 | 84.2 | 83.6 | 80.0 | **90.0** | 81.2 | 92.0 | 87.3 | 82.9 | 95.3 | 75.4 | 94.4 | 85.7 | 65.3 | 80.7 | 83.5 |

The paper's 80.1 for *chair* is almost certainly a misprint for 90.1: weighted by the number of test
shapes, the row gives 83.2 with 80.1 and 85.6 with 90.1, and the paper states 85.7.

GPU memory: 4.4 GB (classification), 0.9 GB (SVM features), 2.5 GB (segmentation). On this shared
laptop GPU a seed took about 11, 4.5 and 3.5 minutes.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/junshengzhou__3D-OAE.git
cd junshengzhou__3D-OAE
docker build -t osrr/junshengzhou__3d-oae:demo .
mkdir -p <data> <out>
docker run --rm --init --user "$(id -u):$(id -g)" -v <data>:/data \
  osrr/junshengzhou__3d-oae:demo python3 docker/eval/fetch_data.py /data
docker run --rm --init --gpus all --shm-size=1g --user "$(id -u):$(id -g)" \
  -v <data>:/data -v <out>:/out osrr/junshengzhou__3d-oae:demo
```

The download is 3.2 GB. The first run needs a few minutes to unpack ModelNet40 (1.5 GB cache in
`<data>`). One part only: add `bash docker/run_demo.sh prepare`, `cls`, `svm`, `seg` or `summary`;
`-e SEEDS="0"` runs one seed. The exit code is 1 when the result is FAIL, as it is with the limits
used here.

## Limitations / notes

- `partial`: classification without voting and the linear SVM miss the paper's numbers, and completion, ScanObjectNN
  and few-shot learning (no released weights) were not tested.
- Test-set selection: the released classification, SSL and segmentation checkpoints are each the best
  epoch on the test set. This is common in this field, but the numbers are optimistic.
- The k-nearest-neighbour search is a substitute for the lost wheel. It is exact, so only ties can
  differ; the plain accuracy equal to the stored value confirms it.
- The steps were run one by one with the default script (the GPU was shared), not in one single
  `docker run`. Seed 0 of the classification ran before the script also saved the 45 single votes, so
  the 10-vote groups come from seeds 1 and 2.
- The ShapeNetPart and ModelNet40 originals came from third-party copies (steps 1 and 2).
- There is no CPU path: `pointnet2_ops`, the Chamfer and EMD extensions need CUDA.
- Review: the plain accuracy (92.71 %) and the standard-definition segmentation mIoU (85.55, 85.49, 85.46 %) come out the same with separate code.

## Test of this branch

Done on 2026-12-26 on another computer (RTX 3090, 3 CPU cores), with a fresh download of the data and
the weights and the image built from a fresh clone of this branch. The complete demo ran twice as one
command, about 14 minutes each time.

**First run: segmentation failed.** With the scripts as described above, the RTX 3090 gave an instance
mIoU of 84.36, 84.35 and 84.25 % (mean 84.32, limit 85.4 to 86.0: FAIL) and a linear SVM accuracy of
91.46 %. The cause is TF32: PyTorch 1.7 to 1.11 multiplies matrices in this shorter format by default
on RTX 30 cards and later. `square_distance()` in `models/util_models.py` computes
`|a|^2 + |b|^2 - 2ab` with such a product, and the small distances between close points are lost.

| Segmentation on the RTX 3090 | seed 0 | seed 1 | seed 2 |
| --- | --- | --- | --- |
| PyTorch default (TF32 allowed) | 84.36 | 84.35 | 84.25 |
| TF32 off | 85.62 | 85.62 | 85.57 |
| TF32 off only inside `square_distance()` | 85.62 | - | - |
| Quadro P3000 (has no TF32) | 85.62 | 85.62 | 85.57 |

`docker/eval/run_authors.py` now switches TF32 off; `-e TF32=1` keeps the default. No limit was changed.

**Second run, with this change:**

```
[demo] cls: mean 92.71 (min 92.71, max 92.71, 3 runs), paper 93.4, limit +-0.5: FAIL
[demo] svm seed0: fitted on 9728, tested on 2468 shapes, accuracy 92.18 92.10 91.65
[demo] svm seed1: fitted on 9728, tested on 2468 shapes, accuracy 91.49 91.57 91.65
[demo] svm seed2: fitted on 9728, tested on 2468 shapes, accuracy 91.57 91.86 91.73
[demo] svm: mean 91.76 (min 91.57, max 91.98, 3 runs), paper 92.3, limit +-0.5: FAIL
[demo] seg: mean 85.60 (min 85.57, max 85.62, 3 runs), paper 85.7, limit +-0.3: ok
[demo] RESULT: FAIL
```

- **Classification.** 2288 of 2468 shapes in all runs. The 12 groups of 10 votes give 92.67 to 93.11 %.
  Read from the checkpoint: epoch 222, `metrics` 92.7066, `best_metrics` 93.3549. No form of the word
  "vote" is in the text of the paper (arXiv v3), and none was seen in Tables I, II and VIII to XI.
- **Linear SVM.** The authors' single fit gives 92.18, 91.57 and 91.73 % (mean 91.83 %, inside the limit);
  the mean of three fits per seed misses it by 0.04 points.
- **Data copies.** The authors' test file is equal, point by point and in the same order, to their
  sampling of the public text files for all 2468 shapes (99 of them also with their NumPy function; all
  with a faster C version of the same arithmetic).
- **Training file.** The reworded check of `make_modelnet_train.py` was run: `99 of 99 checked shapes
  are made of the public points; the CUDA sampling picks 99.61 % of the same points (min 94.98 %),
  44.5 % at the same position`. So the files differ in the order and in 0.4 % of the points. A training
  file made with the authors' arithmetic (C version, same first points) does not remove the miss:
  mean 91.62 %, single fits 90.96, 91.61 and 91.65 %. A converged
  fit gives 91.90 to 92.06 % with the file of the demo and 91.82 to 92.14 % with this one. The authors' own training file is not available.
- **k-nearest neighbours.** `docker/knn_cuda` was compared with a separate brute-force search in NumPy
  (64 bits), on the CPU and the GPU, with random points and ModelNet40 shapes and both values of
  `transpose_mode`. Shapes and sorted distances agree (largest difference 3e-8). The indices are equal
  for random points and at 99.8 % or more of the positions for ModelNet40; the rest are points at
  practically the same distance. The conventions (0-based index, distance and not its square, shapes)
  are also those in the source of `altaykacan/KNN_CUDA_reborn`, a re-upload of the lost package, which
  was read but not run.
- **Table IV.** The page image shows 80.1 for *chair*. Weighted with the 2874 test shapes (704 chairs),
  the row gives 83.19 with 80.1 and 85.64 with 90.1.
- **Links on this date.** The KNN_CUDA wheel and account: 404. `shapenet.cs.stanford.edu`: no answer
  (time-out). Tsinghua Cloud: "Link does not exist". The ModelNet40 folder on Google Drive: only the
  test file.
