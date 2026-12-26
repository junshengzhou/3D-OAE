"""Run the authors' own test code on the released weights and save what it predicts.

usage: run_authors.py cls|svm|seg --ckpt FILE --out DIR [--seed N]

cls   main_OAE.py --test (plain accuracy, then the authors' voting)
svm   tools/runner_OAE_pretrain.validate() (linear SVM on frozen features); the upstream
      main_OAE.py reaches it only from the training loop, so it is called directly here
seg   main_OAE_seg.py --test (ShapeNetPart)

The current directory must be a writable copy of the repository. No network is trained.
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np
import torch

CONFIGS = {
    "cls": "cfgs/ModelNet_models/Transformer_1k.yaml",
    "svm": "cfgs/SSL_models/Point-OAE_2k.yaml",
    "seg": "cfgs/ShapeNetPart_models/Transformer_seg.yaml",
}


def describe_checkpoint(path, model, out_dir):
    """Compare the keys of the checkpoint and the model, and copy its stored metrics."""
    ckpt = torch.load(path, map_location="cpu")  # nosec B614 (the released checkpoints)
    weights = {k.replace("module.", ""): v for k, v in ckpt["base_model"].items()}
    own = model.state_dict()
    report = {
        "file": os.path.basename(path),
        "epoch": ckpt.get("epoch"),
        "metrics": str(ckpt.get("metrics")),
        "best_metrics": str(ckpt.get("best_metrics")),
        "tensors_in_checkpoint": len(weights),
        "tensors_in_model": len(own),
        "missing_in_checkpoint": sorted(set(own) - set(weights)),
        "unexpected_in_checkpoint": sorted(set(weights) - set(own)),
        "shape_mismatch": sorted(k for k in set(own) & set(weights) if own[k].shape != weights[k].shape),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    with open(os.path.join(out_dir, "checkpoint.json"), "w") as handle:
        json.dump(report, handle, indent=1)
    print("[eval] checkpoint", json.dumps(report))


def authors_main(args, module, extra):
    """Call main() of the authors' script with a hook that records the model output."""
    sys.argv = [module + ".py", "--config", CONFIGS[args.mode], "--test", "--ckpts", args.ckpt,
                "--seed", str(args.seed), "--num_workers", "2", "--exp_name", "seed%d" % args.seed] + extra
    from tools import builder
    outputs = []
    build = builder.model_builder

    def build_and_record(config):
        model = build(config)
        describe_checkpoint(args.ckpt, model, args.out)
        if args.mode == "cls":
            model.register_forward_hook(lambda _m, _i, out: outputs.append(out.detach().cpu().numpy()))
        return model

    builder.model_builder = build_and_record
    importlib.import_module(module).main()
    return outputs


def run_cls(args):
    from datasets import ModelNetDataset
    datasets = []
    init = ModelNetDataset.ModelNet.__init__

    def init_and_record(self, config):
        init(self, config)
        datasets.append(self)

    ModelNetDataset.ModelNet.__init__ = init_and_record
    outputs = authors_main(args, "main_OAE", [])
    labels = np.array([int(x[0]) for x in datasets[0].list_of_labels])
    # One pass over the test set is ceil(n / 64) batches; voting with t votes calls the model
    # t times for each batch in turn.
    batches = -(-len(labels) // 64)
    passes, position = [], 0
    for times in [1] + list(range(1, 10)):
        block = outputs[position:position + batches * times]
        position += batches * times
        passes.append(np.concatenate([np.mean(block[b * times:(b + 1) * times], axis=0) for b in range(batches)]))
    if position != len(outputs):
        raise RuntimeError("unexpected number of forward passes: %d" % len(outputs))
    logits = np.stack(passes)
    # The 45 single votes as well: vote v of batch b, for the spread of the voted accuracy.
    single, position = [], batches
    for times in range(1, 10):
        block = outputs[position:position + batches * times]
        position += batches * times
        single += [np.concatenate(block[v::times]) for v in range(times)]
    np.savez_compressed(os.path.join(args.out, "cls.npz"), logits=logits, labels=labels, single=np.stack(single))


class Recorder(torch.nn.Module):
    """Pass large batches through the frozen model in small pieces and keep the features."""

    def __init__(self, model, piece=32):
        super().__init__()
        self.model, self.piece, self.features = model, piece, []

    def forward(self, points, noaug=True):
        out = torch.cat([self.model(p, noaug=noaug) for p in points.split(self.piece)])
        self.features.append(out.cpu().numpy())
        return out


def run_svm(args):
    from tools import builder, runner_OAE_pretrain
    from utils import misc
    from utils.config import cfg_from_yaml_file
    from utils.logger import get_root_logger
    logger = get_root_logger(name="svm")
    config = cfg_from_yaml_file(CONFIGS["svm"])
    # As in main_OAE.py: both ModelNet40 loaders use twice total_bs (256), and the training
    # loader shuffles and drops the last incomplete batch.
    config.dataset.val.others.bs = config.total_bs * 2
    config.dataset.extra_train.others.bs = config.total_bs * 2
    misc.set_random_seed(args.seed)
    options = argparse.Namespace(distributed=False, num_workers=2, local_rank=0, log_name="svm")
    _, train_loader = builder.dataset_builder(options, config.dataset.extra_train)
    _, test_loader = builder.dataset_builder(options, config.dataset.val)
    model = builder.model_builder(config.model)
    describe_checkpoint(args.ckpt, model, args.out)
    builder.load_model(model, args.ckpt, logger=logger)
    model = Recorder(model.cuda())
    labels = []
    fit = runner_OAE_pretrain.evaluate_svm

    def fit_and_record(train_x, train_y, test_x, test_y):
        labels.extend([train_y, test_y])
        return fit(train_x, train_y, test_x, test_y)

    runner_OAE_pretrain.evaluate_svm = fit_and_record
    runner_OAE_pretrain.validate(model, train_loader, test_loader, 0, None, options, config, logger=logger)
    features = np.concatenate(model.features)
    count = len(labels[0])
    np.savez_compressed(os.path.join(args.out, "svm.npz"), train_x=features[:count], train_y=labels[0],
                        test_x=features[count:], test_y=labels[1])


def run_seg(args):
    os.makedirs("visuals_seg", exist_ok=True)
    authors_main(args, "main_OAE_seg", [])
    from datasets.ShapeNetPart import PartNormalDataset
    data = PartNormalDataset(npoints=2048, split="test", normalize=False)
    names = [os.path.relpath(path, data.root) for _, path in data.datapath]
    np.savez_compressed(os.path.join(args.out, "seg.npz"), pred=np.load("visuals_seg/preds.npy").astype(np.uint8),
                        truth=np.load("visuals_seg/gts.npy").astype(np.uint8), names=np.array(names),
                        category=np.array([data.classes[cat] for cat, _ in data.datapath]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=sorted(CONFIGS))
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, os.getcwd())
    # From the RTX 30 series on, PyTorch 1.7 to 1.11 multiplies matrices in the short TF32 format by
    # default. square_distance() of models/util_models.py then loses the nearest neighbours of close
    # points, and the segmentation mIoU drops from 85.6 to 84.3. TF32=1 keeps the default.
    tf32 = os.environ.get("TF32", "0") == "1"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    print("[eval] TF32", "allowed" if tf32 else "off")
    {"cls": run_cls, "svm": run_svm, "seg": run_seg}[args.mode](args)
    print("[eval] peak GPU memory %.2f GB" % (torch.cuda.max_memory_allocated() / 2 ** 30))


if __name__ == "__main__":
    main()
