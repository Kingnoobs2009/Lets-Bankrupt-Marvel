"""Process a single shot from an NPZ containing frames, shot_ids and mask tensors."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from cinemarestore.publish import publish_new


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "input", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--model", default="vrt-gopro")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists")

    try:
        import torch

        from neural.adapter import REGISTRY, load, restore
    except ImportError as error:
        parser.error(f"Install cinemarestore[neural] to run VRT ({error})")
    if args.model not in REGISTRY:
        parser.error(f"unknown model, choose from {', '.join(REGISTRY)}")

    torch.set_num_threads(args.threads)
    net = load(args.model, args.source, args.weights)
    with np.load(args.input, allow_pickle=False) as data:
        fields = [torch.from_numpy(data[key]) for key in ("frames", "shot_ids", "mask")]
    out, _ = restore(net, *fields, spec=REGISTRY[args.model])
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "output.npz"
        np.savez_compressed(
            staged,
            frames=out.numpy(),
            shot_ids=fields[1].numpy(),
            confidence_status="unknown",
            model=args.model,
        )
        publish_new((staged, args.output))


if __name__ == "__main__":
    main()
