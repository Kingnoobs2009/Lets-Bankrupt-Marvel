"""Explicitly fetch a registered pretrained checkpoint and verify its SHA256."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural.model_registry import MODELS, fetch_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=list(MODELS))
    parser.add_argument('--directory', type=Path, default=Path('models'))
    args = parser.parse_args(argv)
    receipt = fetch_model(args.model, args.directory)
    print(json.dumps(receipt, indent=2))
    return receipt


if __name__ == '__main__':
    main()
