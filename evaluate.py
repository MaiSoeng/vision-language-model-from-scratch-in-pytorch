"""Re-evaluate the published Flickr8k checkpoint without retraining."""

import argparse
import json
from pathlib import Path

import torch

from flickr8k import annotations, Split
from train import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/flickr8k.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    args = parser.parse_args()

    torch.set_num_threads(min(6, torch.get_num_threads()))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    captions = annotations(args.data)["test"]
    test = Split.load(args.data, captions, checkpoint["vocab"], checkpoint["config"], "cpu")
    args.out.mkdir(exist_ok=True, parents=True)
    scores = evaluate(test, checkpoint["params"], checkpoint["vocab"], 96, args.out)
    summary = json.dumps(scores, indent=2)
    (args.out / "test.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
