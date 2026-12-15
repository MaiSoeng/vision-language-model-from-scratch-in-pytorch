"""Caption one local image with a trained checkpoint."""

import argparse
from pathlib import Path

from PIL import Image
import torch

from flickr8k import pixels
from train import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/flickr8k.pt"))
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with Image.open(args.image) as image:
        rgb = pixels(image, checkpoint["config"]["image_size"])
    inputs = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    print(generate(inputs, checkpoint["params"], checkpoint["vocab"])[0])


if __name__ == "__main__":
    main()
