"""Load the Flickr8k splits and prepare caption targets without fitting on held-out data."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from model import build_token_vocabulary


RELEASE = "https://github.com/jbrownlee/Datasets/releases/download/Flickr8k"
SPLITS = {"train": 6000, "dev": 1000, "test": 1000}


def archive(root, filename):
    root.mkdir(exist_ok=True, parents=True)
    path = root / filename
    if not path.is_file() or path.stat().st_size == 0:
        print(f"Downloading {filename} to {root} ...", flush=True)
        temporary = path.with_suffix(".part")
        urlretrieve(f"{RELEASE}/{filename}", temporary)
        with ZipFile(temporary) as downloaded:
            if not downloaded.namelist():
                raise ValueError(f"Empty archive from {RELEASE}/{filename}")
        temporary.replace(path)
    return ZipFile(path)


def annotations(root, limit=None):
    """Keep each image and all five captions in the original split."""
    with archive(root, "Flickr8k_text.zip") as z:
        captions = defaultdict(list)
        for line in z.read("Flickr8k.token.txt").decode().splitlines():
            key, text = line.split("\t")
            words = re.findall("[a-z]+", text.lower())
            captions[key.split("#")[0]].append(" ".join(words))
        splits = {}
        seen = set()
        for split, count in SPLITS.items():
            names = z.read(f"Flickr_8k.{split}Images.txt").decode().split()
            if len(set(names)) != count or seen.intersection(names):
                raise ValueError(f"Invalid or overlapping {split} image list")
            seen.update(names)
            if limit is not None:
                names = sorted(names)[:limit if split == "train" else max(1, limit // 6)]
            splits[split] = {name: captions[name] for name in names}
            if any(len(group) != 5 for group in splits[split].values()):
                raise ValueError(f"Missing captions in {split}")
    return splits


def vocabulary(train, min_count):
    counts = Counter(word for group in train.values() for text in group for word in text.split())
    return build_token_vocabulary(["<bos> <eos> <unk>"] +
                                  [word for word, n in counts.items() if n >= min_count])


def pixels(image, size):
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return np.array(resized)


def load_images(root, names, size):
    """Read only the requested RGB images. Never unpack arbitrary archive paths."""
    images = np.empty((len(names), size, size, 3), dtype=np.uint8)
    directory = root / "Flicker8k_Dataset"
    if directory.is_dir():
        for i, name in enumerate(names):
            with Image.open(directory / name) as img:
                images[i] = pixels(img, size)
    else:
        with archive(root, "Flickr8k_Dataset.zip") as z:
            for i, name in enumerate(names):
                with Image.open(BytesIO(z.read(f"Flicker8k_Dataset/{name}"))) as img:
                    images[i] = pixels(img, size)
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()


@dataclass
class Split:
    images: torch.Tensor
    tokens: torch.Tensor
    lengths: torch.Tensor
    captions: dict

    @classmethod
    def load(cls, root: Path, captions, vocab, config, device):
        images = load_images(root, captions, config["image_size"])
        # Rows are image-major. Five consecutive rows point to the same image.
        rows = []
        for group in captions.values():
            for caption in group:
                ids = [vocab.get(word, vocab["<unk>"]) for word in caption.split()]
                rows.append(torch.tensor([vocab["<bos>"], *ids, vocab["<eos>"]]))
        tokens = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=vocab["<pad>"])
        if tokens.size(1) > config["max_text_len"]:
            raise ValueError("Increase max_text_len to fit the captions")
        lengths = (tokens != vocab["<pad>"]).sum(1) - 1
        return cls(images.to(device), tokens.to(device), lengths, captions)
