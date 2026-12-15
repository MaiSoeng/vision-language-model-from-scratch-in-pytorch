"""Plot recorded training history and the first six test predictions."""

import csv
import json
from pathlib import Path
from textwrap import fill

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


INK = "#152633"
MUTED = "#50616a"
BLUE = "#204bb5"
ORANGE = "#c55224"


def render(out, images, captions):
    info = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    with (out / "history.csv").open(encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    fig = Figure(figsize=(10, 5), facecolor="white")
    fig.text(.08, .89, "Next-token loss", size=20, weight="bold", color=INK)
    fig.text(.08, .825, "Flickr8k   /   Cross-entropy in nats per target token", color=MUTED, size=12)
    ax = fig.add_axes([.09, .15, .85, .61])
    epochs = [int(r["epoch"]) for r in history]
    for key, name, color in [("train_loss", "Train", BLUE), ("val_loss", "Validation", ORANGE)]:
        ax.plot(epochs, [float(r[key]) for r in history], "o-", lw=2.5, ms=6, c=color, label=name)
    best, val = info["best_epoch"], info["best_val_loss"]
    ax.scatter([best], [val], s=140, color="white", edgecolor=ORANGE, lw=2, zorder=3)
    ax.scatter([best], [val], s=25, color=ORANGE, zorder=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dde3eb")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
    ax.tick_params(labelsize=11, length=0, pad=7, colors=MUTED)
    ax.set_xlabel("Epoch", size=12, color=MUTED, labelpad=9)
    ax.spines[:].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=12, ncol=2)
    fig.text(.94, .89, f"Best validation    {val:.3f}   /   epoch {best}",
             ha="right", color=ORANGE, size=12, weight="bold")
    fig.savefig(out / "loss.png", dpi=160)

    with (out / "predictions.csv").open(encoding="utf-8") as f:
        examples = list(csv.DictReader(f))[:6]
    fig = Figure(figsize=(13, 8.6), facecolor="white")
    fig.text(.035, .92, "What the model sees", size=22, weight="bold", color=INK)
    fig.text(.035, .87, "Flickr8k   /   Test images in file order   /   First of five references shown",
             size=13, color=MUTED)
    for i, row in enumerate(examples):
        x, y = .035 + .485 * (i % 2), .81 - .26 * (i // 2)
        ax = fig.add_axes([x, y - .205, .136, .205])
        ax.imshow(images[i].permute(1, 2, 0).numpy(), interpolation="nearest")
        ax.axis("off")
        for label, text, color, top in [
            ("MODEL", row["prediction"], BLUE, y),
            ("REFERENCE", captions[row["image"]][0], MUTED, y - .114),
        ]:
            fig.text(x + .15, top, label, color=color, weight="bold", size=10, va="top")
            fig.text(x + .15, top - .027, fill(text, width=41), color=INK, size=12, va="top")
    fig.savefig(out / "examples.png", dpi=140)


if __name__ == "__main__":
    import argparse
    from flickr8k import annotations, load_images

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/flickr8k"))
    args = parser.parse_args()
    info = json.loads((args.out / "metrics.json").read_text(encoding="utf-8"))
    refs = annotations(args.data, info["training"]["limit"])["test"]
    images = load_images(args.data, list(refs)[:6], info["model"]["image_size"])
    render(args.out, images, refs)
