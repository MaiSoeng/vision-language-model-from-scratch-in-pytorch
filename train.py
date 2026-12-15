"""Train the tensor-based model on Flickr8k and evaluate the best validation checkpoint."""

import argparse
import csv
import json
import math
from pathlib import Path
import platform
import time

import torch
from torch.nn import functional as F

from flickr8k import Split, annotations, vocabulary
from metrics import corpus_bleu
import model


def model_config(vocab_size):
    return {
        "image_size": 48, "patch_size": 12, "num_image_tokens": 16,
        "d_vision": 64, "d_text": 128, "num_vision_layers": 1, "num_decoder_layers": 2,
        "num_vision_heads": 4, "num_decoder_heads": 4, "max_text_len": 48,
        "vocab_size": vocab_size,
    }


def move_to(tree, device):
    if isinstance(tree, dict):
        return {k: move_to(v, device) for k, v in tree.items()}
    if isinstance(tree, list):
        return [move_to(v, device) for v in tree]
    if torch.is_tensor(tree):
        return tree.detach().to(device).requires_grad_(tree.requires_grad)
    return tree


def encode(images, params):
    inputs = images.float().div_(127.5).sub_(1)
    return model.encode_image_batch(inputs, params["vision"], params["projector"])


def run_epoch(data, params, batch_size, optimizer=None, scheduler=None, offset=0):
    """Return total negative log likelihood divided by the number of scored tokens."""
    training = optimizer is not None
    lengths = data.lengths
    # Bucket similar lengths to keep padding small. Randomize order within and across buckets.
    noise = 3 * torch.rand(len(lengths)) if training else 0
    batches = (lengths + noise).argsort().split(batch_size)
    order = torch.randperm(len(batches)).tolist() if training else range(len(batches))
    total = torch.zeros((), device=data.images.device, dtype=torch.float64)
    with torch.set_grad_enabled(training):
        for i in order:
            indices = batches[i]
            width = int(lengths[indices].max())
            rows = indices.to(data.tokens.device)
            tokens = data.tokens[rows, :width + 1]
            # Each image has five references. A cyclic image offset gives the control.
            images = data.images[(rows // 5 + offset) % len(data.images)]
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model.decode_caption_batch(encode(images, params), tokens[:, :-1], params)
            loss_sum = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1),
                                       ignore_index=0, reduction="sum")
            if training:
                (loss_sum / int(lengths[indices].sum())).backward()
                torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0,
                                               error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            total += loss_sum.detach()
    return total.item() / lengths.sum().item()


@torch.inference_mode()
def generate(images, params, vocab, max_words=24):
    """Decode from pixels and BOS only. Never feed a reference caption at inference."""
    visual = encode(images, params)
    ids = torch.full((len(images), 1), vocab["<bos>"], device=images.device)
    done = torch.zeros(len(images), device=images.device, dtype=torch.bool)
    blocked = [vocab[token] for token in ("<pad>", "<image>", "<bos>", "<unk>")]
    for _ in range(max_words):
        scores = model.decode_caption_batch(visual, ids, params)[:, -1]
        scores[:, blocked] = -torch.inf
        word = scores.argmax(-1).masked_fill(done, vocab["<eos>"])
        ids = torch.cat((ids, word[:, None]), dim=1)
        done |= word.eq(vocab["<eos>"])
        if done.all():
            break
    words = {v: k for k, v in vocab.items()}
    return [" ".join(words[w] for w in row if w != vocab["<eos>"]) for row in ids[:, 1:].tolist()]


def evaluate(test, params, vocab, batch_size, out):
    predictions = []
    for batch in test.images.split(batch_size):
        predictions.extend(generate(batch, params, vocab))
    refs = list(test.captions.values())
    scores = {
        "loss": run_epoch(test, params, batch_size),
        "bleu": corpus_bleu(predictions, refs),
        "unique_captions": len(set(predictions)),
        "shifted_image_loss": run_epoch(test, params, batch_size, offset=1),
        "shifted_image_bleu": corpus_bleu(predictions[1:] + predictions[:1], refs),
    }
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["image", "prediction"])
        writer.writerows(zip(test.captions, predictions))
    return scores


def train(args):
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    splits = annotations(args.data, args.limit)
    vocab = vocabulary(splits["train"], args.min_count)
    config = model_config(len(vocab))
    params = move_to(model.initialize_vlm_parameters(config, seed=args.seed), args.device)
    tensors = model.collect_parameters(params)
    details = {
        "dataset": "Flickr8k", "images": {k: len(v) for k, v in splits.items()},
        "captions_per_image": 5, "model": config, "parameters": sum(p.numel() for p in tensors),
        "training": {k: v for k, v in vars(args).items() if k not in ("data", "out")},
        "python": platform.python_version(), "torch": str(torch.__version__),
    }
    print(json.dumps(details, indent=2), flush=True)
    train_set, dev = [Split.load(args.data, splits[s], vocab, config, args.device)
                      for s in ("train", "dev")]
    print("Training on all references in the selected training split.", flush=True)
    optimizer = torch.optim.AdamW(tensors, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    steps = args.epochs * math.ceil(len(train_set.tokens) / args.batch_size)

    def factor(step):
        progress = step / steps
        if progress < 0.05:
            return min(1, (step + 1) / (0.05 * steps))
        return 0.55 + 0.45 * math.cos(math.pi * (progress - 0.05) / 0.95)

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    best = math.inf
    started = time.monotonic()
    with (out / "history.csv").open("w", encoding="utf-8", newline="") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow(["epoch", "train_loss", "val_loss", "lr_start", "seconds"])
        for epoch in range(1, args.epochs + 1):
            tic = time.monotonic()
            lr = optimizer.param_groups[0]["lr"]
            loss = run_epoch(train_set, params, args.batch_size, optimizer, schedule)
            val = run_epoch(dev, params, args.batch_size)
            if val < best:
                best = val
                details.update(best_epoch=epoch, best_val_loss=val)
                torch.save({"params": move_to(params, "cpu"), "vocab": vocab,
                            "config": config, "epoch": epoch}, out / "best.pt")
            elapsed = time.monotonic() - tic
            log.writerow([epoch, loss, val, lr, round(elapsed, 2)])
            f.flush()
            print(f"Epoch {epoch:2d}  train {loss:.4f}  dev {val:.4f}  {elapsed:.1f}s", flush=True)
    details["training_seconds"] = round(time.monotonic() - started, 2)
    test = Split.load(args.data, splits["test"], vocab, config, args.device)
    details["scored_tokens"] = {
        key: int(data.lengths.sum()) for key, data in zip(splits, (train_set, dev, test))
    }
    details["greedy_max_words"] = 24
    details["test_unknown_words"] = int(test.tokens.eq(vocab["<unk>"]).sum())
    checkpoint = torch.load(out / "best.pt", map_location=args.device, weights_only=True)
    details["test"] = evaluate(test, checkpoint["params"], vocab, args.batch_size, out)
    (out / "metrics.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(details["test"], indent=2), flush=True)
    from report import render
    render(out, test.images.cpu(), test.captions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/flickr8k"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=min(6, torch.get_num_threads()))
    parser.add_argument("--limit", type=int, help="Use the first N sorted train filenames and N//6 per held-out split")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-count", type=int, default=10)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.min_count, args.threads, args.lr) <= 0:
        parser.error("Epochs, batch size, vocabulary threshold, threads and learning rate must be positive")
    if args.limit is not None and not 12 <= args.limit <= 6000:
        parser.error("--limit must be in [12, 6000]")
    train(args)
