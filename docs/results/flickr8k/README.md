# Flickr8k run log

[Training history](history.csv) · [Metrics](metrics.json) · [Predictions](predictions.csv) · [Weights](../../../checkpoints/flickr8k.pt) · [Project overview](../../../README.md)

## Outcome

The lowest validation cross-entropy was **2.873** at epoch **6**. The training loop took 688 seconds on CPU, excluding data loading, final testing and plotting.

![Per-token losses on the training and development splits](loss.png)

Training loss continued to fall after epoch 6 while validation loss ended higher at 2.906. The gap is consistent with overfitting. Only the epoch 6 weights are included here.

| Condition | Test cross-entropy ↓ | BLEU-1 ↑ | BLEU-2 ↑ | BLEU-3 ↑ | BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched | 2.842 | 47.08 | 26.68 | 13.83 | 7.64 |
| Image shifted by one | 3.000 | 42.36 | 21.40 | 10.03 | 5.47 |

With mismatched images the loss increased by 0.159 nats per token. The correct image helps predict the caption, though the model still relies heavily on common word sequences. The shift is one deterministic control with the same weights. This single run gives no uncertainty estimate. The test set yielded 179 distinct predictions, and the most frequent sentence was “a man in a red shirt is sitting on a bench” (82 images).

![First six examples in the published Flickr8k test list](examples.png)

## Data and preprocessing

- [Flickr8k](https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html) by Hodosh, Young and Hockenmaier. [Public archive mirror](https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k).
- The three original filename lists define disjoint splits. The loader joins each filename to its five entries in `Flickr8k.token.txt`. It skips names outside those lists.
- Convert each image to RGB, resize directly to 48 × 48 with bilinear interpolation, then scale pixel values to [−1, 1]. No augmentation.
- Keep lowercase runs of a–z. Map words seen fewer than 10 times in the training captions to `<unk>`. The vocabulary has 1,663 entries including `<pad>`, `<image>`, `<bos>`, `<eos>` and `<unk>`. The test split contains 2,474 unknown word occurrences.

| Split | Images | Captions | Scored tokens including EOS |
| --- | ---: | ---: | ---: |
| Train | 6,000 | 30,000 | 354,339 |
| Validation | 1,000 | 5,000 | 59,625 |
| Test | 1,000 | 5,000 | 59,303 |

## Training recipe

- Python 3.13.5, PyTorch 2.8.0+cpu, NumPy 2.2.6, Pillow 11.3.0, Matplotlib 3.10.3. Six CPU threads. Seed 42. Results can vary across platforms.
- 934,143 trainable parameters. One 64-dimensional vision block with four heads, a two-layer GELU projector, two 128-dimensional decoder blocks with four heads each and a 48-position text table.
- 12 epochs with batches of up to 96 captions, grouped by similar lengths. Optimize all weights with AdamW, betas (0.9, 0.98), weight decay 0.01 and gradient norm clipped to 1. Warm up for 5% of optimizer steps to 0.0015, then cosine decay to 10% of that rate.
- The train curve aggregates losses from successive minibatches before each update. Validation uses the fixed weights at epoch end. Both divide summed negative log likelihood by the number of target tokens. Padding and the visual prefix are excluded. The first target is the first caption word, and the last is EOS.
- The saved checkpoint contains model tensors, configuration, vocabulary and epoch. It supports inference and excludes optimizer state.

## Evaluation

1. Restore the minimum-validation-loss checkpoint. Score the held-out references with teacher forcing. For the control, image `i` is replaced with image `(i + 1) % 1000` in test file order.
2. For generation, encode each image once and start with BOS. Pick the most likely next token after excluding PAD, IMAGE, BOS and UNK, stopping at EOS or 24 words. No reference words enter generation.
3. Compute unsmoothed corpus BLEU with equal weights through each reported order and a closest-reference brevity penalty. Score against all five normalized references without replacing rare reference words. For the control, rotate the generated captions by one to match the image reassignment. [Scoring implementation](../../../metrics.py).
4. Show test rows 1–6 in file order. The plot displays the first reference for each input. [All model outputs](predictions.csv) retain the original image filenames.

## Reproduction

The [training code used for this run](https://github.com/MaiSoeng/vision-language-model-from-scratch-in-pytorch/commit/f977522e67c426d5eb7f1e283ea8e4b175872cd9) is versioned separately from the outputs. From the current repository root, run

```bash
python -m pip install -r requirements.txt
python evaluate.py
python train.py --device cpu --threads 6
```

The evaluation command reloads the published weights and writes `runs/evaluation/test.json` and `runs/evaluation/predictions.csv`. The last command trains a fresh model. The recorded run used the following SHA-256 digests.

| File | SHA-256 |
| --- | --- |
| Flickr8k_text.zip | `4992ddc8110e9aa49da5bf698522b0c8f11c448814a488584ee6bf040e5137e7` |
| Flickr8k_Dataset.zip | `61e4b111d32b24a55b69dafd91f4c3aec07391b7b9217face15dd35d517fe6de` |
| checkpoints/flickr8k.pt | `0dc2a1ceb1694324f72d740c7d0fb62025f526709a47e7278bbbc3bbfa888a53` |
