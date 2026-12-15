# Vision-Language Model from Scratch in PyTorch

[中文说明](README.zh-CN.md) · [Project page](https://maisoeng.github.io/vision-language-model-from-scratch-in-pytorch/) · [Model](model.py) · [Training log](docs/results/flickr8k/history.csv) · [Checkpoint](checkpoints/flickr8k.pt)

How much can a small transformer learn about a photo from its captions? This repository builds a vision transformer, a two-layer projector and a causal text decoder in **62 steps**. You can follow each operation in [`model.py`](model.py), from splitting an image into patches to generating one word at a time. All 934,143 parameters in the Flickr8k experiment start from random initialization or fixed constants. There are no pretrained encoders or language models.

## What the model generates

The following are the first six images in the Flickr8k test list, in order. The thumbnails show the **48 × 48 inputs**. The model sees only the pixels and a start token at inference. The reference below each prediction is one of five human captions.

![Six Flickr8k test inputs with greedy captions and human references](docs/results/flickr8k/examples.png)

In the first photo the model picks up on dogs and snow but misses the second dog. In the pool photo it recognizes the setting and mistakes the swimming dog for a boy.

[All 1,000 predictions](docs/results/flickr8k/predictions.csv) · [Run settings and scores](docs/results/flickr8k/metrics.json) · [Experiment notes](docs/results/flickr8k/README.md)

## Try the model

Use Python 3.10+ in a virtual environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python caption.py path/to/photo.jpg
```

The [bundled weights](checkpoints/flickr8k.pt) include the vocabulary and architecture configuration. Inference runs on CPU without downloading Flickr8k. The checkpoint is trained for short English captions with a fixed `<image> <bos>` prefix. It has no instruction-following or visual question-answering training.

You can also run the five-step toy example and the offline regression tests.

```bash
python scaffold.py
python -m unittest discover -s tests -v
```

## Flickr8k experiment

We used the [Flickr8k release](https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k) with its original **6,000 / 1,000 / 1,000** train, validation and test image lists. Each training epoch uses all 30,000 training captions. Checkpoint selection uses the lowest validation loss across 12 epochs.

![Training and validation cross-entropy for all 12 epochs](docs/results/flickr8k/loss.png)

Training loss fell from 4.325 to 2.274. After epoch 6, validation loss stopped improving and reached 2.906 by epoch 12, a sign of overfitting.

| Test condition | Loss ↓ | BLEU-1 ↑ | BLEU-2 ↑ | BLEU-3 ↑ | BLEU-4 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched image | 2.842 | 47.08 | 26.68 | 13.83 | 7.64 |
| Next image in the test list | 3.000 | 42.36 | 21.40 | 10.03 | 5.47 |

**Does the model use the image?** We kept the captions in place and rotated the images by one position. With mismatched images the loss increased by 0.159 nats per token. The correct image helps predict the caption, though the model still relies heavily on common word sequences. The model generated **179 distinct captions** for 1,000 images. It often reuses common phrases and can invent objects, actions and colors.

Loss is mean next-token cross-entropy in nats with the correct preceding words supplied. BLEU uses the model’s own greedy captions against all five references, on a 0–100 scale. The best validation loss was **2.873** at epoch **6**. [See the evaluation protocol](docs/results/flickr8k/README.md).

### Reproduce the run

```bash
python train.py --device cpu --threads 6
python caption.py path/to/photo.jpg --checkpoint runs/flickr8k/best.pt
```

The first run downloads two ZIP files (about 1.1 GB total) to `data/`. You can also place `Flickr8k_text.zip` and `Flickr8k_Dataset.zip` there yourself. Training writes the best weights, per-epoch history, metrics, predictions and figures to `runs/flickr8k/`. The published run stays in [`docs/results/flickr8k/`](docs/results/flickr8k/).

- **Evaluate without training** — `python evaluate.py` uses the bundled weights and the full test split. Results go to `runs/evaluation/`.
- **Quick training check** — `python train.py --limit 120 --epochs 2 --out runs/small` uses 120 training images and 20 each for validation and test. It still needs the dataset.
- **CUDA** — with a compatible PyTorch installation, `python train.py` selects CUDA when available. The published run used CPU.
- **Replot** — `python report.py --out docs/results/flickr8k` reads the saved logs and Flickr8k files. This regenerates the two published PNGs.

## How a picture becomes a sentence

```mermaid
flowchart LR
    A["RGB image"] --> B["16 patches + CLS"]
    B --> C["Vision transformer"]
    C --> D["Drop CLS · project to 128"]
    D --> E["16 visual tokens"]
    F["BOS + previous words"] --> G["Causal decoder"]
    E --> G
    G --> H["Next word"]
```

| Steps in [model.py](model.py) | What to look for |
| --- | --- |
| 01–06 | Split a 48 × 48 image into 12 × 12 patches. Add a class token and learned positions. |
| 07–19 | Compute queries, keys, values, scaled dot products and multi-head attention. |
| 20–29 | Combine GELU, layer normalization and residual connections in a pre-norm ViT. |
| 30–33 | Drop the class token and project each patch from 64 to 128 dimensions. |
| 34–41 | Build the vocabulary, embed words and replace the image placeholder with visual tokens. |
| 42–48 | Apply the causal mask, two decoder blocks and a vocabulary projection. |
| 49–56 | Shift the targets, compute masked loss and generate with greedy or top-k decoding. |
| 57–62 | Initialize tensor parameters, compute gradients and run the educational SGD loop. |

[`scaffold.py`](scaffold.py) uses the original single-image loop. [`train.py`](train.py) batches the same encoder, projector and decoder, then uses PyTorch AdamW and cross-entropy for the dataset run. The [tests](tests/) compare the two forward paths and check causal masking, gradients, padding and multi-reference BLEU.

## Credits

Built by [MaiSoeng](https://github.com/MaiSoeng) through [Deep-ML](https://deep-ml.com). Flickr8k was introduced by Micah Hodosh, Peter Young and Julia Hockenmaier in [*Framing Image Description as a Ranking Task*](https://doi.org/10.1613/jair.3994) (2013). The example thumbnails and reference captions come from that dataset. The source archives are excluded from Git.
