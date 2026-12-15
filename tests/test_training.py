"""Small, offline checks of the Flickr8k experiment and decoding protocol."""

import unittest
from unittest.mock import patch

import torch

from flickr8k import Split, vocabulary
import model
import train


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.groups = {"x": ["a dog"] * 5, "y": ["a cat"] * 4 + ["a sleepy cat"]}
        self.vocab = vocabulary(self.groups, 2)
        config = {
            "image_size": 8, "patch_size": 4, "num_image_tokens": 4,
            "d_vision": 8, "d_text": 8, "num_vision_layers": 1, "num_decoder_layers": 1,
            "max_text_len": 8, "vocab_size": len(self.vocab),
        }
        self.params = model.initialize_vlm_parameters(config, seed=42)
        self.images = torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8)
        with patch("flickr8k.load_images", return_value=self.images):
            self.split = Split.load(None, self.groups, self.vocab, config, "cpu")

    def test_targets(self):
        v = self.vocab
        self.assertNotIn("sleepy", v)
        self.assertEqual(self.split.lengths.tolist(), [3] * 9 + [4])
        self.assertEqual(self.split.tokens[0].tolist(),
                         [v["<bos>"], v["a"], v["dog"], v["<eos>"], v["<pad>"]])
        self.assertEqual(self.split.tokens[-1, 2].item(), v["<unk>"])

    def test_weighted_loss_and_mismatched_control(self):
        for shift in (0, 1):
            losses = []
            for i, (row, length) in enumerate(zip(self.split.tokens, self.split.lengths)):
                visual = train.encode(self.images[[(i // 5 + shift) % 2]], self.params)
                logits = model.decode_caption_batch(visual, row[None, :length], self.params)
                losses.append(torch.nn.functional.cross_entropy(
                    logits[0], row[1:length + 1], reduction="none"
                ))
            exact = torch.cat(losses).mean().item()
            self.assertAlmostEqual(train.run_epoch(self.split, self.params, 4, offset=shift), exact, places=5)

    def test_greedy_stops_at_eos_and_excludes_special_tokens(self):
        v = self.vocab
        with torch.no_grad():
            head = self.params["lm_head"]
            head["w_out"].zero_()
            head["b_out"][v["<unk>"]] = 100
            head["b_out"][v["<eos>"]] = 10
        self.assertEqual(train.generate(self.images, self.params, v), ["", ""])


if __name__ == "__main__":
    unittest.main()
