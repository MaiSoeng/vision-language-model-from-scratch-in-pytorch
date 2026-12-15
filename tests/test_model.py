"""Regression tests for the original single-image and batched VLM paths."""

import unittest

import torch

import model


class CaptionBatchTests(unittest.TestCase):
    def setUp(self):
        self.params = model.initialize_vlm_parameters({
            "image_size": 8, "patch_size": 4, "num_image_tokens": 4,
            "d_vision": 12, "d_text": 16,
            "num_vision_heads": 3, "num_decoder_heads": 2,
            "num_vision_layers": 1, "num_decoder_layers": 2,
            "max_text_len": 5, "vocab_size": 10,
        }, seed=42)
        self.images = torch.randn(2, 3, 8, 8)
        self.text = torch.tensor([[2, 3, 4, 0], [2, 5, 6, 7]])

    def encode(self, images):
        return model.encode_image_batch(images, self.params["vision"], self.params["projector"])

    @torch.no_grad()
    def test_matches_single_image_forward(self):
        expected = []
        for image, text in zip(self.images, self.text):
            ids = torch.cat((torch.tensor([1]), text))
            logits = model.vision_language_forward(image, ids, self.params)
            expected.append(logits[4:])  # skip the four image patches

        for n in (1, 2):
            with self.subTest(batch_size=n):
                tokens = self.encode(self.images[:n])
                self.assertEqual(tokens.shape, (n, 4, 16))
                actual = model.decode_caption_batch(tokens, self.text[:n], self.params)
                torch.testing.assert_close(actual, torch.stack(expected[:n]))

    @torch.no_grad()
    def test_future_tokens_do_not_affect_prefix(self):
        tokens = self.encode(self.images)
        full = model.decode_caption_batch(tokens, self.text, self.params)
        prefix = model.decode_caption_batch(tokens, self.text[:, :2], self.params)
        torch.testing.assert_close(full[:, :2], prefix)

    def test_caption_loss_reaches_vision_projector_and_decoder(self):
        tokens = self.encode(self.images)
        logits = model.decode_caption_batch(tokens, self.text[:, :-1], self.params)
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), self.text[:, 1:].flatten(), ignore_index=0
        )
        loss.backward()
        for param in model.collect_parameters(self.params):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
        for param in (
            self.params["vision"]["patch_proj_weight"],
            self.params["vision"]["blocks"][0]["ln1_gamma"],
            self.params["projector"]["w1"],
            self.params["decoder_blocks"][0]["attn"]["wq"],
            self.params["lm_head"]["w_out"],
        ):
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_position_limit_accounts_for_image_placeholder(self):
        tokens = self.encode(self.images)
        too_long = torch.ones(2, 5, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "position embeddings"):
            model.decode_caption_batch(tokens, too_long, self.params)


if __name__ == "__main__":
    unittest.main()
