from pathlib import Path
import sys
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402

REFERENCE_PARAMETERS = 146_496_016  # starter model, docs/BASELINE.md


def tiny_local_model(window):
    torch.manual_seed(0)
    model = MiniPLE(MiniPLEConfig(
        vocab_size=32, max_seq_len=8, n_layers=1, d_model=8, d_ff=16,
        n_heads=2, n_kv_heads=1, head_dim=4, local_window=window,
        attention_pattern="L", ple_dim=4, attn_backend="sdpa", loss_backend="chunked"))
    # The starter zero-initialises out_proj, which would hide attention entirely.
    with torch.no_grad():
        for block in model.blocks:
            nn.init.normal_(block.attn.out_proj.weight, std=0.5)
    return model.eval()


class LocalWindowTest(unittest.TestCase):
    def test_default_window_is_the_starter_value(self):
        self.assertEqual(MiniPLEConfig().local_window, 256)
        saved = sys.argv
        try:
            sys.argv = ["train.py", "--data-dir", "unused"]
            self.assertEqual(train.parse_args().local_window, 256)
        finally:
            sys.argv = saved

    def test_parameter_count_does_not_depend_on_the_window(self):
        for window in (128, 256, 512):
            model = MiniPLE(MiniPLEConfig(local_window=window))
            self.assertEqual(model.num_parameters(), REFERENCE_PARAMETERS, window)

    def test_sdpa_mask_is_the_hand_written_band(self):
        expected = torch.tensor([
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
        ], dtype=torch.bool)
        self.assertTrue(torch.equal(tiny_local_model(2).local_mask[:4, :4], expected))

    def test_tokens_outside_the_window_do_not_reach_a_local_layer(self):
        base = torch.tensor([[1, 2, 3, 4, 5, 6]])
        changed = base.clone()
        changed[0, 1] = 7
        for window, visible in ((2, False), (3, False), (4, True), (5, True)):
            model = tiny_local_model(window)
            with torch.no_grad():
                a = model(base)["logits"][0, 4]
                b = model(changed)["logits"][0, 4]
            self.assertEqual(not torch.allclose(a, b), visible, f"window={window}")


if __name__ == "__main__":
    unittest.main()
