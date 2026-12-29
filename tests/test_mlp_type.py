from dataclasses import asdict
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import MLP_TYPES, MiniPLE, MiniPLEConfig, ReLU2MLP  # noqa: E402
from muon import MuonAdamW  # noqa: E402
from train import resolve_d_ff  # noqa: E402

REFERENCE_PARAMETERS = 146_496_016  # starter model, docs/BASELINE.md


def tiny_cfg(**overrides):
    values = dict(
        vocab_size=32, max_seq_len=8, n_layers=2, d_model=8, d_ff=16,
        n_heads=2, n_kv_heads=1, head_dim=4, local_window=4,
        attention_pattern="GL", ple_dim=4, attn_backend="sdpa", loss_backend="chunked",
    )
    values.update(overrides)
    return MiniPLEConfig(**values)


class MLPTypeTest(unittest.TestCase):
    def test_full_size_parameter_counts_match_the_starter(self):
        for mlp_type in MLP_TYPES:
            cfg = MiniPLEConfig(mlp_type=mlp_type, d_ff=resolve_d_ff(mlp_type, None))
            self.assertEqual(MiniPLE(cfg).num_parameters(), REFERENCE_PARAMETERS, mlp_type)

    def test_width_rule(self):
        self.assertEqual(resolve_d_ff("relu2", None), 3_072)
        self.assertEqual(resolve_d_ff("silu", None), 3_072)
        self.assertEqual(resolve_d_ff("swiglu", None), 2_048)
        self.assertEqual(resolve_d_ff("swiglu", 1_024), 1_024)

    def test_default_keeps_the_starter_parameters_and_initialisation(self):
        torch.manual_seed(0)
        default = MiniPLE(tiny_cfg())
        torch.manual_seed(0)
        explicit = MiniPLE(tiny_cfg(mlp_type="relu2"))
        mlp_keys = sorted(k for k in default.state_dict() if ".mlp." in k)
        expected = sorted(f"blocks.{i}.mlp.{name}.weight"
                          for i in range(2) for name in ("norm", "fc1", "fc2"))
        self.assertEqual(mlp_keys, expected)
        for (name, a), (_, b) in zip(default.state_dict().items(), explicit.state_dict().items()):
            self.assertTrue(torch.equal(a, b), name)

    def test_hand_computed_outputs(self):
        expected = {
            "relu2": [1.0, 0.0],
            "silu": [0.731059, -0.268941],
            "swiglu": [1.761594, -0.731059],
        }
        for mlp_type, values in expected.items():
            mlp = ReLU2MLP(MiniPLEConfig(d_model=2, d_ff=2, mlp_type=mlp_type))
            with torch.no_grad():
                mlp.norm.weight.fill_(1.0)
                mlp.fc1.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, -1.0]]))
                mlp.fc2.weight.copy_(torch.eye(2))
                if mlp_type == "swiglu":
                    mlp.fc_gate.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 1.0]]))
                out = mlp(torch.tensor([[1.0, 1.0]]))[0].tolist()
            for got, want in zip(out, values):
                self.assertAlmostEqual(got, want, places=4, msg=mlp_type)

    def test_swiglu_gate_is_a_muon_matrix(self):
        model = MiniPLE(tiny_cfg(mlp_type="swiglu"))
        optimizer = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        muon_names = optimizer.param_groups[0]["param_names"]
        gates = [name for name in muon_names if name.endswith(".mlp.fc_gate.weight")]
        self.assertEqual(len(gates), 2)

    def test_forward_and_backward_for_every_type(self):
        for mlp_type in MLP_TYPES:
            torch.manual_seed(0)
            model = MiniPLE(tiny_cfg(mlp_type=mlp_type))
            x = torch.randint(0, 32, (2, 8))
            y = torch.randint(0, 32, (2, 8))
            loss = model(x, y)
            self.assertTrue(torch.isfinite(loss), mlp_type)
            loss.backward()
            for name, p in model.named_parameters():
                if ".mlp." in name:
                    self.assertIsNotNone(p.grad, f"{mlp_type}: {name}")

    def test_old_checkpoint_config_loads_as_relu2(self):
        old = asdict(MiniPLEConfig())
        old.pop("mlp_type")
        self.assertEqual(MiniPLEConfig.from_checkpoint(old).mlp_type, "relu2")

    def test_unknown_mlp_type_is_rejected(self):
        with self.assertRaises(ValueError):
            MiniPLEConfig(mlp_type="gelu").validate()


if __name__ == "__main__":
    unittest.main()
