from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from train import (MemmapTokenLoader, autocast_context, choose_device,  # noqa: E402
                   choose_dtype, sha256_file)
from evaluate_loss import SEQUENCES, SEQ_LEN, validation_files  # noqa: E402
from validation_reference import TOKENIZER_SHA256  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("baselines/validation"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=20,
                        help="use the batch size of the reported validation (20)")
    parser.add_argument("--reference", type=Path,
                        help="validation.json from evaluate_loss.py for this checkpoint")
    parser.add_argument("--tolerance", type=float, default=2e-5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    
    val_path, val_sha = validation_files(args.data_dir)
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if device.type == "cpu" and dtype != torch.float32:
        parser.error("CPU evaluation supports --dtype auto or fp32")
    torch.set_float32_matmul_precision("high")
    # Only load self-produced checkpoints
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    if cfg.vocab_size != 32768 or cfg.max_seq_len != SEQ_LEN:
        raise ValueError("Course scoring requires vocabulary 32768 and context 2048")
    cfg.attn_backend = "flash" if device.type == "cuda" else "sdpa"
    cfg.loss_backend = "liger" if device.type == "cuda" else "chunked"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(state["model"], strict=True)
    completed_steps = int(state["step"]) + 1
    tokens_per_step = int(state["schedule"]["tokens_per_step"])
    del state
    model.to(device).eval()
    batch_size = min(args.batch_size, SEQUENCES)
    loader = MemmapTokenLoader(val_path, batch_size, SEQ_LEN, device, seed=1387)

    loader.reset(0)
    weighted_loss, seen, remaining = 0.0, 0, SEQUENCES
    per_sequence = []
    with torch.no_grad():
        while remaining > 0:
            take = min(remaining, loader.batch_size)
            x, y = loader.next_batch(batch_size=take)
            with autocast_context(device, dtype):
                hidden = model._decoder(x)
                batch_loss = model._linear_ce(hidden.reshape(-1, cfg.d_model), y.reshape(-1))
                weighted_loss += float(batch_loss) * take
                for row in range(take):
                    per_sequence.append(float(model._linear_ce(hidden[row], y[row])))
            seen += take
            remaining -= take
            del hidden, batch_loss
    official_style = weighted_loss / seen
    mean_seq = sum(per_sequence) / len(per_sequence)
    if not (math.isfinite(official_style) and all(math.isfinite(v) for v in per_sequence)):
        raise ValueError("Non-finite validation loss")

    checks = {
        "n_sequences_ok": len(per_sequence) == SEQUENCES,
        "mean_matches_official_style": abs(mean_seq - official_style) <= args.tolerance,
    }
    reference_loss = reference_diff = None
    if args.reference:
        ref = json.loads(args.reference.read_text())
        reference_loss = float(ref["loss"])
        reference_diff = official_style - reference_loss
        checks["matches_reference_validation"] = abs(reference_diff) <= args.tolerance
        checks["reference_batch_size_same"] = int(ref.get("batch_size", -1)) == batch_size
    sha = sha256_file(args.checkpoint)
    if args.reference:
        checks["reference_checkpoint_sha_same"] = ref.get("checkpoint_sha256") == sha

    report = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha,
        "step": completed_steps, "training_tokens": completed_steps * tokens_per_step,
        "official_style_loss": official_style, "mean_of_sequences": mean_seq,
        "reference_loss": reference_loss, "reference_diff": reference_diff,
        "checks": checks, "all_checks_passed": all(checks.values()),
        "sequences": SEQUENCES, "sequence_length": SEQ_LEN,
        "sequence_order": "sequence i covers validation tokens [i*2048, (i+1)*2048) "
                          "with targets shifted by one, identical for every checkpoint",
        "validation_sha256": val_sha, "tokenizer_sha256": TOKENIZER_SHA256,
        "batch_size": batch_size, "device": str(device), "dtype": str(dtype),
        "torch_version": torch.__version__,
        "attention_backend": cfg.attn_backend, "loss_backend": cfg.loss_backend,
        "sequence_losses": per_sequence,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    summary = {k: report[k] for k in ("checkpoint", "official_style_loss", "mean_of_sequences",
                                      "reference_loss", "reference_diff", "checks",
                                      "all_checks_passed")}
    print(json.dumps(summary, indent=2))
    if not report["all_checks_passed"]:
        print("CHECK FAILED: see 'checks' above", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
