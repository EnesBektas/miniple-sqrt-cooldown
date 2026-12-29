from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import COOLDOWN_SHAPES, wsd_lr  # noqa: E402

# The real 3B schedule printed by train.py.
TOTAL, STAGE1, WARMUP = 18_310, 12_817, 62
DECAY = TOTAL - STAGE1  # 5,493 steps; frac = index / 5,492
MID = STAGE1 + 2_746  # frac = 2,746 / 5,492 = 0.5 exactly


def starter_wsd_lr(step, total_steps, stage1_steps, base_lr, warmup_steps):
    """Verbatim copy of the starter's schedule, kept as the regression reference."""
    warmup_steps = max(1, int(warmup_steps))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if step < stage1_steps:
        return base_lr
    decay_steps = max(1, total_steps - stage1_steps)
    decay_index = step - stage1_steps
    if decay_steps == 1:
        return 0.0
    frac = min(1.0, decay_index / (decay_steps - 1))
    return base_lr * (1.0 - frac)


class CooldownShapeTest(unittest.TestCase):
    def test_default_and_linear_match_starter_exactly(self):
        for step in (0, 30, 61, 62, 5_000, STAGE1 - 1, STAGE1, MID, TOTAL - 1):
            expected = starter_wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP)
            self.assertEqual(wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP), expected)
            self.assertEqual(wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP, shape="linear"), expected)

    def test_hand_computed_quarter_point(self):
        # Small schedule with 5 decay steps: step 11 is decay index 1 -> x = 1/4.
        expected = {"linear": 0.75, "1-sqrt": 0.5, "square": 0.5625, "1-square": 0.9375}
        for shape, value in expected.items():
            self.assertAlmostEqual(wsd_lr(11, 15, 10, 1.0, 2, shape=shape), value, places=12)

    def test_hand_computed_midpoint_of_real_schedule(self):
        expected = {"linear": 0.5, "1-sqrt": 1 - 0.5 ** 0.5, "square": 0.25, "1-square": 0.75}
        for shape, value in expected.items():
            self.assertAlmostEqual(wsd_lr(MID, TOTAL, STAGE1, 1.0, WARMUP, shape=shape), value, places=12)

    def test_cooldown_starts_at_one_and_ends_at_zero(self):
        for shape in COOLDOWN_SHAPES:
            self.assertEqual(wsd_lr(STAGE1, TOTAL, STAGE1, 1.0, WARMUP, shape=shape), 1.0)
            self.assertEqual(wsd_lr(TOTAL - 1, TOTAL, STAGE1, 1.0, WARMUP, shape=shape), 0.0)

    def test_cooldown_never_increases(self):
        for shape in COOLDOWN_SHAPES:
            values = [wsd_lr(s, TOTAL, STAGE1, 1.0, WARMUP, shape=shape) for s in range(STAGE1, TOTAL)]
            self.assertEqual(len(values), DECAY)
            for earlier, later in zip(values, values[1:]):
                self.assertLessEqual(later, earlier)

    def test_warmup_and_stable_identical_for_every_shape(self):
        for step in list(range(0, 70)) + [1_000, 9_155, STAGE1 - 1]:
            reference = wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP, shape="linear")
            for shape in COOLDOWN_SHAPES:
                self.assertEqual(wsd_lr(step, TOTAL, STAGE1, 1.0, WARMUP, shape=shape), reference)

    def test_unknown_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            wsd_lr(MID, TOTAL, STAGE1, 1.0, WARMUP, shape="cosine")


if __name__ == "__main__":
    unittest.main()
