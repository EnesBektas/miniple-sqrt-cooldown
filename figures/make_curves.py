
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGET = 3.0082439556717873
TOKENS_PER_STEP = 163_840
MIX_START = 9_155 * TOKENS_PER_STEP / 1e9      # data mixture changes (1.5B tokens)
COOLDOWN_START = 12_817 * TOKENS_PER_STEP / 1e9  # stable phase ends (2.1B tokens)
END = 18_310 * TOKENS_PER_STEP / 1e9

RUN_IDS = {
    "referans_tekrar": "ref-repro", "aday_sqrt": "sqrt-full",
    "kontrol_linear": "s1337-linear", "aday_sqrt_dal": "s1337-1sqrt",
    "ablation_square": "s1337-square", "ablation_1square": "s1337-1square",
    "tohum1338_256": "s1338-linear", "tohum1338_sqrt_dal": "s1338-1sqrt",
    "tohum1338_1square_dal": "s1338-1square", "swiglu_aday": "ffn-swiglu",
    "silu_ablation": "ffn-silu", "pencere_128": "win128-s1337",
    "pencere_512": "win512-s1337", "tohum1338_512": "win512-s1338",
}
# categorical slots in fixed order (validated: adjacent CVD dE >= 11.8, light surface)
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SHAPES = [  # (shape, color, label)
    ("linear", C1, "linear (control)"),
    ("1-sqrt", C2, "1 − √x (proposed)"),
    ("square", C3, "(1 − x)² (ablation)"),
    ("1-square", C4, "1 − x² (ablation)"),
]
SHAPE_RUNS = {1337: {"linear": "s1337-linear", "1-sqrt": "s1337-1sqrt",
                     "square": "s1337-square", "1-square": "s1337-1square"},
              1338: {"linear": "s1338-linear", "1-sqrt": "s1338-1sqrt",
                     "1-square": "s1338-1square"}}
SOURCE = {"s1337-linear": "sqrt-full", "s1337-1sqrt": "sqrt-full", "s1337-square": "sqrt-full",
          "s1337-1square": "sqrt-full", "s1338-1sqrt": "s1338-linear",
          "s1338-1square": "s1338-linear"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 220,
    "lines.linewidth": 1.6,
})


def load(root):
    curves = {}
    for m in root.rglob("metrics.jsonl"):
        rid = RUN_IDS.get(m.parent.name)
        if not rid or "baselines" in m.parts:
            continue
        pts = []
        for line in m.read_text().splitlines():
            r = json.loads(line)
            if r.get("event") == "validation":
                pts.append((r["step"], r["tokens"], r["loss"]))
        curves[rid] = sorted(pts)
    return curves


def full_curve(curves, rid):
    """Branches share the stable phase with their source run: prepend it."""
    own = curves[rid]
    src = SOURCE.get(rid)
    if not src:
        return [(s, t, l, "own") for s, t, l in own]
    first = own[0][0]
    stable = [(s, t, l, f"stable phase of {src}") for s, t, l in curves[src] if s < first]
    return stable + [(s, t, l, "own") for s, t, l in own]


def xy(points):
    return [p[1] / 1e9 for p in points], [p[2] for p in points]


def mark_phases(ax, y_frac=0.97, only_cooldown=False):
    marks = [(COOLDOWN_START, "cooldown starts")] if only_cooldown else \
        [(MIX_START, "data mix changes"), (COOLDOWN_START, "cooldown starts")]
    for x, label in marks:
        ax.axvline(x, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.text(x + 0.015, y_frac, label, transform=ax.get_xaxis_transform(), ha="left",
                va="top", fontsize=7.2, color=INK2)


def target_line(ax, x_right):
    ax.axhline(TARGET, color=INK2, lw=0.9, ls="--", zorder=1)
    ax.text(x_right, TARGET, " target 3.00824", va="center", ha="left", fontsize=7.5, color=INK2)


def end_label(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", va="center",
                fontsize=7.5, color=INK)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project", type=Path)
    ap.add_argument("--out", type=Path, default=Path("figures"))
    opt = ap.parse_args()
    out = opt.out
    out.mkdir(parents=True, exist_ok=True)
    curves = load(opt.project)

    # ---------- underlying data ----------
    with open(out / "validation_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "step", "training_tokens", "validation_ce", "source"])
        for rid in sorted(curves):
            for s, t, l, src in full_curve(curves, rid):
                w.writerow([rid, s, t, f"{l:.6f}", src])

    # ---------- 1. complete curve, submission vs control ----------
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    for rid, color, label in (("s1337-linear", C1, "linear (control)"),
                              ("sqrt-full", C2, "1 − √x (submitted, trained from scratch)")):
        x, y = xy(full_curve(curves, rid))
        ax.plot(x, y, color=color, label=label)
    ax.set_yscale("log")
    ax.set_yticks([3, 3.5, 4, 5, 6])
    ax.set_yticklabels(["3.0", "3.5", "4", "5", "6"])
    ax.minorticks_off()
    ax.set_ylim(2.95, 6.2)
    ax.set_xlim(0, END)
    mark_phases(ax)
    target_line(ax, END)
    ax.set_xlabel("Training tokens (billions)")
    ax.set_ylabel("Validation CE (full vocabulary, log scale)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.85))
    ax.set_title("Complete validation curve, seed 1337 (equal token budget)", loc="left")
    save(fig, out, "fig1_complete_curve")

    # ---------- 2. cooldown, all shapes, both seeds ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, seed in zip(axes, (1337, 1338)):
        ends = []
        for shape, color, label in SHAPES:
            rid = SHAPE_RUNS[seed].get(shape)
            if not rid or rid not in curves:
                continue
            pts = [p for p in full_curve(curves, rid) if p[1] / 1e9 >= COOLDOWN_START - 0.15]
            x, y = xy(pts)
            ax.plot(x, y, color=color, label=label)
            ends.append((y[-1], shape, x[-1]))
        mark_phases(ax, y_frac=0.97, only_cooldown=True)
        target_line(ax, END) if seed == 1338 else ax.axhline(TARGET, color=INK2, lw=0.9, ls="--")
        ax.set_xlim(COOLDOWN_START - 0.15, END)
        ax.set_ylim(3.0, 3.2)
        ax.set_title(f"seed {seed}", loc="left")
        ax.set_xlabel("Training tokens (billions)")
    axes[0].set_ylabel("Validation CE (full vocabulary)")
    axes[0].legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    fig.suptitle("Cooldown phase: validation CE by LR-decay shape", x=0.07, y=1.04, ha="left",
                 fontsize=10)
    save(fig, out, "fig2_cooldown_shapes")

    # ---------- 3. paired difference vs linear ----------
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    ax.axhline(0, color=INK2, lw=0.9)
    finals = []
    for shape, color, label in SHAPES[1:]:
        for seed, ls in ((1337, "-"), (1338, "--")):
            rid, ctrl = SHAPE_RUNS[seed].get(shape), SHAPE_RUNS[seed]["linear"]
            if not rid or rid not in curves or ctrl not in curves:
                continue
            base = {s: l for s, t, l in curves[ctrl]}
            pts = [(t / 1e9, l - base[s]) for s, t, l in curves[rid] if s in base]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, ls=ls,
                    label=f"{label}, seed {seed}")
            finals.append((pts[-1][1], f"{shape} s{seed}: {pts[-1][1]:+.4f}", color))
    # one direct end label per shape (both seeds), spread so labels never collide
    by_shape = {}
    for val, text, color in finals:
        shape, seed = text.split(" s")[0], text.split(" s")[1].split(":")[0]
        by_shape.setdefault(shape, {"color": color, "vals": []})["vals"].append((seed, val))
    names = {"1-sqrt": "1 − √x", "square": "(1 − x)²", "1-square": "1 − x²"}
    labels = []
    for shape, info in by_shape.items():
        vals = sorted(info["vals"])
        txt = names[shape] + ": " + " / ".join(f"{v:+.4f} (s{sd})" for sd, v in vals)
        labels.append((sum(v for _, v in vals) / len(vals), txt, info["color"]))
    labels.sort()
    last_y = None
    for val, text, color in labels:
        y = val if last_y is None or val - last_y > 0.0045 else last_y + 0.0045
        ax.annotate(text, (END, val), xytext=(END + 0.03, y), textcoords="data",
                    fontsize=7.2, color=INK, va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
        last_y = y
    ax.set_xlim(COOLDOWN_START, END)
    ax.set_xlabel("Training tokens (billions)")
    ax.set_ylabel("ΔCE vs linear, same seed and branch point")
    ax.set_title("Paired difference to the linear control during the cooldown "
                 "(below 0 = better)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7.2, ncol=3)
    save(fig, out, "fig3_delta_vs_linear")

    # ---------- 4. LR multiplier shapes ----------
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    xs = [i / 200 for i in range(201)]
    funcs = {"linear": lambda x: 1 - x, "1-sqrt": lambda x: 1 - x ** 0.5,
             "square": lambda x: (1 - x) ** 2, "1-square": lambda x: 1 - x * x}
    for shape, color, label in SHAPES:
        ax.plot(xs, [funcs[shape](x) for x in xs], color=color, label=label)
    ax.set_xlabel("Fraction of the cooldown elapsed, x")
    ax.set_ylabel("LR / peak LR")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.2)
    ax.set_title("Cooldown LR shapes", loc="left")
    save(fig, out, "fig4_lr_shapes")

    # ---------- 5. other experiments ----------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    ax = axes[0]
    for rid, color, label in (("s1337-linear", C1, "ReLU² (control)"),
                              ("ffn-swiglu", C2, "SwiGLU"), ("ffn-silu", C3, "SiLU, no gate")):
        if rid in curves:
            pts = [p for p in full_curve(curves, rid) if p[1] / 1e9 >= COOLDOWN_START]
            ax.plot(*xy(pts), color=color, label=label)
    ax.set_title("FFN activation, seed 1337", loc="left")
    ax = axes[1]
    for rid, color, ls, label in (("win128-s1337", C3, "-", "window 128, seed 1337"),
                                  ("s1337-linear", C1, "-", "window 256, seed 1337"),
                                  ("win512-s1337", C2, "-", "window 512, seed 1337"),
                                  ("s1338-linear", C1, "--", "window 256, seed 1338"),
                                  ("win512-s1338", C2, "--", "window 512, seed 1338")):
        if rid in curves:
            pts = [p for p in full_curve(curves, rid) if p[1] / 1e9 >= COOLDOWN_START]
            ax.plot(*xy(pts), color=color, ls=ls, label=label)
    ax.set_title("Local attention window", loc="left")
    for ax in axes:
        ax.axhline(TARGET, color=INK2, lw=0.9, ls="--", label="target 3.00824")
        ax.set_xlim(COOLDOWN_START, END)
        ax.set_ylim(3.0, 3.2)
        ax.set_xlabel("Training tokens (billions)")
        ax.legend(fontsize=7.2)
    axes[0].set_ylabel("Validation CE (full vocabulary)")
    save(fig, out, "fig5_other_experiments")
    print("wrote figures to", out.resolve())


if __name__ == "__main__":
    main()
