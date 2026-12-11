"""
Plot train vs validation NLL from a training run's metrics.jsonl as an SVG.

Standard library only (no matplotlib).

Usage:
  python3 scripts/plot_loss.py
  python3 scripts/plot_loss.py --metrics results/iteration-4/metrics.jsonl \
      --out results/iteration-4/loss_curve.svg --mark-step 40
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_METRICS = REPO_ROOT / "results" / "iteration-4" / "metrics.jsonl"
DEFAULT_OUT = REPO_ROOT / "results" / "iteration-4" / "loss_curve.svg"

WIDTH, HEIGHT = 760, 420
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM = 70, 30, 50, 60
TRAIN_COLOR = "#2563eb"
VAL_COLOR = "#ea580c"
MARK_COLOR = "#6b7280"
GRID_COLOR = "#e5e7eb"
TEXT_COLOR = "#111827"


def load_metrics(path: Path) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    train, val = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            step = int(row["step"])
            if row.get("train_mean_nll") is not None:
                train.append((step, float(row["train_mean_nll"])))
            if row.get("val/nll") is not None:
                val.append((step, float(row["val/nll"])))
    return train, val


def build_svg(train: list[tuple[int, float]], val: list[tuple[int, float]], mark_step: int | None) -> str:
    plot_w = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    plot_h = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
    all_steps = [s for s, _ in train + val]
    all_vals = [v for _, v in train + val if v > 0]
    x_min, x_max = 0, max(all_steps)
    # Log-scale y axis: NLL spans several orders of magnitude.
    y_lo = 10 ** math.floor(math.log10(min(all_vals)))
    y_hi = 10 ** math.ceil(math.log10(max(all_vals)))

    def sx(step: float) -> float:
        return MARGIN_LEFT + (step - x_min) / (x_max - x_min) * plot_w

    def sy(value: float) -> float:
        frac = (math.log10(value) - math.log10(y_lo)) / (math.log10(y_hi) - math.log10(y_lo))
        return MARGIN_TOP + (1 - frac) * plot_h

    def polyline(points: list[tuple[int, float]], color: str) -> str:
        coords = " ".join(f"{sx(s):.1f},{sy(v):.1f}" for s, v in points if v > 0)
        return (
            f'<polyline fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" points="{coords}"/>'
        )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="Helvetica, Arial, sans-serif" font-size="12">',
        f'<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        f'<text x="{WIDTH / 2:.0f}" y="28" text-anchor="middle" font-size="15" '
        f'fill="{TEXT_COLOR}">Train vs validation NLL (iteration 4)</text>',
    ]

    # Horizontal grid + y tick labels (decades and 2x / 5x minor labels)
    decade = y_lo
    while decade <= y_hi * 1.0001:
        for mult in (1, 2, 5):
            value = decade * mult
            if value > y_hi * 1.0001:
                break
            y = sy(value)
            parts.append(
                f'<line x1="{MARGIN_LEFT}" y1="{y:.1f}" x2="{WIDTH - MARGIN_RIGHT}" y2="{y:.1f}" '
                f'stroke="{GRID_COLOR}" stroke-width="{1 if mult == 1 else 0.5}"/>'
            )
            parts.append(
                f'<text x="{MARGIN_LEFT - 8}" y="{y + 4:.1f}" text-anchor="end" '
                f'fill="{TEXT_COLOR}">{value:g}</text>'
            )
        decade *= 10

    # Vertical grid + x tick labels
    for step in range(0, x_max + 1, 20):
        x = sx(step)
        parts.append(
            f'<line x1="{x:.1f}" y1="{MARGIN_TOP}" x2="{x:.1f}" y2="{HEIGHT - MARGIN_BOTTOM}" '
            f'stroke="{GRID_COLOR}" stroke-width="0.5"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{HEIGHT - MARGIN_BOTTOM + 18}" text-anchor="middle" '
            f'fill="{TEXT_COLOR}">{step}</text>'
        )

    # Axes
    parts.append(
        f'<line x1="{MARGIN_LEFT}" y1="{HEIGHT - MARGIN_BOTTOM}" x2="{WIDTH - MARGIN_RIGHT}" '
        f'y2="{HEIGHT - MARGIN_BOTTOM}" stroke="{TEXT_COLOR}"/>'
    )
    parts.append(
        f'<line x1="{MARGIN_LEFT}" y1="{MARGIN_TOP}" x2="{MARGIN_LEFT}" '
        f'y2="{HEIGHT - MARGIN_BOTTOM}" stroke="{TEXT_COLOR}"/>'
    )
    parts.append(
        f'<text x="{MARGIN_LEFT + plot_w / 2:.0f}" y="{HEIGHT - 18}" text-anchor="middle" '
        f'fill="{TEXT_COLOR}">Training step</text>'
    )
    parts.append(
        f'<text x="18" y="{MARGIN_TOP + plot_h / 2:.0f}" text-anchor="middle" fill="{TEXT_COLOR}" '
        f'transform="rotate(-90 18 {MARGIN_TOP + plot_h / 2:.0f})">NLL (log scale)</text>'
    )

    # Evaluated checkpoint marker
    if mark_step is not None:
        x = sx(mark_step)
        parts.append(
            f'<line x1="{x:.1f}" y1="{MARGIN_TOP}" x2="{x:.1f}" y2="{HEIGHT - MARGIN_BOTTOM}" '
            f'stroke="{MARK_COLOR}" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )
        parts.append(
            f'<text x="{x + 6:.1f}" y="{MARGIN_TOP + 14}" fill="{MARK_COLOR}">'
            f"evaluated checkpoint (step {mark_step})</text>"
        )

    # Data
    parts.append(polyline(train, TRAIN_COLOR))
    parts.append(polyline(val, VAL_COLOR))
    for s, v in val:
        parts.append(f'<circle cx="{sx(s):.1f}" cy="{sy(v):.1f}" r="2.5" fill="{VAL_COLOR}"/>')

    # Legend
    lx, ly = WIDTH - MARGIN_RIGHT - 190, MARGIN_TOP + 10
    parts.append(
        f'<rect x="{lx}" y="{ly}" width="180" height="48" fill="#ffffff" stroke="{GRID_COLOR}"/>'
    )
    parts.append(
        f'<line x1="{lx + 10}" y1="{ly + 16}" x2="{lx + 34}" y2="{ly + 16}" '
        f'stroke="{TRAIN_COLOR}" stroke-width="2"/>'
    )
    parts.append(f'<text x="{lx + 42}" y="{ly + 20}" fill="{TEXT_COLOR}">train NLL (every step)</text>')
    parts.append(
        f'<line x1="{lx + 10}" y1="{ly + 34}" x2="{lx + 34}" y2="{ly + 34}" '
        f'stroke="{VAL_COLOR}" stroke-width="2"/>'
    )
    parts.append(f'<circle cx="{lx + 22}" cy="{ly + 34}" r="2.5" fill="{VAL_COLOR}"/>')
    parts.append(f'<text x="{lx + 42}" y="{ly + 38}" fill="{TEXT_COLOR}">val NLL (periodic eval)</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot train vs val NLL as an SVG")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--mark-step", type=int, default=40, help="Step to mark (evaluated checkpoint)")
    args = parser.parse_args()

    train, val = load_metrics(args.metrics)
    if not train:
        raise SystemExit(f"No train_mean_nll values found in {args.metrics}")
    args.out.write_text(build_svg(train, val, args.mark_step), encoding="utf-8")
    print(f"Wrote {args.out} ({len(train)} train points, {len(val)} val points)")


if __name__ == "__main__":
    main()
