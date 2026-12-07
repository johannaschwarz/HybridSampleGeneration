"""After the loop: summary.csv, one line chart per score and the image strip."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

SCORES = [
    ("outlier_rate", "Outlier rate", "lower is better",
     "share of placed defects whose texture statistics\n(GLCM around the defect) differ unusually much\nfrom their real source defect"),
    ("ic_lpips", "IC-LPIPS", "higher = more varied",
     "perceptual difference between variations\nof the same real defect\n(near 0 = copies of each other)"),
    ("judge_realism", "Judge realism (0-5)", "higher is better",
     "LLM judge: does the inserted defect look like\na real photographed defect (lighting, texture,\nsharpness, no seams or halos)"),
    ("judge_placement", "Judge placement (0-5)", "higher is better",
     "LLM judge: is this a plausible place and\norientation for this defect on this part\n(e.g. glass, cap or label, not background)"),
]


def write_summary(rows: list[dict], path: Path) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame


def plot_scores(frame: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, len(SCORES), figsize=(4.2 * len(SCORES), 4.4))
    for axis, (column, title, hint, description) in zip(axes, SCORES):
        values = pd.to_numeric(frame.get(column), errors="coerce")
        axis.plot(frame["iteration"], values, marker="o")
        axis.set_title(f"{title}\n({hint})", fontsize=10)
        axis.set_xlabel("iteration (0 = defaults)")
        axis.set_xticks(frame["iteration"])
        axis.grid(alpha=0.3)
        if column.startswith("judge_"):
            axis.set_ylim(0, 5)
        axis.text(0.5, -0.24, description, transform=axis.transAxes, ha="center", va="top", fontsize=8, color="0.3")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def image_strip(strip_rows: list[list[tuple[Path, str]]], path: Path, tile_height: int = 200) -> None:
    """One row per iteration, one column per anomaly; caption under each tile."""
    columns = max(len(row) for row in strip_rows)
    figure, axes = plt.subplots(len(strip_rows), columns, figsize=(3.6 * columns, 1.9 * len(strip_rows)), squeeze=False)
    for r, row in enumerate(strip_rows):
        for c in range(columns):
            axis = axes[r][c]
            axis.axis("off")
            if c >= len(row) or row[c][0] is None:
                continue
            image_path, caption = row[c]
            axis.imshow(Image.open(image_path))
            axis.set_title(caption, fontsize=7)
        axes[r][0].text(-0.05, 0.5, f"iter {r}", transform=axes[r][0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=9)
    figure.suptitle("real source | synthetic (crop) | whole image with box", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
