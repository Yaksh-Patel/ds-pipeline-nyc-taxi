"""Draw the README's chart, light and dark, from results/part00.json.

python tools/readme_chart.py     # writes docs/img/result-light.svg and docs/img/result-dark.svg
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/img"

# (label, key in results/part00.json under "test", is it a model?)
ROWS = [
    ("The same guess for every trip", "mae_overall_median", False),
    ("The route's usual time", "mae_route_median", False),
    ("Model, default settings", "mae_lightgbm_default", True),
    ("Model, tuned", "mae_final_params", True),
    ("Final model: tuned, plus a month of data", "mae_final_refit_train_plus_valid", True),
]
THEMES = {  # ink, second ink, plain bar, model bar: the personal site's colours
    "light": ("#0c1317", "#56676f", "#a9b6bd", "#00786a"),
    "dark": ("#e5ecef", "#94a3ac", "#566770", "#33d6bb"),
}
WIDTH, ROW, TOP = 640, 82, 92  # pixels; GitHub shows this at about half size on a phone


def draw(theme: str, test: dict) -> None:
    ink, soft, plain, model = THEMES[theme]
    height = TOP + ROW * len(ROWS)
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))  # an SVG point is 1/72 inch, so 1 unit = 1 px
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(height, 0))
    ax.axis("off")
    ax.text(0, 28, "How far off is the predicted trip time?", size=29, weight="bold", color=ink, va="center")
    ax.text(0, 64, "Average miss in minutes, on May 2024 trips", size=23, color=soft, va="center")
    scale = (WIDTH - 80) / max(test[key] for _, key, _ in ROWS)  # bars start at zero
    for i, (label, key, is_model) in enumerate(ROWS):
        y, value = TOP + i * ROW, test[key]
        last = i == len(ROWS) - 1
        ax.text(0, y + 20, label, size=24, color=ink, va="center", weight="bold" if last else "normal")
        ax.barh(y + 53, value * scale, height=26, color=model if is_model else plain)
        ax.text(value * scale + 12, y + 54, f"{value:.1f}", size=26, weight="bold", color=ink, va="center")
    fig.savefig(OUT / f"result-{theme}.svg", transparent=True, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams |= {
        "font.family": ["Arial", "DejaVu Sans"],
        "svg.fonttype": "path",  # letters become shapes: an <img> can't load a font
        "svg.hashsalt": "readme",  # same input, same file
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name in THEMES:
        draw(name, json.loads((ROOT / "results/part00.json").read_text())["test"])
