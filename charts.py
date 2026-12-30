"""The two charts in usdcad.ipynb."""
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, INK, SOFT = "#2a78d6", "#eb6834", "#898781", "#0b0b0b", "#52514e"


def result_chart(bars, footer, path):
    """Horizontal bars. `bars` holds (name, note, percent, label) for each one."""
    fig, ax = plt.subplots(figsize=(6, 7.4), facecolor="#fcfcfb")
    for i, (name, note, value, label) in enumerate(bars):
        ax.barh(-i, value, height=0.32, color=BLUE if i == 0 else GREY)
        ax.text(0, -i + 0.52, name, fontsize=17, weight="bold", color=INK, va="center")
        ax.text(0, -i + 0.30, note, fontsize=13, color=SOFT, va="center")
        ax.text(max(value, 0) + 0.25, -i, label.replace("-", "\u2212"), fontsize=18, color=INK, va="center")
    ax.axvline(0, color=GREY, lw=1)
    ax.set_xlim(-2.2, 14.5)
    ax.set_ylim(-3.3, 0.72)
    ax.axis("off")
    fig.text(0.05, 0.965, "Oil helps explain USD/CAD\ntoday, but not tomorrow", fontsize=20, weight="bold", color=INK, va="top")
    fig.text(0.05, 0.86, "Share of the daily move explained (R\u00b2)", fontsize=14, color=SOFT, va="top")
    fig.text(0.05, 0.02, footer, fontsize=12.5, color=SOFT)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.82, bottom=0.10)
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    plt.show()


def returns_chart(ridge_daily, tree_daily):
    """Running total after costs: one ridge line, and every rerun of the trees."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    trees = tree_daily.cumsum() / 100
    ax.plot(trees.index, trees, color=ORANGE, lw=0.6, alpha=0.45)
    ax.plot([], [], color=ORANGE, lw=1.6, label=f"Boosted trees, {trees.shape[1]} near-identical reruns")
    ax.plot(ridge_daily.index, ridge_daily.cumsum() / 100, color=BLUE, lw=2, label="Linear (ridge)")
    ax.axhline(0, color=SOFT, lw=0.8)
    ax.set_title("Total return after costs")
    ax.set_ylabel("Sum of daily returns (%)")
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.show()
