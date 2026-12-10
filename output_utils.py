"""Small helpers for saving figures and result files."""
import pathlib
import matplotlib
matplotlib.use("Agg")                         # write files, no windows
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
RES_DIR = HERE / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                     "legend.fontsize": 7})


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  saved figures/{name}.pdf")


def save_text(name, text):
    (RES_DIR / name).write_text(text)
    print(f"  saved results/{name}")