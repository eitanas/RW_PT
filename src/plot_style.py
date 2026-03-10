"""PRL style: 600 dpi, 8-10 pt fonts. Presentation style: 36 pt bold, no boxes."""

import matplotlib.pyplot as plt

PRL_RC = {
    "font.family": "sans-serif", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "lines.linewidth": 1.5, "lines.markersize": 5,
}

PRESENTATION_RC = {
    "font.family": "sans-serif",
    "font.size": 24,
    "font.weight": "bold",
    "axes.labelsize": 24,
    "axes.titlesize": 24,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 14,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "lines.markersize": 8,
}


def apply_prl_style():
    plt.rcParams.update(PRL_RC)


def apply_presentation_style():
    """Large fonts (36 pt), bold, no legend box."""
    plt.rcParams.update(PRESENTATION_RC)

def save_prl(fig, path, dpi=600, **kwargs):
    kwargs.setdefault("bbox_inches", "tight")
    kwargs.setdefault("dpi", dpi)
    fig.savefig(path, **kwargs)
