"""Save publication figures as PNG and SVG."""

import matplotlib as mpl


def save_report_figure(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"svg.hashsalt": name}):
        fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight")
        fig.savefig(directory / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
