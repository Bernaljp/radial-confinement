"""Which panel (by its ID in panels.py) goes where in the paper's figures, with its letter (layout "A").

Figures 1 and 2 of the paper were redrawn later (fig1.py, fig2.py) and reuse some of these panels; Figures 3 and 4 and
figs. S1 to S3 are drawn by layout.py exactly as listed here.
"""
LAYOUTS = {
    "A": {
        "fig1": ["1A", "1B", "1C", "1D", "1E", "1F", "1G"],
        "fig2": ["2B", "2C", "2D", "2E", "3A", "3B", "3C", "3D", "3E"],
        "fig3": ["4A", "4B", "4C", "4D", "7A"],
        "fig4": ["5A", "5B", "5C", "5D", "5E", "6B", "6C", "6D"],
        "figS1": ["2A", "3F"],
        "figS2": ["5F", "6A"],
        "figS3": ["7B", "7C", "7D"],
    },
}
LETTERS = "ABCDEFGHIJ"


def where(layout, old):
    """('fig2', 'C') for the old panel ID in this layout."""
    for fig, ids in LAYOUTS[layout].items():
        if old in ids:
            return fig, LETTERS[ids.index(old)]
    raise KeyError(old)


def ref(layout, old):
    """Cross-reference text: 'Fig. 4F' or 'fig. S1A'."""
    fig, L = where(layout, old)
    return (f"fig. S{fig[4:]}" if fig.startswith("figS") else f"Fig. {fig[3:]}") + L


def letter(layout, old):
    return where(layout, old)[1]
