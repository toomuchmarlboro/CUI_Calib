"""Draw the end-to-end block diagram of the A70 thermography pipeline.

Plain-language line art for a reader who is not a software engineer: one
straight left-to-right chain of steps, with what each step needs and what it
produces on the row below.

    python block_diagram.py            # writes block_diagram.png and .svg
    python block_diagram.py --show     # also open a window
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Rectangle

LINE = "black"
MEDIUM, THIN = 1.6, 1.2

CHAIN_TOP, CHAIN_BOTTOM = 78, 56
FEED_TOP, FEED_BOTTOM = 44, 18


def block(ax, x0, y0, x1, y1, text, size=7.4, lw=MEDIUM, weight="bold"):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                           edgecolor=LINE, linewidth=lw, joinstyle="miter"))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
            fontsize=size, color=LINE, fontweight=weight, linespacing=1.5)


def arrow(ax, x0, y0, x1, y1, lw=THIN, head=2.2):
    ax.add_patch(FancyArrow(x0, y0, x1 - x0, y1 - y0, width=0.0001,
                            head_width=head, head_length=head * 1.3,
                            length_includes_head=True, color=LINE,
                            linewidth=lw))


def build() -> plt.Figure:
    figure, ax = plt.subplots(figsize=(20.0, 6.9))
    figure.patch.set_facecolor("white")
    ax.set_xlim(0, 312)
    ax.set_ylim(0, 104)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.text(156, 96, "HOW A THERMAL PICTURE BECOMES TEMPERATURE DATA",
            ha="center", va="center", fontsize=15, fontweight="bold", color=LINE)

    # ---- the chain of steps, left to right -------------------------------
    stages = [
        (6, 36, "FLIR A70\nCAMERA", "on the network cable"),
        (51, 81, "FIND THE\nCAMERA", "step 1"),
        (96, 126, "RECEIVE THE\nIMAGE", "step 2"),
        (141, 171, "WORK OUT THE\nTEMPERATURES", "step 3"),
        (186, 216, "APPLY\nCOLOURS", "step 4"),
        (231, 261, "VIEW AND\nRECORD", "step 5"),
        (276, 306, "REPORT", "step 6"),
    ]
    for x0, x1, text, caption in stages:
        block(ax, x0, CHAIN_BOTTOM, x1, CHAIN_TOP, text, size=9.5)
        ax.text((x0 + x1) / 2, CHAIN_TOP + 2.4, caption, ha="center",
                va="bottom", fontsize=7.8, color=LINE, style="italic")

    links = ["network\ncable",
             "raw sensor\nreading per pixel",
             "307,200\nreadings",
             "a temperature\nfor every pixel",
             "a picture you\ncan look at",
             "saved\nfiles"]
    midline = (CHAIN_TOP + CHAIN_BOTTOM) / 2
    for (_, x_end, _, _), (x_next, _, _, _), text in zip(stages, stages[1:], links):
        arrow(ax, x_end + 1, midline, x_next - 1, midline)
        ax.text((x_end + x_next) / 2, midline + 2.4, text, ha="center",
                va="bottom", fontsize=7.2, color=LINE, linespacing=1.35)

    # ---- what each step needs, and what it hands over --------------------
    block(ax, 134, FEED_BOTTOM, 178, FEED_TOP,
          "NEEDS\n\n"
          "the camera's factory\ncalibration\n\n"
          "how shiny the surface is\nhow warm the room is\n"
          "how far away it is\nhow humid it is",
          size=8.0, weight="normal")
    arrow(ax, 156, FEED_TOP, 156, CHAIN_BOTTOM)

    block(ax, 181, FEED_BOTTOM, 221, FEED_TOP,
          "NEEDS\n\n"
          "a colour palette\n(the same one the\ncamera itself uses)\n\n"
          "the hottest and coldest\ntemperature the scale\nshould cover",
          size=8.0, weight="normal")
    arrow(ax, 201, FEED_TOP, 201, CHAIN_BOTTOM)

    block(ax, 226, FEED_BOTTOM, 266, FEED_TOP,
          "ONE FOLDER PER SHOT\n\n"
          "the temperatures\n(for Excel or further work)\n\n"
          "the picture\n\n"
          "the settings used",
          size=8.0, weight="normal")
    arrow(ax, 246, CHAIN_BOTTOM, 246, FEED_TOP)

    block(ax, 271, FEED_BOTTOM, 309, FEED_TOP,
          "A FINISHED SHEET\n\n"
          "the image with a\ntemperature scale\n\n"
          "hottest and coldest\nspots marked\n\n"
          "a table of readings",
          size=8.0, weight="normal")
    arrow(ax, 291, CHAIN_BOTTOM, 291, FEED_TOP)

    # ---- notes -----------------------------------------------------------
    notes = (
        "NOTES\n"
        "1.  The camera sends raw sensor readings, not temperatures. The\n"
        "     software converts them, using the camera's own factory\n"
        "     calibration together with the four scene settings above.\n"
        "     Those settings must be right before the shot, not after.\n"
        "2.  Colour is spread evenly over the chosen temperature range.\n"
        "     Changing the range changes only which colours you see,\n"
        "     never the measured values.\n"
        "3.  Every pixel keeps its true temperature in the saved files,\n"
        "     even where the colour has run out at the top of the scale.\n"
        "4.  The camera takes a new network address each time it is\n"
        "     reconnected, so step 1 searches for it on every run."
    )
    ax.text(6, FEED_TOP, notes, ha="left", va="top", fontsize=8.4,
            color=LINE, linespacing=1.75)

    ax.text(310, 6, "A70-F1", ha="right", va="bottom", fontsize=7, color=LINE)

    figure.tight_layout(pad=0.3)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="block_diagram")
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    figure = build()
    for extension in ("png", "svg"):
        figure.savefig(f"{args.out}.{extension}", dpi=args.dpi,
                       facecolor="white", bbox_inches="tight")
        print(f"saved {args.out}.{extension}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
