"""Extract the two reference point series from the proceedings PDF with PyMuPDF."""

import argparse
from pathlib import Path

import numpy as np


def extract_points(pdf):
    import pymupdf

    with pymupdf.open(pdf) as doc:
        page = doc[7]
        if "free memory retrieval" not in page.get_text():
            raise ValueError("Expected NeurIPS 2021 proceedings PDF, page 8")
        points = []
        for shape in page.get_drawings():
            box = shape["rect"]
            color = shape["fill"]
            # Orange marker interior; outer rings and the larger legend key are excluded.
            if (
                color
                and 0.94 < color[0] < 0.98
                and 0.5 < color[1] < 0.6
                and len(shape["items"]) == 4
                and 1.40 < box.width < 1.55
                and 390 < box.x0 < 490
                and 318 < box.y0 < 391
            ):
                points.append(((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2))
    if len(points) != 19:
        raise ValueError(
            f"Expected 19 simulation markers in the published PDF, got {len(points)}"
        )
    return np.asarray(sorted(points))


def fit_scales(points):
    x, y = points.T
    # Tick centers in PDF points. Vertical ticks are labeled from -6 to +4.
    xlog = 1 + (x - 378.87) / ((492.01 - 378.87) / 5)
    ylog = -6 + (394.62 - y) / ((394.62 - 319.44) / 10)
    slope, intercept = np.polyfit(xlog, ylog, 1)
    print(f"n={len(x)}, slope={slope:.4f}, alpha={-1 - slope:.4f} (published 0.73)")
    return xlog, ylog, slope, intercept


def extract_events(pdf):
    import pymupdf

    with pymupdf.open(pdf) as doc:
        page = doc[7]
        if "free memory retrieval" not in page.get_text():
            raise ValueError("Expected NeurIPS 2021 proceedings PDF page 8.")
        # The D staircase is a thick gradient stroke stored as a clipping path;
        # the first half of its outline follows positive time (left to right).
        paths = [
            s
            for s in page.get_drawings(extended=True)
            if s["type"] == "clip"
            and s["scissor"].x0 > 130
            and s["scissor"].x0 < 140
            and len(s["items"]) > 27000
        ]
        if not paths:
            raise ValueError("The Fig. 4D vector staircase is missing.")
        flats = [
            it[1]
            for it in paths[0]["items"]
            if it[0] == "l"
            and 0.0060 < it[2].x - it[1].x < 0.0069
            and abs(it[2].y - it[1].y) < 0.0002
        ]
    # Axis intercepts, tick centres and half stroke width measured in PDF points.
    # At a new item, the first full one-step horizontal segment starts at the
    # arrival time. +0.64307 converts its lower stroke edge to the centre line.
    x0, y0 = 135.438736, 394.621640
    x_per_step, y_per_item = (231.88516 - x0) / 15000, (y0 - 332.28250) / 150
    first = {}
    for pt in flats:
        rank = round((y0 + 0.64307 - pt.y) / y_per_item)
        first[rank] = min(first.get(rank, np.inf), pt.x)
    ranks = sorted(first)
    if ranks != list(range(1, 160)):
        raise ValueError("Expected 159 contiguous ranks in the published vector trace.")
    return [(i, first[i], round((first[i] - x0) / x_per_step)) for i in ranks]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    pdf = p.parse_args().pdf
    root = Path(__file__).parent
    x, y, *_ = fit_scales(extract_points(pdf))
    np.savetxt(
        root / "intervals.csv",
        np.c_[x, y],
        delimiter=",",
        header="log_interval,log_frequency",
        comments="",
        fmt="%.8f",
    )
    np.savetxt(
        root / "staircase.csv",
        np.array(extract_events(pdf))[:, [0, 2]],
        delimiter=",",
        header="rank,step",
        comments="",
        fmt="%d",
    )
