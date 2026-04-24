"""
i5-build.py

Builds the hero visual for the first LinkedIn post (I5 - label-noise robustness).

Produces a single-image "original-vs-noisy" agreement map over satellite imagery.
The original-label and 25%-flipped-label XGBoost models are compared directly
to each other, with no reference to DSWx-S1 ground truth. The point of the post
is that the prediction itself is barely perturbed by massive label noise.

Four pixel classes:
    1  Both water               both models predict water          (bright blue)
    2  Both dry                 both models predict dry            (transparent; imagery shows through)
    3  Water (original only)    original = water, noisy = dry      (bright red)
    4  Water (noisy only)       noisy   = water, original = dry    (vivid purple)

Non-dry classes render at 70% opacity over an Esri World Imagery basemap
at its native maximum zoom (~0.15 m/px at latitude 41°N).

Usage:
    python i5-build.py                   # default: Greece, 2024-11-20
    python i5-build.py --date 2025-04-11 # a floodier date to compare
"""
from __future__ import annotations

import argparse
from pathlib import Path

import contextily as cx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath

# ---- paths (configurable at top) --------------------------------------------
S3_PREFIX = (
    "s3://climate-ai-data-science-datasets/arrakis-data/floodOutputs/"
    "trainingFolderFor_Lat_40.9437_Lon_24.7669"
)
LOCAL_DIR = Path("/tmp/floodpub")
CLEAN_TIF = LOCAL_DIR / "clean_pred.tif"
NOISY_TIF = LOCAL_DIR / "noisy_pred.tif"
BASIN_GPKG = LOCAL_DIR / "watershed.gpkg"  # Level 12 subwatershed polygon

OUTPUT_DIR = Path(__file__).parent
HERO_PATH  = OUTPUT_DIR / "i5-hero.png"

BASEMAP_ZOOM = 16   # ~1.8 m/px at latitude 41°N; ~920 tiles at this extent — balances detail vs. downsampling blur
OUTPUT_DPI   = 300  # ~3000px-wide PNG; keeps basemap downsampling under ~4× to minimise savefig blur

# ---- palettes ---------------------------------------------------------------
# Class codes: 0=nodata, 1=bothWater, 2=bothDry, 3=cleanOnly, 4=noisyOnly
OVERLAY_PALETTE = {
    0: (1.00, 1.00, 1.00, 0.00),   # nodata transparent
    1: (0.10, 0.40, 0.98, 0.70),   # Both water           (bright blue, 70% opaque)
    2: (0.55, 0.80, 1.00, 0.00),   # Both dry             (fully transparent; light-blue swatch in legend)
    3: (0.98, 0.15, 0.20, 0.70),   # Water - original only (bright red, 70% opaque)
    4: (0.62, 0.20, 0.95, 0.70),   # Water - noisy only    (vivid purple, 70% opaque)
}
LEGEND_PALETTE = {
    1: (0.10, 0.40, 0.98, 1.00),
    2: (0.55, 0.80, 1.00, 1.00),
    3: (0.98, 0.15, 0.20, 1.00),
    4: (0.62, 0.20, 0.95, 1.00),
}
LABELS = {
    1: "Both models predict water",
    2: "Both models predict dry",
    3: "Water (original model only)",
    4: "Water (noisy model only)",
}

NODATA = 255


def find_band_for_date(raster: rasterio.DatasetReader, yyyymmdd: str) -> int:
    """Return the 1-indexed band whose description contains the given date string."""
    needle_compact = yyyymmdd.replace("-", "")
    needle_dash = yyyymmdd
    for i, desc in enumerate(raster.descriptions, start=1):
        if desc and (needle_compact in desc or needle_dash in desc):
            return i
    raise ValueError(
        f"No band found for date {yyyymmdd} in {raster.name}. "
        f"Available: {raster.descriptions[:3]} ... {raster.descriptions[-3:]}"
    )


def compute_joint_classes(clean: np.ndarray, noisy: np.ndarray) -> np.ndarray:
    """Compute the 4-class original-vs-noisy grid for one date."""
    clean_water = clean == 1
    clean_valid = clean != NODATA
    noisy_water = noisy == 1
    noisy_valid = noisy != NODATA
    valid = clean_valid & noisy_valid

    out = np.zeros(clean.shape, dtype=np.uint8)                  # 0 = nodata
    out[valid &  clean_water &  noisy_water] = 1                 # Both water
    out[valid & ~clean_water & ~noisy_water] = 2                 # Both dry
    out[valid &  clean_water & ~noisy_water] = 3                 # Clean-only water (original only)
    out[valid & ~clean_water &  noisy_water] = 4                 # Noisy-only water
    return out


def load_subwatershed_path(gpkg: Path, raster_bounds) -> MplPath:
    """Return the Level 12 subwatershed polygon as a matplotlib Path.

    The geopackage contains two rows — the local subwatershed (bounds match
    the raster) and the full upstream basin polygon. Pick the one whose
    bounds lie inside the raster extent.
    """
    gdf = gpd.read_file(gpkg).to_crs("EPSG:4326")
    # The gpkg holds two rows: the Level 12 subwatershed (bounds ~match the
    # raster) and the full upstream river basin (much bigger). Pick the one
    # with the smaller bounding-box area.
    def _bbox_area(g):
        minx, miny, maxx, maxy = g.bounds
        return (maxx - minx) * (maxy - miny)
    subw = min(gdf.geometry, key=_bbox_area)

    polys = list(subw.geoms) if subw.geom_type == "MultiPolygon" else [subw]
    verts: list[tuple[float, float]] = []
    codes: list[int] = []
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            coords = list(ring.coords)
            if len(coords) < 3:
                continue
            verts.extend(coords)
            codes.append(MplPath.MOVETO)
            codes.extend([MplPath.LINETO] * (len(coords) - 2))
            codes.append(MplPath.CLOSEPOLY)
    return MplPath(verts, codes)


def _pad_viewport(bounds, aspect: float, panel_aspect: float):
    """Pad the viewport so the basin fills the map panel rather than floating."""
    data_w = bounds.right - bounds.left
    data_h_scaled = (bounds.top - bounds.bottom) * aspect
    if data_w / data_h_scaled < panel_aspect:
        pad_x = (data_h_scaled * panel_aspect - data_w) / 2
        xlim = (bounds.left - pad_x, bounds.right + pad_x)
        ylim = (bounds.bottom, bounds.top)
    else:
        target_h = (data_w / panel_aspect) / aspect
        pad_y = (target_h - (bounds.top - bounds.bottom)) / 2
        xlim = (bounds.left, bounds.right)
        ylim = (bounds.bottom - pad_y, bounds.top + pad_y)
    return xlim, ylim


def render_hero(
    joint: np.ndarray,
    bounds,
    date_label: str,
    counts: dict[int, int],
    basin_path: MplPath,
    out_path: Path,
) -> None:
    # figsize × width_ratios chosen so the middle column panel has the same
    # aspect as the basin itself (~0.60 w/h at 41°N), which clips the map
    # tight to the subwatershed bounds with no horizontal imagery padding.
    fig = plt.figure(figsize=(10, 13.5), facecolor="white")
    gs = fig.add_gridspec(
        nrows=3, ncols=3,
        height_ratios=[0.11, 0.68, 0.21],
        width_ratios=[1.0, 2.4, 1.0],
        hspace=0.05, wspace=0.0,
    )

    # --- title ---------------------------------------------------------------
    ax_title = fig.add_subplot(gs[0, :]); ax_title.axis("off")
    ax_title.text(
        0.5, 0.85,
        "Label noise barely moves the prediction.",
        ha="center", va="top", fontsize=30, fontweight="bold",
        transform=ax_title.transAxes,
    )
    ax_title.text(
        0.5, 0.30,
        f"XGBoost: original labels vs. 25%-flipped labels  ·  Greece subwatershed  ·  {date_label}",
        ha="center", va="top", fontsize=16, color="#444",
        transform=ax_title.transAxes,
    )

    # --- map (middle column; clipped to basin bounding box) ----------------
    ax = fig.add_subplot(gs[1, 1])
    center_lat = 0.5 * (bounds.bottom + bounds.top)
    aspect = 1.0 / np.cos(np.radians(center_lat))
    ax.set_aspect(aspect)

    xlim = (bounds.left, bounds.right)
    ylim = (bounds.bottom, bounds.top)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Esri World Imagery basemap at high zoom. Suppress contextily's default
    # multi-line attribution (it wraps awkwardly into the clipped whitespace)
    # and add a compact one-liner in the footer instead.
    cx.add_basemap(
        ax,
        crs="EPSG:4326",
        source=cx.providers.Esri.WorldImagery,
        zoom=BASEMAP_ZOOM,
        attribution=False,
    )
    # Matplotlib's default Hanning downsample is soft; Lanczos keeps edges
    # crisp when source tiles (~7000 px wide) are rendered to ~1600 px output.
    for im in ax.images:
        im.set_interpolation("lanczos")

    # Classification overlay on top of imagery. resample=False + interpolation
    # "none" forces matplotlib to keep crisp pixel edges even when the output
    # DPI doesn't line up one-to-one with the source grid.
    cmap = ListedColormap([OVERLAY_PALETTE[i] for i in range(5)])
    overlay_im = ax.imshow(
        joint,
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        cmap=cmap, vmin=0, vmax=4,
        interpolation="none", resample=False,
        zorder=5,
    )

    # Clip both the basemap and the overlay to the subwatershed polygon.
    # PathPatch is added to the axis so its transform is properly hooked up;
    # facecolor/edgecolor "none" keeps it invisible — it exists only to serve
    # as a clip path. A visible outline is added separately on top.
    clip_patch = PathPatch(basin_path, transform=ax.transData,
                           facecolor="none", edgecolor="none")
    ax.add_patch(clip_patch)
    for im in ax.images:
        im.set_clip_path(clip_patch)
    overlay_im.set_clip_path(clip_patch)

    # Subtle white outline delineating the basin boundary.
    outline = PathPatch(basin_path, transform=ax.transData,
                        facecolor="none", edgecolor="white",
                        linewidth=1.6, zorder=7)
    ax.add_patch(outline)

    # Scale bar in the clipped whitespace beneath the basin. Black-on-white,
    # no halo — the background outside the polygon is always white.
    km_per_degree_lon = 111.0 * np.cos(np.radians(center_lat))
    scale_km = 2.0
    scale_deg = scale_km / km_per_degree_lon
    x0 = xlim[0] + 0.04 * (xlim[1] - xlim[0])
    y0 = ylim[0] + 0.02 * (ylim[1] - ylim[0])
    ax.plot([x0, x0 + scale_deg], [y0, y0], color="#222", lw=2.2,
            solid_capstyle="butt", zorder=10, clip_on=False)
    ax.text(x0 + scale_deg / 2, y0 - 0.008 * (ylim[1] - ylim[0]),
            f"{int(scale_km)} km", ha="center", va="top",
            fontsize=10.5, color="#222", fontweight="bold", zorder=10,
            clip_on=False)

    # --- legend & stats ------------------------------------------------------
    ax_legend = fig.add_subplot(gs[2, :]); ax_legend.axis("off")
    total_valid = sum(counts.get(c, 0) for c in (1, 2, 3, 4))
    legend_entries = []
    for c in (1, 2, 3, 4):
        pct = 100 * counts.get(c, 0) / max(total_valid, 1)
        legend_entries.append(
            Patch(facecolor=LEGEND_PALETTE[c], edgecolor="#666",
                  label=f"{LABELS[c]}  ({pct:.2f}%)")
        )
    ax_legend.legend(
        handles=legend_entries,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=13,
        bbox_to_anchor=(0.5, 1.08),
        handlelength=1.3,
        columnspacing=3.0,
        labelspacing=0.6,
        borderaxespad=0.,
    )

    agree = counts.get(1, 0) + counts.get(2, 0)
    disagree = counts.get(3, 0) + counts.get(4, 0)
    agree_pct = 100 * agree / max(total_valid, 1)
    ax_legend.text(
        0.5, 0.35,
        f"Original and noisy models agree on {agree_pct:.2f}% of pixels "
        f"({disagree:,} disagreements across {total_valid:,} valid pixels).",
        ha="center", va="top", fontsize=14.5, color="#222", fontweight="bold",
        transform=ax_legend.transAxes,
    )
    ax_legend.text(
        0.5, 0.08,
        "Tashie, Gerg, Koester & Farnham · ClimateAI preprint · Flood_Model.pdf §3.2, Fig 6  ·  "
        "Basemap: Esri World Imagery",
        ha="center", va="top", fontsize=10.5, color="#888",
        transform=ax_legend.transAxes,
    )

    fig.savefig(out_path, dpi=OUTPUT_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="2024-11-20",
                        help="observation date, YYYY-MM-DD")
    args = parser.parse_args()

    for p in (CLEAN_TIF, NOISY_TIF, BASIN_GPKG):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Download first with: "
                f"aws s3 cp {S3_PREFIX}/... {p}"
            )

    with rasterio.open(CLEAN_TIF) as rc, rasterio.open(NOISY_TIF) as rn:
        b_clean = find_band_for_date(rc, args.date)
        b_noisy = find_band_for_date(rn, args.date)
        assert rc.bounds == rn.bounds, "raster bounds mismatch"
        assert rc.shape == rn.shape, "raster shapes mismatch"

        clean = rc.read(b_clean)
        noisy = rn.read(b_noisy)
        bounds = rc.bounds

    joint = compute_joint_classes(clean, noisy)
    counts = {int(c): int((joint == c).sum()) for c in range(5)}

    print(f"\n{args.date} pixel counts: {counts}")
    total_valid = sum(counts[c] for c in (1, 2, 3, 4))
    for c in (1, 2, 3, 4):
        print(f"  class {c} ({LABELS[c]}): {counts[c]:,} ({100*counts[c]/total_valid:.2f}%)")

    basin_path = load_subwatershed_path(BASIN_GPKG, bounds)
    render_hero(joint, bounds, args.date, counts, basin_path, HERO_PATH)
    print(f"\nWrote {HERO_PATH}  ({HERO_PATH.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
