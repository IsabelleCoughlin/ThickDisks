#!/usr/bin/env python3
"""Compare a numerical redshift map with a panel extracted from a paper.

The two input PNG files must contain only the interior of the plotting axes:
the left, right, top, and bottom edges should correspond to the same physical
coordinates in both images.  Optional crop rectangles can be supplied when
the source files still contain margins, titles, or color bars.

The script performs three related comparisons:

1. paper panel versus the panel produced by the local code;
2. local panel versus the raw g values in the disk-image NumPy file;
3. paper panel versus those same raw g values.

Comparison (2) measures the error introduced by plotting, rasterization,
image resizing, color decoding, and contour lines.  It is the baseline that
should be considered before interpreting comparison (1) as a physics error.

Example
-------
python compare_redshift_maps.py \
    paper_panel.png mine_panel.png disk_zoom3_cat0.npy 0.0 mdot03_gmap \
    --xlim -35 35 --ylim -35 35 --rho-max 30

If the PNGs have not already been cropped to the axes, add, for example,

    --paper-crop 114 82 1668 1607 \
    --mine-crop 108 91 1532 1480

Pillow crop coordinates are: LEFT TOP RIGHT BOTTOM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Decode and quantitatively compare a paper redshift-map panel, "
            "a locally generated panel, and the raw disk-image g values."
        )
    )
    parser.add_argument("paper_image", type=Path)
    parser.add_argument("mine_image", type=Path)
    parser.add_argument("disk_npy", type=Path)
    parser.add_argument("spin", type=float)
    parser.add_argument(
        "output_prefix",
        type=Path,
        help="Prefix for output files, e.g. results/mdot03_gmap",
    )

    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--xlim", type=float, nargs=2, default=(-35.0, 35.0))
    parser.add_argument("--ylim", type=float, nargs=2, default=(-35.0, 35.0))
    parser.add_argument("--rho-max", type=float, default=30.0)
    parser.add_argument(
        "--rho-min",
        type=float,
        default=None,
        help="Default: prograde/retrograde Kerr ISCO for the supplied spin",
    )
    parser.add_argument("--paper-crop", type=int, nargs=4, default=None)
    parser.add_argument("--mine-crop", type=int, nargs=4, default=None)

    parser.add_argument("--cmap", default="gist_rainbow")
    parser.add_argument("--vmin", type=float, default=-0.30)
    parser.add_argument("--vmax", type=float, default=0.10)
    parser.add_argument("--lut-size", type=int, default=8192)
    parser.add_argument(
        "--color-tolerance",
        type=float,
        default=0.25,
        help=(
            "Maximum Euclidean RGB distance from the colormap. Smaller values "
            "reject more antialiasing and compression artifacts."
        ),
    )
    parser.add_argument(
        "--erode",
        type=int,
        default=1,
        help="Erode the comparison mask to remove one-pixel boundaries.",
    )
    parser.add_argument(
        "--disk-dilate",
        type=int,
        default=1,
        help="Fill small holes in the disk mask rasterized from the raw rays.",
    )
    parser.add_argument(
        "--residual-limit",
        type=float,
        default=0.05,
        help="Symmetric color limit for residual maps in log10(g).",
    )
    parser.add_argument(
        "--radial-bins",
        type=int,
        default=24,
        help="Number of bins in the residual-versus-radius diagnostic.",
    )
    return parser.parse_args()


def kerr_isco(spin: float) -> float:
    """Return the equatorial Kerr ISCO radius in units of GM/c^2."""
    if not -1.0 <= spin <= 1.0:
        raise ValueError("Spin must be in the inclusive interval [-1, 1].")

    z1 = 1.0 + np.cbrt(1.0 - spin * spin) * (
        np.cbrt(1.0 + spin) + np.cbrt(1.0 - spin)
    )
    z2 = np.sqrt(3.0 * spin * spin + z1 * z1)
    root = np.sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2))
    return float(3.0 + z2 - np.sign(spin if spin != 0.0 else 1.0) * root)


def load_panel(
    filename: Path,
    crop: tuple[int, int, int, int] | None,
    size: int,
) -> np.ndarray:
    """Load, optionally crop, and resize an RGB image to a square array."""
    image = Image.open(filename).convert("RGB")
    if crop is not None:
        left, top, right, bottom = crop
        if right <= left or bottom <= top:
            raise ValueError(f"Invalid crop rectangle for {filename}: {crop}")
        image = image.crop((left, top, right, bottom))

    # LANCZOS gives a good overlay, while the LUT-distance cut below removes
    # most mixed-color pixels created at sharp contour and disk boundaries.
    image = image.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float64) / 255.0


def build_colormap_decoder(
    cmap_name: str,
    lut_size: int,
    vmin: float,
    vmax: float,
) -> tuple[cKDTree, np.ndarray]:
    cmap = plt.colormaps[cmap_name]
    locations = np.linspace(0.0, 1.0, lut_size)
    rgb = cmap(locations)[:, :3]
    values = vmin + locations * (vmax - vmin)
    return cKDTree(rgb), values


def decode_colormap(
    rgb_image: np.ndarray,
    tree: cKDTree,
    lut_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode every RGB pixel to its nearest colormap value and distance."""
    height, width, _ = rgb_image.shape
    distance, index = tree.query(rgb_image.reshape(-1, 3), workers=-1)
    return (
        lut_values[index].reshape(height, width),
        distance.reshape(height, width),
    )


def rasterize_raw_disk(
    filename: Path,
    shape: tuple[int, int],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    rho_min: float,
    rho_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize raw ray values onto the exact pixel coordinates of the PNG."""
    try:
        disk = np.load(filename, mmap_mode="r", allow_pickle=False)
    except ValueError:
        # Some older Fenrir conversion scripts produce arrays that cannot be
        # memory mapped. They are still safe to load as ordinary numeric data.
        disk = np.load(filename, allow_pickle=True)

    if disk.ndim != 2 or disk.shape[0] < 9:
        raise ValueError(
            f"Expected a disk array with shape (at least 9, N); got {disk.shape}."
        )

    x = np.asarray(disk[0], dtype=np.float64)
    y = np.asarray(disk[1], dtype=np.float64)
    g = np.asarray(disk[2], dtype=np.float64)
    rho = np.asarray(disk[8], dtype=np.float64)

    height, width = shape
    xmin, xmax = xlim
    ymin, ymax = ylim

    ray_good = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(g)
        & np.isfinite(rho)
        & (x >= xmin)
        & (x <= xmax)
        & (y >= ymin)
        & (y <= ymax)
        & (g > 0.0)
        & (rho >= rho_min)
        & (rho <= rho_max)
    )

    x = x[ray_good]
    y = y[ray_good]
    logg = np.log10(g[ray_good])
    rho = rho[ray_good]

    # Image rows run from top to bottom, so the y mapping is reversed.
    pixel_x = np.rint((x - xmin) / (xmax - xmin) * (width - 1)).astype(int)
    pixel_y = np.rint((ymax - y) / (ymax - ymin) * (height - 1)).astype(int)
    pixel_x = np.clip(pixel_x, 0, width - 1)
    pixel_y = np.clip(pixel_y, 0, height - 1)
    flat_index = pixel_y * width + pixel_x

    count = np.bincount(flat_index, minlength=height * width)
    sum_logg = np.bincount(
        flat_index, weights=logg, minlength=height * width
    )
    sum_rho = np.bincount(
        flat_index, weights=rho, minlength=height * width
    )

    occupied = count.reshape(height, width) > 0
    raw_logg = np.full((height, width), np.nan, dtype=np.float64)
    raw_rho = np.full((height, width), np.nan, dtype=np.float64)
    raw_logg[occupied] = (
        sum_logg.reshape(height, width)[occupied]
        / count.reshape(height, width)[occupied]
    )
    raw_rho[occupied] = (
        sum_rho.reshape(height, width)[occupied]
        / count.reshape(height, width)[occupied]
    )

    return occupied, raw_logg, raw_rho, count.reshape(height, width)


def print_statistics(name: str, delta: np.ndarray) -> dict[str, float | int]:
    delta = np.asarray(delta, dtype=np.float64)
    delta = delta[np.isfinite(delta)]
    if delta.size == 0:
        raise ValueError(f"No finite pixels available for comparison: {name}")

    absolute = np.abs(delta)
    stats: dict[str, float | int] = {
        "pixels": int(delta.size),
        "mean_signed_log10_g": float(np.mean(delta)),
        "median_signed_log10_g": float(np.median(delta)),
        "mean_absolute_log10_g": float(np.mean(absolute)),
        "rmse_log10_g": float(np.sqrt(np.mean(delta * delta))),
        "p90_absolute_log10_g": float(np.percentile(absolute, 90.0)),
        "p95_absolute_log10_g": float(np.percentile(absolute, 95.0)),
        "fraction_within_0.005": float(np.mean(absolute < 0.005)),
        "fraction_within_0.010": float(np.mean(absolute < 0.010)),
        "mean_g_ratio": float(np.mean(np.power(10.0, delta))),
        "median_g_ratio": float(np.median(np.power(10.0, delta))),
    }

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Pixels:                         {stats['pixels']}")
    print(f"Mean signed difference:         {stats['mean_signed_log10_g']:.8f}")
    print(f"Median signed difference:       {stats['median_signed_log10_g']:.8f}")
    print(f"Mean absolute difference:       {stats['mean_absolute_log10_g']:.8f}")
    print(f"RMSE:                           {stats['rmse_log10_g']:.8f}")
    print(f"90th-percentile abs difference: {stats['p90_absolute_log10_g']:.8f}")
    print(f"95th-percentile abs difference: {stats['p95_absolute_log10_g']:.8f}")
    print(f"Fraction within 0.005:          {stats['fraction_within_0.005']:.6f}")
    print(f"Fraction within 0.010:          {stats['fraction_within_0.010']:.6f}")
    print(f"Mean g ratio:                   {stats['mean_g_ratio']:.6f}")
    print(f"Median g ratio:                 {stats['median_g_ratio']:.6f}")
    return stats


def save_scalar_map(
    filename: Path,
    values: np.ndarray,
    label: str,
    cmap: str,
    vmin: float,
    vmax: float,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    image = ax.imshow(values, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_axis_off()
    fig.colorbar(image, ax=ax, label=label)
    fig.savefig(filename, dpi=250)
    plt.close(fig)


def binned_summary(
    coordinate: np.ndarray,
    residual: np.ndarray,
    valid: np.ndarray,
    edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centers = 0.5 * (edges[:-1] + edges[1:])
    median = np.full(centers.shape, np.nan)
    p16 = np.full(centers.shape, np.nan)
    p84 = np.full(centers.shape, np.nan)

    for index in range(centers.size):
        selected = (
            valid
            & (coordinate >= edges[index])
            & (coordinate < edges[index + 1])
        )
        sample = residual[selected]
        if sample.size >= 20:
            median[index], p16[index], p84[index] = np.percentile(
                sample, [50.0, 16.0, 84.0]
            )
    return centers, median, p16, p84


def main() -> None:
    args = parse_arguments()
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)

    paper = load_panel(args.paper_image, args.paper_crop, args.size)
    mine = load_panel(args.mine_image, args.mine_crop, args.size)

    rho_min = kerr_isco(args.spin) if args.rho_min is None else args.rho_min
    print(f"ISCO / rho minimum: {rho_min}")

    tree, lut_values = build_colormap_decoder(
        args.cmap, args.lut_size, args.vmin, args.vmax
    )
    paper_logg, paper_distance = decode_colormap(paper, tree, lut_values)
    mine_logg, mine_distance = decode_colormap(mine, tree, lut_values)

    occupied, raw_logg, raw_rho, ray_count = rasterize_raw_disk(
        args.disk_npy,
        paper.shape[:2],
        tuple(args.xlim),
        tuple(args.ylim),
        rho_min,
        args.rho_max,
    )

    disk_mask = occupied.copy()
    if args.disk_dilate > 0:
        disk_mask = binary_dilation(disk_mask, iterations=args.disk_dilate)

    # The raw-value comparisons require an occupied pixel; the paper-versus-
    # mine comparison can additionally use tiny gaps filled by disk dilation.
    paper_color_valid = disk_mask & (paper_distance <= args.color_tolerance)
    mine_color_valid = disk_mask & (mine_distance <= args.color_tolerance)
    decoded_valid = paper_color_valid & mine_color_valid
    if args.erode > 0:
        decoded_valid = binary_erosion(decoded_valid, iterations=args.erode)

    raw_valid = decoded_valid & occupied & np.isfinite(raw_logg)

    disk_pixels = int(np.count_nonzero(disk_mask))
    compared_pixels = int(np.count_nonzero(decoded_valid))
    raw_compared_pixels = int(np.count_nonzero(raw_valid))
    print(f"Disk-mask pixels: {disk_pixels}")
    print(
        "Paper color-valid pixels: "
        f"{np.count_nonzero(paper_color_valid)} "
        f"({np.mean(paper_color_valid[disk_mask]):.6f} of disk)"
    )
    print(
        "Mine color-valid pixels:  "
        f"{np.count_nonzero(mine_color_valid)} "
        f"({np.mean(mine_color_valid[disk_mask]):.6f} of disk)"
    )
    print(f"Paper/mine compared pixels: {compared_pixels}")
    print(f"Raw-reference compared pixels: {raw_compared_pixels}")
    print(f"Fraction of disk compared: {compared_pixels / disk_pixels:.6f}")

    if compared_pixels == 0:
        raise RuntimeError(
            "No pixels passed the comparison mask. Check the panel crops, "
            "colormap, axis limits, and --color-tolerance."
        )

    mine_minus_paper = mine_logg - paper_logg
    mine_minus_raw = mine_logg - raw_logg
    paper_minus_raw = paper_logg - raw_logg

    statistics = {
        "parameters": {
            "spin": args.spin,
            "rho_min": rho_min,
            "rho_max": args.rho_max,
            "xlim": list(args.xlim),
            "ylim": list(args.ylim),
            "colormap": args.cmap,
            "vmin": args.vmin,
            "vmax": args.vmax,
            "color_tolerance": args.color_tolerance,
            "disk_pixels": disk_pixels,
            "paper_mine_compared_pixels": compared_pixels,
            "raw_reference_compared_pixels": raw_compared_pixels,
            "fraction_of_disk_compared": compared_pixels / disk_pixels,
        },
        "mine_minus_paper": print_statistics(
            "Mine minus paper: decoded log10(g)",
            mine_minus_paper[decoded_valid],
        ),
        "mine_minus_raw": print_statistics(
            "Mine PNG minus raw NPY: rendering/decoding baseline",
            mine_minus_raw[raw_valid],
        ),
        "paper_minus_raw": print_statistics(
            "Paper PNG minus raw NPY",
            paper_minus_raw[raw_valid],
        ),
    }

    with open(prefix.with_name(prefix.name + "_statistics.json"), "w") as stream:
        json.dump(statistics, stream, indent=2)

    difference_map = np.full(paper.shape[:2], np.nan)
    difference_map[decoded_valid] = mine_minus_paper[decoded_valid]
    save_scalar_map(
        prefix.with_name(prefix.name + "_mine_minus_paper.png"),
        difference_map,
        r"$\log_{10}(g)_{\rm mine}-\log_{10}(g)_{\rm paper}$",
        "coolwarm",
        -args.residual_limit,
        args.residual_limit,
    )

    baseline_map = np.full(paper.shape[:2], np.nan)
    baseline_map[raw_valid] = mine_minus_raw[raw_valid]
    save_scalar_map(
        prefix.with_name(prefix.name + "_mine_minus_raw.png"),
        baseline_map,
        r"$\log_{10}(g)_{\rm mine\ PNG}-\log_{10}(g)_{\rm raw}$",
        "coolwarm",
        -args.residual_limit,
        args.residual_limit,
    )

    paper_raw_map = np.full(paper.shape[:2], np.nan)
    paper_raw_map[raw_valid] = paper_minus_raw[raw_valid]
    save_scalar_map(
        prefix.with_name(prefix.name + "_paper_minus_raw.png"),
        paper_raw_map,
        r"$\log_{10}(g)_{\rm paper}-\log_{10}(g)_{\rm raw}$",
        "coolwarm",
        -args.residual_limit,
        args.residual_limit,
    )

    # Coverage categories make it clear which image failed color decoding:
    # 0 outside disk, 1 both rejected, 2 paper rejected, 3 mine rejected,
    # and 4 accepted in both images.
    coverage = np.zeros(paper.shape[:2], dtype=np.uint8)
    coverage[disk_mask] = 1
    coverage[disk_mask & ~paper_color_valid & mine_color_valid] = 2
    coverage[disk_mask & paper_color_valid & ~mine_color_valid] = 3
    coverage[decoded_valid] = 4
    coverage_cmap = ListedColormap(
        ["black", "0.45", "tab:red", "tab:blue", "white"]
    )
    fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    ax.imshow(coverage, origin="upper", cmap=coverage_cmap, vmin=0, vmax=4)
    ax.set_title(
        "black: outside   gray: both rejected   red: paper rejected\n"
        "blue: mine rejected   white: compared"
    )
    ax.set_axis_off()
    fig.savefig(prefix.with_name(prefix.name + "_coverage.png"), dpi=250)
    plt.close(fig)

    # Distance to the requested colormap. Large, spatially coherent regions
    # indicate that a source used a similar-looking but numerically different
    # palette; isolated thin lines are normally contours and text.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    distance_limit = max(args.color_tolerance * 2.0, 0.20)
    first = axes[0].imshow(
        np.where(disk_mask, paper_distance, np.nan),
        origin="upper",
        cmap="magma",
        vmin=0.0,
        vmax=distance_limit,
    )
    axes[0].set_title("Paper: distance from colormap")
    axes[1].imshow(
        np.where(disk_mask, mine_distance, np.nan),
        origin="upper",
        cmap="magma",
        vmin=0.0,
        vmax=distance_limit,
    )
    axes[1].set_title("Mine: distance from colormap")
    for ax in axes:
        ax.set_axis_off()
    fig.colorbar(first, ax=axes.tolist(), label="nearest-colormap RGB distance")
    fig.savefig(prefix.with_name(prefix.name + "_color_distance.png"), dpi=250)
    plt.close(fig)

    # Fifty-fifty overlay. Misregistration appears as doubled contours or a
    # colored fringe around the disk boundary.
    overlay = 0.5 * paper + 0.5 * mine
    Image.fromarray(np.uint8(np.clip(overlay * 255.0, 0, 255))).save(
        prefix.with_name(prefix.name + "_overlay.png")
    )

    # Decode views are helpful for confirming that the nearest-colormap step
    # did not reverse or otherwise corrupt the color scale.
    decoded_paper_view = np.full(paper.shape[:2], np.nan)
    decoded_mine_view = np.full(paper.shape[:2], np.nan)
    decoded_paper_view[decoded_valid] = paper_logg[decoded_valid]
    decoded_mine_view[decoded_valid] = mine_logg[decoded_valid]
    save_scalar_map(
        prefix.with_name(prefix.name + "_decoded_paper.png"),
        decoded_paper_view,
        r"paper $\log_{10}(g)$",
        args.cmap,
        args.vmin,
        args.vmax,
    )
    save_scalar_map(
        prefix.with_name(prefix.name + "_decoded_mine.png"),
        decoded_mine_view,
        r"mine $\log_{10}(g)$",
        args.cmap,
        args.vmin,
        args.vmax,
    )

    # Radial residual summary: a nearly constant offset with radius suggests
    # a color-scale calibration difference. Structured radial trends suggest
    # a mismatch in the disk transfer calculation or image registration.
    radial_edges = np.linspace(rho_min, args.rho_max, args.radial_bins + 1)
    centers, median, p16, p84 = binned_summary(
        raw_rho, mine_minus_paper, raw_valid, radial_edges
    )
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.plot(centers, median, color="tab:blue", label="median")
    ax.fill_between(centers, p16, p84, color="tab:blue", alpha=0.25, label="16–84%")
    ax.set_xlabel(r"emission radius $\rho\ [r_g]$")
    ax.set_ylabel(r"$\log_{10}(g)_{\rm mine}-\log_{10}(g)_{\rm paper}$")
    ax.set_title("Residual as a function of emission radius")
    ax.legend()
    fig.savefig(prefix.with_name(prefix.name + "_residual_by_radius.png"), dpi=250)
    plt.close(fig)

    # Left/right residuals help identify Doppler/asymmetry errors. A genuine
    # velocity or inclination mismatch often changes sign across the image,
    # unlike a predominantly radial mismatch.
    height, width = paper.shape[:2]
    x_pixel_coordinate = np.broadcast_to(
        np.linspace(args.xlim[0], args.xlim[1], width), (height, width)
    )
    x_edges = np.linspace(args.xlim[0], args.xlim[1], 33)
    x_centers, x_median, x_p16, x_p84 = binned_summary(
        x_pixel_coordinate, mine_minus_paper, decoded_valid, x_edges
    )
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.axvline(0.0, color="0.5", linewidth=1, linestyle="--")
    ax.plot(x_centers, x_median, color="tab:orange", label="median")
    ax.fill_between(
        x_centers, x_p16, x_p84, color="tab:orange", alpha=0.25, label="16–84%"
    )
    ax.set_xlabel(r"image-plane $x\ [r_g]$")
    ax.set_ylabel(r"$\log_{10}(g)_{\rm mine}-\log_{10}(g)_{\rm paper}$")
    ax.set_title("Residual across the approaching/receding sides")
    ax.legend()
    fig.savefig(prefix.with_name(prefix.name + "_residual_by_x.png"), dpi=250)
    plt.close(fig)

    np.savez_compressed(
        prefix.with_name(prefix.name + "_numerical_results.npz"),
        valid=decoded_valid,
        raw_valid=raw_valid,
        paper_logg=paper_logg,
        mine_logg=mine_logg,
        raw_logg=raw_logg,
        raw_rho=raw_rho,
        ray_count=ray_count,
        mine_minus_paper=difference_map,
        mine_minus_raw=baseline_map,
        paper_minus_raw=paper_raw_map,
    )

    print(f"\nSaved results with prefix: {prefix}")


if __name__ == "__main__":
    main()
