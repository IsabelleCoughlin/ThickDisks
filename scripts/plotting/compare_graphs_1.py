from PIL import Image, ImageChops
import matplotlib.pyplot as plt
'''
paper = Image.open("OG_paper_plot.png").convert("RGB")
mine = Image.open("MY_plot.png").convert("RGB")

# Crop first if either image contains margins outside the black axes.
# paper = paper.crop((left, top, right, bottom))
# mine = mine.crop((left, top, right, bottom))

comparison_size = (1000, 1000)

paper = paper.resize(
    comparison_size,
    Image.Resampling.LANCZOS,
)

mine = mine.resize(
    comparison_size,
    Image.Resampling.LANCZOS,
)

# 50/50 overlay
overlay = Image.blend(paper, mine, alpha=0.5)
overlay.save("overlay.png")

# Raw pixel difference
difference = ImageChops.difference(paper, mine)
difference.save("difference.png")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(paper)
axes[0].set_title("Paper")

axes[1].imshow(mine)
axes[1].set_title("Mine")

axes[2].imshow(overlay)
axes[2].set_title("50/50 overlay")

for ax in axes:
    ax.axis("off")

fig.savefig("comparison.png", dpi=250, bbox_inches="tight")
'''
'''
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.spatial import cKDTree
from matplotlib.colors import rgb_to_hsv
from scipy.ndimage import binary_erosion


paper = Image.open("OG_paper_plot.png").convert("RGB")
mine = Image.open("MY_plot.png").convert("RGB")

comparison_size = (1000, 1000)

paper = paper.resize(
    comparison_size,
    Image.Resampling.LANCZOS,
)

mine = mine.resize(
    comparison_size,
    Image.Resampling.LANCZOS,
)

paper = np.asarray(paper, dtype=float) / 255.0
mine = np.asarray(mine, dtype=float) / 255.0

vmin = -0.30
vmax = 0.10

# Construct a high-resolution version of the plotting colormap.
cmap = plt.colormaps["gist_rainbow"]
positions = np.linspace(0.0, 1.0, 4096)
colors = cmap(positions)[:, :3]

tree = cKDTree(colors)

paper_distance, paper_index = tree.query(
    paper.reshape(-1, 3)
)
mine_distance, mine_index = tree.query(
    mine.reshape(-1, 3)
)

paper_logg = vmin + (
    paper_index.reshape(paper.shape[:2]) / 4095.0
) * (vmax - vmin)

mine_logg = vmin + (
    mine_index.reshape(mine.shape[:2]) / 4095.0
) * (vmax - vmin)

# Exclude white background, black contours, labels and poorly
# matched compressed colors.
valid = (
    (paper_distance.reshape(paper.shape[:2]) < 0.08)
    & (mine_distance.reshape(mine.shape[:2]) < 0.08)
)

delta = mine_logg[valid] - paper_logg[valid]

print("Compared pixels:", delta.size)
print("Mean signed difference:", np.mean(delta))
print("Median signed difference:", np.median(delta))
print("Mean absolute difference:", np.mean(np.abs(delta)))
print("RMSE:", np.sqrt(np.mean(delta**2)))
print("90th-percentile absolute difference:",
      np.percentile(np.abs(delta), 90))
print("Fraction within 0.01:",
      np.mean(np.abs(delta) < 0.01))

difference_map = np.full(paper.shape[:2], np.nan)
difference_map[valid] = mine_logg[valid] - paper_logg[valid]

plt.figure(figsize=(7, 7))
plt.imshow(
    difference_map,
    origin="upper",
    cmap="coolwarm",
    vmin=-0.05,
    vmax=0.05,
)

plt.colorbar(
    label=r"$\log_{10}(g)_{\rm mine}-\log_{10}(g)_{\rm paper}$"
)

plt.axis("off")
plt.savefig(
    "logg_difference.png",
    dpi=250,
    bbox_inches="tight",
)
'''
#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import (
    binary_dilation,
    binary_opening,
)


def r_isco(spin):
    """ISCO radius in units of rg for -1 <= spin <= 1."""

    if not -1.0 <= spin <= 1.0:
        raise ValueError("Spin must satisfy -1 <= a <= 1")

    z1 = (
        1.0
        + (1.0 - spin**2)**(1.0 / 3.0)
        * (
            (1.0 + spin)**(1.0 / 3.0)
            + (1.0 - spin)**(1.0 / 3.0)
        )
    )

    z2 = np.sqrt(3.0 * spin**2 + z1**2)

    root = np.sqrt(
        (3.0 - z1)
        * (3.0 + z1 + 2.0 * z2)
    )

    if spin >= 0:
        return 3.0 + z2 - root

    return 3.0 + z2 + root


def load_and_resize_image(filename, size):
    """Load an RGB image and resize it to a square grid."""

    image = Image.open(filename).convert("RGB")

    image = image.resize(
        (size, size),
        Image.Resampling.LANCZOS,
    )

    return np.asarray(image, dtype=float) / 255.0


def decode_colormap(image, cmap_name, vmin, vmax, lut_size=4096):
    """
    Convert RGB pixels into approximate plotted values by finding
    the closest color in the specified Matplotlib colormap.
    """

    cmap = plt.colormaps[cmap_name]

    positions = np.linspace(0.0, 1.0, lut_size)
    colors = cmap(positions)[:, :3]

    tree = cKDTree(colors)

    distances, indices = tree.query(
        image.reshape(-1, 3)
    )

    shape = image.shape[:2]

    distances = distances.reshape(shape)
    indices = indices.reshape(shape)

    values = (
        vmin
        + indices / (lut_size - 1)
        * (vmax - vmin)
    )

    return values, distances


def build_disk_mask(
    disk_filename,
    spin,
    image_shape,
    xmin,
    xmax,
    ymin,
    ymax,
    rho_max,
):
    """
    Construct an image-space mask from the actual ray-tracing data.
    """

    data = np.load(
        disk_filename,
        mmap_mode="r",
    )

    x = np.asarray(data[0], dtype=float)
    y = np.asarray(data[1], dtype=float)
    g = np.asarray(data[2], dtype=float)
    rho = np.asarray(data[8], dtype=float)

    risco = r_isco(spin)

    ray_good = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(g)
        & np.isfinite(rho)
        & (g > 0.0)
        & (rho >= risco)
        & (rho <= rho_max)
    )

    height, width = image_shape

    pixel_x = np.rint(
        (x[ray_good] - xmin)
        / (xmax - xmin)
        * (width - 1)
    ).astype(int)

    # Image row coordinates increase downward.
    pixel_y = np.rint(
        (ymax - y[ray_good])
        / (ymax - ymin)
        * (height - 1)
    ).astype(int)

    inside = (
        (pixel_x >= 0)
        & (pixel_x < width)
        & (pixel_y >= 0)
        & (pixel_y < height)
    )

    pixel_x = pixel_x[inside]
    pixel_y = pixel_y[inside]

    disk_mask = np.zeros(
        (height, width),
        dtype=bool,
    )

    disk_mask[pixel_y, pixel_x] = True

    # Fill small gaps caused by remapping the ray grid.
    disk_mask = binary_dilation(
        disk_mask,
        iterations=1,
    )

    return disk_mask


def find_contour_ink(image):
    """
    Identify thin dark grayscale structures such as contour lines,
    labels and axes. Broad black intensity regions are retained.
    """

    channel_spread = np.ptp(image, axis=2)
    brightness = np.mean(image, axis=2)

    dark_gray = (
        (channel_spread < 0.10)
        & (brightness < 0.55)
    )

    # Broad dark regions are more likely physical zero intensity.
    broad_dark = binary_opening(
        dark_gray,
        structure=np.ones((7, 7), dtype=bool),
    )

    thin_ink = dark_gray & ~broad_dark

    # Include antialiased pixels around the ink.
    return binary_dilation(
        thin_ink,
        iterations=2,
    )


def save_map(
    values,
    filename,
    label,
    vlimit,
    cmap_name="coolwarm",
):
    """Save a signed comparison map."""

    cmap = plt.colormaps[cmap_name].copy()
    cmap.set_bad("white")

    plt.figure(figsize=(7, 7))

    image = plt.imshow(
        values,
        origin="upper",
        cmap=cmap,
        vmin=-vlimit,
        vmax=vlimit,
    )

    plt.colorbar(image, label=label)
    plt.axis("off")

    plt.savefig(
        filename,
        dpi=250,
        bbox_inches="tight",
    )

    plt.close()


def print_statistics(name, values):
    """Print summary statistics for a difference array."""

    print()
    print(name)
    print("-" * len(name))

    print("Pixels:", values.size)
    print("Mean signed difference:", np.mean(values))
    print("Median signed difference:", np.median(values))
    print(
        "Mean absolute difference:",
        np.mean(np.abs(values)),
    )
    print(
        "RMSE:",
        np.sqrt(np.mean(values**2)),
    )
    print(
        "90th-percentile absolute difference:",
        np.percentile(np.abs(values), 90),
    )
    print(
        "Fraction within 0.01:",
        np.mean(np.abs(values) < 0.01),
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare a published intensity-map panel with a "
            "recreated intensity-map panel."
        )
    )

    parser.add_argument(
        "paper_image",
        help="Cropped panel from the paper.",
    )

    parser.add_argument(
        "mine_image",
        help="Cropped recreated panel.",
    )

    parser.add_argument(
        "disk_file",
        help="Raw disk-image NPY file for this panel.",
    )

    parser.add_argument(
        "spin",
        type=float,
        help="Black-hole spin.",
    )

    parser.add_argument(
        "output_prefix",
        help="Prefix for output files.",
    )

    parser.add_argument(
        "--size",
        type=int,
        default=1000,
        help="Comparison image size. Default: 1000.",
    )

    parser.add_argument(
        "--xmin",
        type=float,
        default=-35.0,
    )

    parser.add_argument(
        "--xmax",
        type=float,
        default=35.0,
    )

    parser.add_argument(
        "--ymin",
        type=float,
        default=-35.0,
    )

    parser.add_argument(
        "--ymax",
        type=float,
        default=35.0,
    )

    parser.add_argument(
        "--rho-max",
        type=float,
        default=30.0,
        help="Maximum emitting disk radius.",
    )

    parser.add_argument(
        "--color-tolerance",
        type=float,
        default=0.12,
        help="Maximum RGB-to-colormap distance.",
    )

    args = parser.parse_args()

    output_prefix = Path(args.output_prefix)

    paper = load_and_resize_image(
        args.paper_image,
        args.size,
    )

    mine = load_and_resize_image(
        args.mine_image,
        args.size,
    )

    # Intensity-map plotting settings.
    vmin = 0.0
    vmax = 3.6
    cmap_name = "gnuplot2"

    paper_logI, paper_distance = decode_colormap(
        paper,
        cmap_name,
        vmin,
        vmax,
    )

    mine_logI, mine_distance = decode_colormap(
        mine,
        cmap_name,
        vmin,
        vmax,
    )

    disk_mask = build_disk_mask(
        args.disk_file,
        args.spin,
        paper.shape[:2],
        args.xmin,
        args.xmax,
        args.ymin,
        args.ymax,
        args.rho_max,
    )

    # Remove likely contour lines and labels.
    paper_ink = find_contour_ink(paper)
    mine_ink = find_contour_ink(mine)
    ink_mask = paper_ink | mine_ink

    valid = (
        disk_mask
        & ~ink_mask
        & (paper_distance < args.color_tolerance)
        & (mine_distance < args.color_tolerance)
    )

    disk_pixels = np.count_nonzero(disk_mask)
    valid_pixels = np.count_nonzero(valid)

    print("ISCO:", r_isco(args.spin))
    print("Disk-mask pixels:", disk_pixels)
    print("Compared pixels:", valid_pixels)
    print(
        "Fraction of disk compared:",
        valid_pixels / disk_pixels,
    )

    if valid_pixels == 0:
        raise RuntimeError(
            "No pixels passed the comparison mask. "
            "Check the crop, axis limits and color tolerance."
        )

    paper_values = paper_logI[valid]
    mine_values = mine_logI[valid]

    # Raw intensity difference.
    delta = mine_values - paper_values

    print_statistics(
        "Raw log10(I + 1) difference",
        delta,
    )

    print(
        "Mean multiplicative factor in I + 1:",
        10.0**np.mean(delta),
    )

    # Fit mine = slope * paper + intercept.
    slope, intercept = np.polyfit(
        paper_values,
        mine_values,
        1,
    )

    fitted = slope * paper_values + intercept
    residual = mine_values - fitted

    print()
    print("Linear intensity fit")
    print("--------------------")
    print("Slope:", slope)
    print("Intercept:", intercept)
    print(
        "Post-fit RMSE:",
        np.sqrt(np.mean(residual**2)),
    )

    print_statistics(
        "Post-fit shape residual",
        residual,
    )

    # Median-offset-only residual.
    global_offset = np.median(delta)
    shape_delta = delta - global_offset

    print()
    print("Median global offset:", global_offset)
    print(
        "Median-offset multiplicative factor:",
        10.0**global_offset,
    )

    print_statistics(
        "Residual after removing median offset",
        shape_delta,
    )

    # Create output maps.
    raw_map = np.full(
        paper.shape[:2],
        np.nan,
    )

    fitted_residual_map = np.full(
        paper.shape[:2],
        np.nan,
    )

    shape_map = np.full(
        paper.shape[:2],
        np.nan,
    )

    raw_map[valid] = delta
    fitted_residual_map[valid] = residual
    shape_map[valid] = shape_delta

    raw_limit = max(
        0.05,
        np.percentile(np.abs(delta), 95),
    )

    residual_limit = max(
        0.02,
        np.percentile(np.abs(residual), 95),
    )

    shape_limit = max(
        0.02,
        np.percentile(np.abs(shape_delta), 95),
    )

    save_map(
        raw_map,
        f"{output_prefix}_raw_difference.png",
        (
            r"$\log_{10}(I_{\rm mine}+1)"
            r"-\log_{10}(I_{\rm paper}+1)$"
        ),
        raw_limit,
    )

    save_map(
        fitted_residual_map,
        f"{output_prefix}_postfit_residual.png",
        "Residual after fitted intensity normalization",
        residual_limit,
    )

    save_map(
        shape_map,
        f"{output_prefix}_median_offset_residual.png",
        "Residual after removing median intensity offset",
        shape_limit,
    )

    # Show disk mask and final comparison coverage.
    coverage = np.zeros(
        paper.shape[:2],
        dtype=float,
    )

    coverage[disk_mask] = 0.4
    coverage[valid] = 1.0

    plt.figure(figsize=(7, 7))
    plt.imshow(
        coverage,
        origin="upper",
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    plt.axis("off")
    plt.savefig(
        f"{output_prefix}_coverage.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close()

    # Save a visual overlay.
    plt.figure(figsize=(7, 7))
    plt.imshow(paper)
    plt.imshow(mine, alpha=0.5)
    plt.axis("off")
    plt.savefig(
        f"{output_prefix}_overlay.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close()

    # Save numerical products for later analysis.
    np.savez_compressed(
        f"{output_prefix}_comparison_data.npz",
        valid=valid,
        disk_mask=disk_mask,
        raw_difference=raw_map,
        postfit_residual=fitted_residual_map,
        median_offset_residual=shape_map,
        slope=slope,
        intercept=intercept,
        global_offset=global_offset,
    )


if __name__ == "__main__":
    main()