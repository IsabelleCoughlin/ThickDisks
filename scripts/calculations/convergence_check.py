#!/usr/bin/env python3

import sys
from pathlib import Path

import numpy as np


# Usage:
#
# python make_image_size_profile.py \
#     output_profile.npz \
#     spin \
#     outer_radius \
#     image_size \
#     emissivity_hist3.npy \
#     disk_cat3.npy

if len(sys.argv) != 7:
    raise SystemExit(
        "Usage:\n"
        "python make_image_size_profile.py "
        "output_profile.npz spin outer_radius image_size "
        "emissivity_file disk_cat3.npy"
    )

profile_out = Path(sys.argv[1])
spin = float(sys.argv[2])
outer_radius = float(sys.argv[3])
image_size = float(sys.argv[4])
emissivity_file = Path(sys.argv[5])
disk_file = Path(sys.argv[6])
#NUM_BIN = int(sys.argv[7])

if not disk_file.exists():
    raise FileNotFoundError(disk_file)

if not emissivity_file.exists():
    raise FileNotFoundError(emissivity_file)

profile_out.parent.mkdir(parents=True, exist_ok=True)


def r_isco(a):
    if not -1.0 <= a <= 1.0:
        raise ValueError(f"Spin must be in [-1, 1], received {a}")

    z1 = (
        1.0
        + (1.0 - a**2) ** (1.0 / 3.0)
        * (
            (1.0 + a) ** (1.0 / 3.0)
            + (1.0 - a) ** (1.0 / 3.0)
        )
    )

    z2 = np.sqrt(3.0 * a**2 + z1**2)

    root = np.sqrt(
        (3.0 - z1)
        * (3.0 + z1 + 2.0 * z2)
    )

    if a < 0:
        return 3.0 + z2 + root

    return 3.0 + z2 - root


def load_emissivity(filename):
    em = np.load(filename, allow_pickle=True)

    em_rho = np.asarray(em[0][0], dtype=float).ravel()
    em_flux = np.asarray(em[0][1], dtype=float).ravel()

    good = (
        np.isfinite(em_rho)
        & np.isfinite(em_flux)
        & (em_rho > 0.0)
        & (em_flux >= 0.0)
    )

    em_rho = em_rho[good]
    em_flux = em_flux[good]

    order = np.argsort(em_rho)

    return em_rho[order], em_flux[order]

def infer_radial_bin_edges(centers):
    """
    Infer radial-bin edges from ordered bin centers.

    Uses geometric midpoints for approximately logarithmic spacing
    and arithmetic midpoints otherwise.
    """

    centers = np.asarray(centers, dtype=float)

    if centers.ndim != 1 or centers.size < 2:
        raise ValueError(
            "At least two radial-bin centers are required."
        )

    if np.any(~np.isfinite(centers)):
        raise ValueError(
            "Radial-bin centers contain nonfinite values."
        )

    if np.any(np.diff(centers) <= 0.0):
        raise ValueError(
            "Radial-bin centers must be strictly increasing."
        )

    log_steps = np.diff(np.log(centers))

    approximately_log_spaced = np.allclose(
        log_steps,
        np.median(log_steps),
        rtol=1.0e-2,
        atol=1.0e-10,
    )

    edges = np.empty(centers.size + 1, dtype=float)

    if approximately_log_spaced:
        edges[1:-1] = np.sqrt(
            centers[:-1] * centers[1:]
        )

        edges[0] = (
            centers[0] ** 2 / edges[1]
        )

        edges[-1] = (
            centers[-1] ** 2 / edges[-2]
        )

        spacing_type = "logarithmic"

    else:
        edges[1:-1] = 0.5 * (
            centers[:-1] + centers[1:]
        )

        edges[0] = (
            centers[0]
            - 0.5 * (centers[1] - centers[0])
        )

        edges[-1] = (
            centers[-1]
            + 0.5 * (centers[-1] - centers[-2])
        )

        spacing_type = "linear/nonlogarithmic"

    return edges, spacing_type

def check_screen_coverage(disk, requested_outer_radius):
    g = np.asarray(disk[2], dtype=float).ravel()
    radius = np.asarray(disk[8], dtype=float).ravel()

    n_side = int(round(np.sqrt(radius.size)))

    if n_side * n_side != radius.size:
        raise ValueError(
            f"{radius.size} rays cannot form a square image."
        )

    g_grid = g.reshape(n_side, n_side)
    radius_grid = radius.reshape(n_side, n_side)

    boundaries = {
        "bottom": (radius_grid[0, :], g_grid[0, :]),
        "top": (radius_grid[-1, :], g_grid[-1, :]),
        "left": (radius_grid[:, 0], g_grid[:, 0]),
        "right": (radius_grid[:, -1], g_grid[:, -1]),
    }

    side_minima = {}

    for name, (boundary_radius, boundary_g) in boundaries.items():
        good = (
            np.isfinite(boundary_radius)
            & np.isfinite(boundary_g)
            & (boundary_g > 0.0)
        )

        finite_fraction = np.mean(good)

        if not np.any(good):
            raise ValueError(
                f"No valid rays were found on the {name} boundary."
            )

        side_minima[name] = np.min(boundary_radius[good])

        print(
            f"{name:>6}: "
            f"finite fraction={finite_fraction:.6f}, "
            f"minimum radius={side_minima[name]:.6f}"
        )

    safe_rmax = min(side_minima.values())

    print("Requested outer radius:", requested_outer_radius)
    print("Safely covered radius:", safe_rmax)
    print("Coverage passed:", safe_rmax >= requested_outer_radius)

    return safe_rmax, n_side


def make_line_profile(
    disk_filename,
    emissivity_filename,
    a,
    r_out,
    img_size,
    bins,
):
    disk = np.load(disk_filename, allow_pickle=True)

    safe_rmax, n_side = check_screen_coverage(
        disk,
        requested_outer_radius=r_out,
    )

    if safe_rmax < r_out:
        raise ValueError(
            f"Image does not fully cover r={r_out}. "
            f"Safe coverage reaches only r={safe_rmax:.6f}."
        )

    g = np.asarray(disk[2], dtype=float).ravel()
    radius = np.asarray(disk[8], dtype=float).ravel()

    inner_radius = r_isco(a)

    em_rho, em_flux = load_emissivity(
        emissivity_filename
    )
    em_edges, spacing_type = infer_radial_bin_edges(
        em_rho
    )

    inner_bin_width = em_edges[1] - em_edges[0]
    outer_bin_width = em_edges[-1] - em_edges[-2]

    # Allow a small fraction of one radial bin for edge reconstruction
    # and stored-number rounding.
    inner_tolerance = max(
        1.0e-3,
        0.01 * inner_bin_width,
    )

    outer_tolerance = max(
        1.0e-3,
        0.01 * outer_bin_width,
    )

    print("First radial-bin width:", inner_bin_width)
    print("Last radial-bin width:", outer_bin_width)
    print("Inner edge tolerance:", inner_tolerance)
    print("Outer edge tolerance:", outer_tolerance)

    emissivity_inner_edge = em_edges[0]
    emissivity_outer_edge = em_edges[-1]

    print("Emissivity radial spacing:", spacing_type)
    print(
        "Emissivity center range:",
        em_rho[0],
        em_rho[-1],
    )
    print(
        "Inferred emissivity edge range:",
        emissivity_inner_edge,
        emissivity_outer_edge,
    )

    coverage_tolerance = 1.0e-3
    if emissivity_inner_edge > inner_radius + inner_tolerance:
        raise ValueError(
            "Emissivity genuinely begins outside the disk inner radius: "
            f"inferred inner edge={emissivity_inner_edge}, "
            f"ISCO={inner_radius}, "
            f"tolerance={inner_tolerance}."
        )

    if emissivity_outer_edge < r_out - outer_tolerance:
        raise ValueError(
            "Emissivity genuinely ends inside the disk outer radius: "
            f"inferred outer edge={emissivity_outer_edge}, "
            f"requested outer radius={r_out}, "
            f"tolerance={outer_tolerance}."
        )
    valid = (
        np.isfinite(g)
        & np.isfinite(radius)
        & (g >= bins[0])
        & (g < bins[-1])
        & (radius >= inner_radius)
        & (radius <= r_out)
    )

    spec_g = g[valid]
    spec_radius = radius[valid]

    input_rays = g.size
    selected_rays = spec_g.size
    selected_fraction = selected_rays / input_rays

    if selected_rays == 0:
        raise ValueError("No rays passed the profile cuts.")
    radial_tolerance = 1.0e-3

    selected_rmin = np.min(spec_radius)
    selected_rmax = np.max(spec_radius)

    inner_gap = emissivity_inner_edge - selected_rmin
    outer_gap = selected_rmax - emissivity_outer_edge

    print("Selected disk radius range:", selected_rmin, selected_rmax)
    print(
        "Emissivity inferred edge range:",
        emissivity_inner_edge,
        emissivity_outer_edge,
    )
    print("Inner coverage gap:", inner_gap)
    print("Outer coverage gap:", outer_gap)

    if selected_rmin < emissivity_inner_edge - inner_tolerance:
        raise ValueError(
            "Selected disk radii genuinely extend below the emissivity grid: "
            f"selected minimum={selected_rmin}, "
            f"emissivity inner edge={emissivity_inner_edge}, "
            f"gap={inner_gap}, "
            f"tolerance={inner_tolerance}."
        )

    if selected_rmax > emissivity_outer_edge + outer_tolerance:
        raise ValueError(
            "Selected disk radii genuinely extend above the emissivity grid: "
            f"selected maximum={selected_rmax}, "
            f"emissivity outer edge={emissivity_outer_edge}, "
            f"gap={outer_gap}, "
            f"tolerance={outer_tolerance}."
        )

    if selected_rmin < emissivity_inner_edge:
        print(
            "Warning: selected disk radii extend slightly below the "
            "reconstructed emissivity edge, but remain within tolerance."
        )

    if selected_rmax > emissivity_outer_edge:
        print(
            "Warning: selected disk radii extend slightly above the "
            "reconstructed emissivity edge, but remain within tolerance."
        )

    local_emissivity = np.interp(
        spec_radius,
        em_rho,
        em_flux,
        left=em_flux[0],
        right=em_flux[-1],
    )

    print(
        "Disk radii receiving emissivity:",
        np.min(spec_radius),
        np.max(spec_radius),
    )

    pixel_width = img_size / n_side
    pixel_area = pixel_width**2

    weights = (
        local_emissivity
        * spec_g**3
        * pixel_area
    )

    hist, edges = np.histogram(
        spec_g,
        bins=bins,
        weights=weights,
    )

    bin_widths = np.diff(edges)
    hist = hist / bin_widths

    centers = 0.5 * (edges[:-1] + edges[1:])

    total_flux = np.sum(hist * bin_widths)

    if not np.isfinite(total_flux) or total_flux <= 0.0:
        raise ValueError(
            f"Invalid total line flux: {total_flux}"
        )

    area_normalized_flux = hist / total_flux
    coverage_passed = safe_rmax >= r_out


    centroid_g = (
        np.sum(centers * hist * bin_widths)
        / total_flux
    )

    peak_g = centers[np.argmax(hist)]

    print("Image size:", img_size)
    print("N:", n_side)
    print("Pixel width:", pixel_width)
    print("Pixel area:", pixel_area)
    print("Input rays:", input_rays)
    print("Expected rays from N^2:", n_side**2)
    print("Selected rays:", selected_rays)
    print("Selected fraction:", selected_fraction)
    print("Coverage passed:", coverage_passed)
    print("Total flux:", total_flux)
    print("Peak g:", peak_g)
    print("Centroid g:", centroid_g)

    return {
        "energy": centers,
        "energy_edges": edges,
        "flux": hist,
        "area_normalized_flux": area_normalized_flux,
        "safe_rmax": safe_rmax,
        "coverage_passed": coverage_passed,
        "n_side": n_side,
        "pixel_width": pixel_width,
        "pixel_area": pixel_area,
        "input_rays": input_rays,
        "selected_rays": selected_rays,
        "selected_fraction": selected_fraction,
        "total_flux": total_flux,
        "peak_g": peak_g,
        "centroid_g": centroid_g,
    }


# Keep these exact bins fixed for every image-size run.
energy_bins = np.linspace(0.0, 2.0, 161)

result = make_line_profile(
    disk_filename=disk_file,
    emissivity_filename=emissivity_file,
    a=spin,
    r_out=outer_radius,
    img_size=image_size,
    bins=energy_bins,
)
np.savez(
    profile_out,
    energy=result["energy"],
    energy_edges=result["energy_edges"],
    flux=result["flux"],
    area_normalized_flux=result["area_normalized_flux"],
    image_size=image_size,
    n_side=result["n_side"],
    pixel_width=result["pixel_width"],
    pixel_area=result["pixel_area"],
    safe_rmax=result["safe_rmax"],
    coverage_passed=result["coverage_passed"],
    input_rays=result["input_rays"],
    selected_rays=result["selected_rays"],
    selected_fraction=result["selected_fraction"],
    total_flux=result["total_flux"],
    peak_g=result["peak_g"],
    centroid_g=result["centroid_g"],
    spin=spin,
    outer_radius=outer_radius,
    disk_file=str(disk_file),
    emissivity_file=str(emissivity_file),
)

print("Saved:", profile_out)