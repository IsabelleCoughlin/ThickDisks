#!/usr/bin/env python3

from pathlib import Path
import re


ROOT = Path(
    "/deac/phy/cardenasGrp/cougig23/"
    "fenrir_reflection/software/fenrir_rt"
)

DISK_ROOT = ROOT / "outputs/grid_tests_line_profs/disks"
EMISSIVITY_ROOT = ROOT / "outputs/grid_tests_line_profs/emissivities"
CASE_FILE = ROOT / "jobs/line_profile_cases.tsv"


disk_pattern = re.compile(
    r"^a(?P<spin>-?\d+(?:\.\d+)?)"
    r"_i(?P<inclination>-?\d+(?:\.\d+)?)"
    r"_size(?P<image_size>\d+)"
    r"_N(?P<N>\d+)$"
)



def decode_token(value: str) -> float:
    """Convert strings such as 0p9 or m0p5 into floats."""
    return float(value.replace("m", "-").replace("p", "."))


def encode_token(value: float) -> str:
    """Convert floats into filename-safe strings such as 0p9."""
    return f"{value:g}".replace("-", "m").replace(".", "p")

emissivity_pattern = re.compile(
    r"^a(?P<spin>[0-9pm]+)"
    r"_h(?P<height>[0-9pm]+)"
    r"_(?:N)?(?P<num_photons>\d+)"
    r"_bins_(?P<num_bins>\d+)$"
)



allowed_photon_counts = {
    5_000_000,
    15_000_000,
}

disks = []

for path in sorted(DISK_ROOT.iterdir()):
    if not path.is_dir():
        continue

    match = disk_pattern.match(path.name)
    if match is None:
        continue

    # Use only the selected converged disk resolution.
    if int(match.group("image_size")) != 80:
        continue

    if int(match.group("N")) != 2000:
        continue

    disks.append(
        {
            "spin": float(match.group("spin")),
            "inclination": float(match.group("inclination")),
            "image_size": int(match.group("image_size")),
            "directory": path,
        }
    )


emissivities = []


emissivity_by_case = {}

for path in sorted(EMISSIVITY_ROOT.iterdir()):
    if not path.is_dir():
        continue

    match = emissivity_pattern.match(path.name)

    if match is None:
        print(f"Skipped unrecognized directory: {path.name}")
        continue

    num_photons = int(match.group("num_photons"))
    num_bins = int(match.group("num_bins"))

    if num_photons not in allowed_photon_counts:
        print(f"Skipped photon count {num_photons}: {path.name}")
        continue

    if num_bins != 150:
        print(f"Skipped radial-bin count {num_bins}: {path.name}")
        continue

    spin = decode_token(match.group("spin"))
    height = decode_token(match.group("height"))

    candidate = {
        "spin": spin,
        "height": height,
        "num_photons": num_photons,
        "directory": path,
    }

    key = (spin, height)
    existing = emissivity_by_case.get(key)

    # If both 5 million and 15 million exist for the same
    # spin and height, use the higher-photon calculation.
    if existing is None or num_photons > existing["num_photons"]:
        emissivity_by_case[key] = candidate


emissivities = sorted(
    emissivity_by_case.values(),
    key=lambda item: (item["spin"], item["height"]),
)


rows = []

for disk in disks:
    for emissivity in emissivities:
        # A disk and emissivity can only be combined if spins agree.
        if abs(disk["spin"] - emissivity["spin"]) > 1.0e-8:
            continue

        tag = (
            f"a{encode_token(disk['spin'])}"
            f"_i{encode_token(disk['inclination'])}"
            f"_h{encode_token(emissivity['height'])}"
        )

        rows.append(
            (
                disk["spin"],
                disk["inclination"],
                emissivity["height"],
                disk["image_size"],
                disk["directory"],
                emissivity["directory"],
                tag,
            )
        )


rows.sort(key=lambda row: (row[0], row[1], row[2]))

CASE_FILE.parent.mkdir(parents=True, exist_ok=True)

with CASE_FILE.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(
            "\t".join(str(value) for value in row) + "\n"
        )


print(f"Found {len(disks)} disk directories")
print(f"Found {len(emissivities)} emissivity directories")
print(f"Created {len(rows)} matched cases")
print(f"Saved: {CASE_FILE}")

if len(rows) != 27:
    print()
    print("Warning: expected 27 cases for a 3 x 3 x 3 grid.")
    print("Inspect the available directory names.")