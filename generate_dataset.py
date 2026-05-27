#!/usr/bin/env python3
"""
generate_openmc_dataset.py
---------------------------
Generate a dataset of (inputs -> outputs) by running OpenMC many times over a
randomly sampled, parameterized fuel-pin model. Intended for training a
*surrogate* model that approximates OpenMC's input->output mapping.

WHAT THE MODEL IS
-----------------
A single cylindrical UO2 fuel pin inside a cladding tube, surrounded by water
moderator, with reflective boundaries (an infinite lattice of identical pins).
This is the classic "pin cell" — the simplest meaningful neutronics benchmark.

INPUTS WE VARY (the surrogate's features):
    - fuel_radius_cm        : radius of the fuel pellet
    - clad_thickness_cm     : thickness of the cladding
    - pitch_cm              : center-to-center pin spacing (sets water amount)
    - enrichment_wt_pct     : U-235 weight % in the uranium
    - fuel_temp_K           : fuel temperature
    - water_density_gcc     : moderator density (proxy for void/temperature)

OUTPUTS WE RECORD (the surrogate's targets):
    - k_eff                 : effective multiplication factor (the headline number)
    - k_eff_std             : its statistical uncertainty
    - mean_flux             : tally-averaged neutron flux in the fuel

IMPORTANT CAVEATS
-----------------
* This is a LEARNING / DEMO surrogate. A surrogate is only as trustworthy as
  your validation of where it breaks. Do not use outputs of a model trained on
  this for any real safety, licensing, or design decision without proper
  neutronics validation against established benchmarks.
* Requires OpenMC AND its nuclear data library. If OPENMC_CROSS_SECTIONS is not
  set, this script will tell you and exit rather than fail cryptically.

USAGE
-----
    python generate_openmc_dataset.py --n 2000 --particles 5000 \
        --batches 50 --inactive 10 --out openmc_dataset.csv

Start SMALL (e.g. --n 20) to confirm everything runs before scaling up.
"""

import argparse
import csv
import os
import random
import sys
import time
import tempfile
import shutil
from pathlib import Path


def preflight_checks():
    """Verify OpenMC and its cross-section data are available before we start."""
    try:
        import openmc  # noqa: F401
    except ImportError:
        sys.exit(
            "ERROR: OpenMC is not importable.\n"
            "Install it (conda recommended):\n"
            "    conda install -c conda-forge openmc\n"
        )

    xs = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not xs or not Path(xs).exists():
        sys.exit(
            "ERROR: OpenMC nuclear data not found.\n\n"
            "OpenMC needs a cross-section library (e.g. ENDF/B-VII.1 or VIII.0).\n"
            "The Python package alone is NOT enough.\n\n"
            "1. Download a library, e.g. from https://openmc.org/data-libraries/\n"
            "2. Point OpenMC at its cross_sections.xml:\n"
            "       export OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml\n\n"
            f"(Currently OPENMC_CROSS_SECTIONS={xs!r})\n"
        )
    print(f"[ok] OpenMC data: {xs}")


def sample_inputs(rng):
    """Draw one random set of physically-plausible pin-cell parameters."""
    fuel_radius = rng.uniform(0.35, 0.50)          # cm
    clad_thickness = rng.uniform(0.05, 0.09)       # cm
    # pitch must comfortably exceed the outer pin diameter; add a water gap
    min_pitch = 2 * (fuel_radius + clad_thickness) + 0.05
    pitch = rng.uniform(min_pitch, min_pitch + 0.6)  # cm
    enrichment = rng.uniform(1.5, 5.0)             # wt % U-235 (LEU range)
    fuel_temp = rng.uniform(600.0, 1200.0)         # K
    water_density = rng.uniform(0.65, 1.00)        # g/cc
    return {
        "fuel_radius_cm": fuel_radius,
        "clad_thickness_cm": clad_thickness,
        "pitch_cm": pitch,
        "enrichment_wt_pct": enrichment,
        "fuel_temp_K": fuel_temp,
        "water_density_gcc": water_density,
    }


def build_and_run(params, particles, batches, inactive, workdir):
    """Build the pin-cell model from params, run OpenMC, return outputs dict."""
    import openmc

    fuel_r = params["fuel_radius_cm"]
    clad_t = params["clad_thickness_cm"]
    pitch = params["pitch_cm"]
    enr = params["enrichment_wt_pct"]
    fuel_T = params["fuel_temp_K"]
    water_rho = params["water_density_gcc"]

    # --- Materials ---
    fuel = openmc.Material(name="fuel")
    fuel.add_element("U", 1.0, enrichment=enr)
    fuel.add_element("O", 2.0)
    fuel.set_density("g/cm3", 10.5)
    fuel.temperature = fuel_T

    clad = openmc.Material(name="clad")  # Zircaloy approx
    clad.add_element("Zr", 1.0)
    clad.set_density("g/cm3", 6.55)

    water = openmc.Material(name="water")
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.set_density("g/cm3", water_rho)
    water.add_s_alpha_beta("c_H_in_H2O")  # thermal scattering — matters a lot

    materials = openmc.Materials([fuel, clad, water])

    # --- Geometry: concentric cylinders in a square pitch cell ---
    clad_outer_r = fuel_r + clad_t
    fuel_cyl = openmc.ZCylinder(r=fuel_r)
    clad_cyl = openmc.ZCylinder(r=clad_outer_r)

    half = pitch / 2.0
    left = openmc.XPlane(x0=-half, boundary_type="reflective")
    right = openmc.XPlane(x0=half, boundary_type="reflective")
    bottom = openmc.YPlane(y0=-half, boundary_type="reflective")
    top = openmc.YPlane(y0=half, boundary_type="reflective")

    fuel_cell = openmc.Cell(name="fuel", fill=fuel, region=-fuel_cyl)
    clad_cell = openmc.Cell(name="clad", fill=clad, region=+fuel_cyl & -clad_cyl)
    water_region = +clad_cyl & +left & -right & +bottom & -top
    water_cell = openmc.Cell(name="water", fill=water, region=water_region)

    root = openmc.Universe(cells=[fuel_cell, clad_cell, water_cell])
    geometry = openmc.Geometry(root)

    # --- Settings ---
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.particles = particles
    settings.batches = batches
    settings.inactive = inactive
    settings.output = {"summary": False, "tallies": False}
    # Sample initial source uniformly inside the fuel
    bounds = [-fuel_r, -fuel_r, -fuel_r, fuel_r, fuel_r, fuel_r]
    settings.source = openmc.IndependentSource(
        space=openmc.stats.Box(bounds[:3], bounds[3:], only_fissionable=True)
    )
    settings.temperature = {"method": "interpolation"}

    # --- Tally: neutron flux in the fuel ---
    tally = openmc.Tally(name="fuel_flux")
    tally.filters = [openmc.CellFilter(fuel_cell)]
    tally.scores = ["flux"]
    tallies = openmc.Tallies([tally])

    model = openmc.Model(
        geometry=geometry, materials=materials,
        settings=settings, tallies=tallies,
    )

    # Run in an isolated directory so parallel/repeated runs don't clobber files
    sp_path = model.run(cwd=workdir, output=False)

    with openmc.StatePoint(sp_path) as sp:
        k = sp.keff
        k_eff = float(k.nominal_value)
        k_std = float(k.std_dev)
        flux_tally = sp.get_tally(name="fuel_flux")
        mean_flux = float(flux_tally.mean.ravel()[0])

    return {"k_eff": k_eff, "k_eff_std": k_std, "mean_flux": mean_flux}


def main():
    ap = argparse.ArgumentParser(description="Generate an OpenMC pin-cell dataset.")
    ap.add_argument("--n", type=int, default=500, help="number of samples to generate")
    ap.add_argument("--particles", type=int, default=2000, help="particles per batch")
    ap.add_argument("--batches", type=int, default=40, help="total batches")
    ap.add_argument("--inactive", type=int, default=10, help="inactive (settling) batches")
    ap.add_argument("--out", type=str, default="openmc_dataset.csv", help="output CSV path")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility")
    args = ap.parse_args()

    if args.inactive >= args.batches:
        sys.exit("ERROR: --inactive must be less than --batches.")

    preflight_checks()

    rng = random.Random(args.seed)
    input_cols = [
        "fuel_radius_cm", "clad_thickness_cm", "pitch_cm",
        "enrichment_wt_pct", "fuel_temp_K", "water_density_gcc",
    ]
    output_cols = ["k_eff", "k_eff_std", "mean_flux"]
    fieldnames = input_cols + output_cols

    out_path = Path(args.out)
    # Append-friendly: write header only if file is new/empty
    write_header = not out_path.exists() or out_path.stat().st_size == 0

    base_tmp = tempfile.mkdtemp(prefix="openmc_runs_")
    print(f"[info] scratch dir: {base_tmp}")
    print(f"[info] generating {args.n} samples -> {out_path}")

    t0 = time.time()
    completed = 0
    failed = 0

    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for i in range(args.n):
            params = sample_inputs(rng)
            run_dir = Path(base_tmp) / f"run_{i:06d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            try:
                outputs = build_and_run(
                    params, args.particles, args.batches, args.inactive, str(run_dir)
                )
                row = {**params, **outputs}
                writer.writerow(row)
                f.flush()  # so a crash mid-run still leaves you the data so far
                completed += 1
            except Exception as e:
                failed += 1
                print(f"[warn] sample {i} failed: {e}", file=sys.stderr)
            finally:
                shutil.rmtree(run_dir, ignore_errors=True)

            if (i + 1) % 10 == 0 or i == args.n - 1:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (args.n - i - 1) / rate if rate > 0 else 0
                print(
                    f"[{i+1}/{args.n}] ok={completed} fail={failed} "
                    f"| {rate:.2f} samples/s | ETA {eta/60:.1f} min"
                )

    shutil.rmtree(base_tmp, ignore_errors=True)
    print(f"\n[done] wrote {completed} rows ({failed} failed) to {out_path}")
    print(f"[done] total time {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
