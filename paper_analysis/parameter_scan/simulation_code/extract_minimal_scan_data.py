"""Reduce the parameter-scan simulations to the rows and columns the analysis reads.

Makes  : one small gzipped csv per simulation, with the same file name (the name identifies the parameter set)
Input  : a folder of df_row_*.csv files written by run_gillespie_<network>.sh, one per parameter set
Output : <output_dir>/df_row_*.csv.gz with time steps 1 and 20 (--timepoints) and the columns
           clone_id, replicate, time_step       which cell, and when it was measured
           gene_1_mRNA, gene_2_mRNA             the z-scores
           gene_1_protein, gene_2_protein       the choice of the two-state pairs (make_two_state_pairs.py)
         Without output_dir: a folder next to this script named after the network in the file names.
Size   : about 23 MB -> 0.23 MB per simulation
Run    : python3 extract_minimal_scan_data.py <input_dir> <output_dir>
         python3 extract_minimal_scan_data.py <input_dir> --check      inspects one file and writes nothing
         Files that are already written are skipped, so a stopped run can be started again.
"""
# %% Imports
import argparse
import glob
import os
import sys

import pandas as pd

# %% Settings
KEEP = ["clone_id", "replicate", "time_step",
        "gene_1_mRNA", "gene_2_mRNA", "gene_1_protein", "gene_2_protein"]


# longest names first, so that the file-name search finds the right network
TOPOLOGIES = ["X_and_Y", "X_rep_Y", "X_to_Y", "X_Y"]


# %% Functions
def topology_from_filenames(files):
    """Read the topology out of the filenames, which embed it as
    df_row_<r1>_<r2>_<stamp>_ncells_<n>_<TYPE>_<id>.csv. Returns None if the files disagree or none matches."""
    seen = set()
    for f in files:
        base = os.path.basename(f)
        for t in TOPOLOGIES:
            if f"_{t}_" in base:
                seen.add(t)
                break
    if len(seen) == 1:
        return seen.pop()
    return None


def find_inputs(input_dir):
    """Twin tables, plain or gzipped (the simulation_before_division_df_* files do not match)."""
    out = []
    for pat in ("df_*.csv", "df_*.csv.gz"):
        out += glob.glob(os.path.join(input_dir, pat))
    return sorted(out)


def describe_dir(input_dir):
    """The first entries of a folder, for the error message when no simulation is found."""
    try:
        entries = sorted(os.listdir(input_dir))
    except OSError as e:
        return f"    cannot list {input_dir}: {e}"
    if not entries:
        return "    the directory is empty"
    shown = "\n".join(f"    {e}" for e in entries[:10])
    more = f"\n    ... and {len(entries) - 10:,} more" if len(entries) > 10 else ""
    return f"    {len(entries):,} entries, first few:\n{shown}{more}"


def check(input_dir, timepoints):
    """Inspect one file and report compatibility. Writes nothing. Returns a shell exit code."""
    print(f"CHECK: {input_dir}")
    files = find_inputs(input_dir)
    if not files:
        print("  NO twin tables matching df_*.csv or df_*.csv.gz")
        print(describe_dir(input_dir))
        print("\n  -> expected the output files of run_gillespie_<network>.sh")
        return 1
    print(f"  found {len(files):,} candidate twin tables")
    f = files[0]
    print(f"  inspecting {os.path.basename(f)}")
    try:
        d = pd.read_csv(f)
    except Exception as e:
        print(f"  UNREADABLE: {e}")
        return 1
    print(f"  shape: {d.shape[0]:,} rows x {d.shape[1]} columns")
    print(f"  columns: {list(d.columns)}")

    missing = [c for c in KEEP if c not in d.columns]
    if missing:
        print(f"  MISSING required columns: {missing}")
        return 1
    print("  all 7 required columns present")

    tps = sorted(d["time_step"].unique())
    print(f"  time_step values: {tps[:8]}{'...' if len(tps) > 8 else ''} ({len(tps)} distinct)")
    bad = False
    for t in timepoints:
        n = int((d["time_step"] == t).sum())
        flag = "   <- EMPTY" if n == 0 else ""
        bad = bad or n == 0
        print(f"    rows at time_step={t}: {n:,}{flag}")
    if bad:
        return 1

    sub = d[d["time_step"].isin(timepoints)]
    print(f"  clones: {sub['clone_id'].nunique():,}   replicates: {sorted(sub['replicate'].unique())}")
    print("\n  COMPATIBLE with the analysis.")
    return 0


def main():
    """Command line: write, for every twin table of ``input_dir``, a small gzipped CSV with only the rows and columns the parameter-scan analysis reads (``--check`` inspects one file and writes nothing)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    ap.add_argument("output_dir", nargs="?", default=None,
                    help="default: a folder named after the input, next to this script")
    ap.add_argument("--timepoints", nargs="+", type=int, default=[1, 20],
                    help="time_step values to keep (default: 1 20, the time points of the analysis)")
    ap.add_argument("--check", action="store_true",
                    help="inspect one file and report compatibility; write nothing")
    a = ap.parse_args()

    if a.check:
        sys.exit(check(a.input_dir, a.timepoints))

    files = find_inputs(a.input_dir)
    if not files:
        print(f"no twin tables matching df_*.csv or df_*.csv.gz in {a.input_dir}")
        print(describe_dir(a.input_dir))
        sys.exit("\nno simulation files found")

    # default output folder: next to this script, named after the network in the file names
    if a.output_dir is None:
        here = os.path.dirname(os.path.abspath(__file__))
        topo = topology_from_filenames(files)
        if topo is None:
            sys.exit(f"could not read a single consistent topology from the filenames.\n"
                     f"  first file: {os.path.basename(files[0])}\n"
                     f"  expected one of {', '.join(TOPOLOGIES)} embedded as _<TYPE>_ in the name\n"
                     f"Give the output folder explicitly:\n"
                     f"    python3 {os.path.basename(__file__)} '{a.input_dir}' '{here}/X_Y'")
        a.output_dir = os.path.join(here, topo)
        print(f"topology '{topo}' read from the filenames -> {a.output_dir}")

    os.makedirs(a.output_dir, exist_ok=True)
    print(f"{len(files):,} twin tables -> {a.output_dir}  (keeping time_step in {a.timepoints})")

    done = skipped = 0
    tot_in = tot_out = 0
    for i, f in enumerate(files, 1):
        base = os.path.basename(f)
        if base.endswith(".gz"):
            base = base[:-3]
        dest = os.path.join(a.output_dir, base + ".gz")
        if os.path.exists(dest):
            skipped += 1
            continue
        try:
            d = pd.read_csv(f)
        except Exception as e:
            print(f"  UNREADABLE {base}: {e}")
            continue

        missing = [c for c in KEEP if c not in d.columns]
        if missing:
            sys.exit(f"\n{base} is missing required columns {missing}\n"
                     f"columns present: {list(d.columns)}\n"
                     "Stopped: no partial files are written.")

        sub = d[d["time_step"].isin(a.timepoints)][KEEP]
        if sub.empty:
            print(f"  WARNING {base}: no rows at time_step {a.timepoints}; "
                  f"present: {sorted(d['time_step'].unique())[:6]}...")
        sub.to_csv(dest, index=False, compression="gzip")

        tot_in += os.path.getsize(f)
        tot_out += os.path.getsize(dest)
        done += 1
        if i % 500 == 0 or i == len(files):
            print(f"  {i:,}/{len(files):,}   written {done:,}   already present {skipped:,}")

    if done:
        print(f"\n{done:,} written, {skipped:,} already present")
        print(f"  {tot_in / 1e9:.2f} GB in -> {tot_out / 1e9:.3f} GB out  "
              f"({tot_in / max(tot_out, 1):.0f}x smaller)")
    else:
        print(f"\nnothing to do: {skipped:,} already present")


# %% Main
if __name__ == "__main__":
    main()
