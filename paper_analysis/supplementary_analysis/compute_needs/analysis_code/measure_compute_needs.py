"""Run time and memory of TwINFER and the other methods of the main benchmark, on one CPU core.

Every method gets the same cells (1 h and 20 h) and the parameters of the benchmark. The other methods run through
paper_analysis/benchmarks/beeline/. /usr/bin/time measures the program of each method from start to end: starting it, reading the data,
the fit and writing the result. One task is one method on one data set, replicate and number of cells.

Input
    settings.json and the benchmark inputs named there
Output
    <output>/input_data/<network>_<cells>_cells/<network>/replicate<k>/    the cells of each fit
    <output>/analysis_data/<network>_<cells>_cells/<network>/replicate<k>/<METHOD>/    result, time.txt and node.txt
    <output>/plot_data/compute_needs.csv    one row per fit: wall time, CPU time and peak memory
Example
    source env.sh
    python3 measure_compute_needs.py prepare    write the input data (once)
    python3 measure_compute_needs.py list       show the tasks
    python3 measure_compute_needs.py run 12     run task 12
    python3 measure_compute_needs.py collect    write the table
"""
# %% Imports
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from paper_analysis.benchmarks.analysis_code.read_settings import read_json_settings
from paper_analysis.benchmarks.beeline import run_other_methods
from twinfer.utils.paths import get_data_root

# %% Settings
HERE = Path(__file__).resolve().parent
ROOT = get_data_root().parent
SETTINGS = read_json_settings(HERE / "settings.json")
OUTPUT = ROOT / SETTINGS["output"]
OWN_METHODS = ("TwINFER", "SPEARMAN")                                          # not run through BEELINE


# %% Functions
def tasks():
    """All (method, network, number of cells, replicate), in the order of the task numbers."""
    return [(method, network, cells, replicate) for method in SETTINGS["methods"] for network, d in SETTINGS["data_sets"].items()
            for cells in d["cells"] for replicate in SETTINGS["replicates"]]


def place(kind, network, cells, replicate):
    """Folder of one data set in input_data or analysis_data."""
    return OUTPUT / kind / f"{network}_{cells}_cells" / network / f"replicate{replicate}"


def clone_of(names, sisters):
    """Clone of every cell, from the number in its name (cell<number>_t<time>)."""
    number = names.str.extract(r"^cell(\d+)_t\d+$")[0].astype(int)
    return number // 2 if sisters == "adjacent" else number % (len(names) // 2)


def choose_clones(cells, n):
    """The first clones of the table that together have n cells, with a quarter of the cells in twin pairs at each time and half in clones measured at both times."""
    times = cells.groupby("clone_id", sort=False).time_step.agg(["size", "min", "max"])
    assert (times["size"] == 2).all()
    first, last = cells.time_step.min(), cells.time_step.max()
    groups = [times[(times["min"] == first) & (times["max"] == first)], times[(times["min"] == last) & (times["max"] == last)], times[times["min"] < times["max"]]]
    return [clone for group, share in zip(groups, (8, 8, 4)) for clone in group.index[:n // share]]


def prepare():
    """Write the cells of every data set."""
    for network, d in SETTINGS["data_sets"].items():
        source = ROOT / d["source"]
        for replicate in SETTINGS["replicates"]:
            expression = pd.read_csv(source / f"replicate{replicate}" / "ExpressionData.csv", index_col=0)
            time = pd.read_csv(source / f"replicate{replicate}" / "PseudoTime.csv", index_col=0)
            assert list(time.index) == list(expression.columns)
            cells = pd.DataFrame({"clone_id": clone_of(pd.Series(time.index), d["sisters"]).to_numpy(), "time_step": time.iloc[:, 0].to_numpy()}, index=time.index)
            for n in d["cells"]:
                keep = cells.clone_id.isin(choose_clones(cells, n)).to_numpy()
                assert keep.sum() == n
                out = place("input_data", network, n, replicate)
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy(source / "GroundTruthNetwork.csv", out.parent)
                expression.loc[:, keep].to_csv(out / "ExpressionData.csv")
                time[keep].to_csv(out / "PseudoTime.csv")
                cells[keep].to_csv(out / "cells.csv")
                print(out.relative_to(OUTPUT), f"{len(expression)} genes, {n} cells", flush=True)


def time_file(method, folder):
    """Where /usr/bin/time writes for a method."""
    return folder / method / ("time.txt" if method in OWN_METHODS else "working_dir/time.txt")


def finished(method, folder):
    """True if the method has a result and its time was measured."""
    file = time_file(method, folder)
    return (folder / method / "rankedEdges.csv").exists() and file.exists() and "Exit status: 0" in file.read_text()


def run(task):
    """Run one task. A finished task is skipped."""
    method, network, cells, replicate = tasks()[task]
    source, folder = place("input_data", network, cells, replicate), place("analysis_data", network, cells, replicate)
    print(f"task {task}: {method}, {network}, {cells} cells, replicate{replicate}", flush=True)
    if finished(method, folder):
        print("already finished")
        return
    (folder / method).mkdir(parents=True, exist_ok=True)
    if method in OWN_METHODS:
        subprocess.run(["/usr/bin/time", "-v", "-o", str(time_file(method, folder)), sys.executable, str(HERE / "fit_twinfer_or_coexpression.py"), method,
                        str(source), str(folder / method / "rankedEdges.csv")], check=True)
    else:
        file = ROOT / SETTINGS["beeline"]
        name = f"{network}_{cells}_cells"
        settings = dict(run_other_methods.read_settings(file), groups={method: {"methods": [method], "workers": 1}}, config_dir=str(OUTPUT / "analysis_data" / "configs"),
                        runs={name: {"input_dir": str(source.parents[1]), "output_dir": str(folder.parents[1])}}, only={"runs": [], "networks": [network], "replicates": [replicate]})
        config, = run_other_methods.write_piece_configs(settings, name, method)
        run_other_methods.run_piece(config, settings["environment"]["beeline_python"], dict(os.environ, BEELINE_SETTINGS=str(file)))
    if not finished(method, folder):
        sys.exit("FAILED: no result or no time")
    cpu = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1]
    (folder / method / "node.txt").write_text(f"{platform.node()}\t{cpu}\t{len(os.sched_getaffinity(0))}\n")
    print("ok", flush=True)


def read_time(file):
    """Wall time and CPU time in seconds and peak memory in GB, from the output of /usr/bin/time -v."""
    text = file.read_text()
    value = lambda name: re.search(re.escape(name) + r": (\S+)", text)[1]
    wall = 0.0
    for part in value("Elapsed (wall clock) time (h:mm:ss or m:ss)").split(":"):
        wall = 60 * wall + float(part)
    return dict(wall_seconds=wall, cpu_seconds=float(value("User time (seconds)")) + float(value("System time (seconds)")),
                peak_memory_gb=int(value("Maximum resident set size (kbytes)")) / 1024 ** 2)


def collect():
    """Write one row per finished fit and print the medians over the replicates."""
    rows, missing = [], []
    for task, (method, network, cells, replicate) in enumerate(tasks()):
        folder = place("analysis_data", network, cells, replicate)
        if not finished(method, folder):
            missing.append(task)
            continue
        node, cpu, cores = (folder / method / "node.txt").read_text().strip().split("\t")
        genes = len(pd.read_csv(place("input_data", network, cells, replicate) / "ExpressionData.csv", usecols=[0]))
        rows.append(dict(method=method, network=network, genes=genes, cells=cells, replicate=replicate, **read_time(time_file(method, folder)), node=node, cpu=cpu, cores=int(cores)))
    if not rows:
        sys.exit("no finished task")
    table = pd.DataFrame(rows)
    (OUTPUT / "plot_data").mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT / "plot_data" / "compute_needs.csv", index=False)
    print(table.groupby(["genes", "cells", "method"])[["wall_seconds", "cpu_seconds", "peak_memory_gb"]].median().round(2).to_string())
    print(f"{len(rows)} of {len(tasks())} fits; processors: {', '.join(table.cpu.unique())}")
    if missing:
        print("not finished: --array=" + ",".join(map(str, missing)))


# %% Main
if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "list"
    if command == "list":
        for i, t in enumerate(tasks()):
            print(i, *t, sep="\t")
    elif command == "run":
        run(int(sys.argv[2]))
    else:
        {"prepare": prepare, "collect": collect}[command]()
