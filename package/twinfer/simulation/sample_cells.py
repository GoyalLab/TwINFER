"""Choose which cells of a simulation are measured at which of two time points.

The simulator follows both sisters of every clone over time. In an experiment a cell is destroyed when it is measured, so it can only be seen
once. `sample_cells_once` makes the simulation look like the experiment. Use it before `infer_with_twinfer` with two time points.

Example
    from twinfer.simulation.sample_cells import sample_cells_once
    cells = sample_cells_once(table, time_points=[1, 20])
    result = infer_with_twinfer(cells, genes, time_points=[1, 20])
"""
import numpy as np
import pandas as pd

from twinfer.inference.covariance_decomposition_z_scores import _label_sisters


def split_clones(clones, split, rng):
    """Divide the clones at random into three groups: twin pairs at the first time, twin pairs at the second time, and cross-time pairs.

    `split` gives the relative group sizes, e.g. (1, 1, 2). `rng` is a numpy RandomState.
    """
    order = rng.permutation(np.asarray(clones))
    fractions = np.asarray(split, dtype=float) / sum(split)
    n_a, n_b = int(len(order) * fractions[0]), int(len(order) * fractions[1])
    return order[:n_a], order[n_a:n_a + n_b], order[n_a + n_b:]


def sample_cells_once(table, time_points, split=(1, 1, 2), seed=101010):
    """Keep one measurement per cell of a simulation with two time points.

    The clones are divided at random into three groups:
        twin pairs at the first time      both sisters measured at the first time
        twin pairs at the second time     both sisters measured at the second time
        cross-time pairs                  one sister, chosen at random, measured at the first time and the other at the second time

    Parameters
    ----------
    table : pandas.DataFrame
        Simulated twin pairs, one row per cell and time point: clone_id, replicate (which sister), time_step and one column per gene.
    time_points : list
        The two time points, e.g. [1, 20].
    split : tuple
        Relative sizes of the three groups, in the order above.
    seed : int
        Makes the choice repeatable.

    Returns
    -------
    pandas.DataFrame
        The rows of the measured cells, with the columns of `table`. The sisters are labelled 1 and 2 in the replicate column.
    """
    time_points = sorted(time_points)
    if len(time_points) != 2 or time_points[0] == time_points[1]:
        raise ValueError("time_points must be two different time points, e.g. [1, 20]")
    if len(split) != 3 or min(split) < 0 or sum(split) <= 0:
        raise ValueError("split must be three relative group sizes, e.g. (1, 1, 2)")
    absent = [column for column in ("clone_id", "replicate", "time_step") if column not in table.columns]
    if absent:
        raise ValueError("the table has no column " + " and no column ".join(absent))
    rows = _label_sisters(table, time_points)
    rng = np.random.RandomState(seed)
    twins_a, twins_b, cross = split_clones(sorted(rows["clone_id"].unique()), split, rng)
    # Which sister of each cross-time pair is measured first.
    first_sister = rng.randint(1, 3, len(cross))
    measured = []
    for time_step, twins, cross_sister in ((time_points[0], twins_a, first_sister), (time_points[1], twins_b, 3 - first_sister)):
        at_time = rows[rows["time_step"] == time_step]
        position = pd.Series(np.arange(len(at_time)), index=pd.MultiIndex.from_arrays([at_time["clone_id"], at_time["replicate"]]))
        wanted = pd.MultiIndex.from_arrays([np.append(np.repeat(twins, 2), cross), np.append(np.tile([1, 2], len(twins)), cross_sister)])
        measured.append(at_time.iloc[position.reindex(wanted).to_numpy()])
    return pd.concat(measured, ignore_index=True)
