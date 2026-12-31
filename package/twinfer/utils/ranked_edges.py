"""Ranked lists of gene pairs from a result of infer_with_twinfer.

One list per score, strongest first (by size, the sign is ignored):
    z_rho_s       pairs that share a cell state
    z_rho_Delta   pairs linked by regulation
    z_rho_dag     only with two time points: directed pairs, source to target
By default only pairs with a significant z_rho are listed.

Example
    from twinfer.utils.ranked_edges import ranked_edge_lists
    lists = ranked_edge_lists(result, top=100)
    lists["z_rho_Delta"]
"""
import numpy as np
import pandas as pd


def time_suffix(result, time=None):
    """Ending of the columns that belong to one time point: "" for a result of one time point, otherwise "_t1" or "_t2".

    time: one of the two values given as time_points to infer_with_twinfer, e.g. 20. None: the second one.
    """
    if "z_rho" in result.columns or "inference_scenario" in result.columns:
        return ""
    if time is None:
        return "_t2"
    for name in ("t1", "t2"):
        if (result[name] == time).all():
            return f"_{name}"
    raise ValueError(f"time={time!r} is not a time point of the result; it has {sorted(set(result['t1']) | set(result['t2']))}")


def pair_directions(z_rho_dag_xy, z_rho_dag_yx, z_rho_dag_minus_rho_s_xy, z_rho_dag_minus_rho_s_yx, scenario, z_rho_dag_threshold=1.96,
                    z_rho_dag_minus_rho_s_threshold=1.96):
    """Decide the direction of one gene pair from its twin cross-correlation scores.

    Each direction counts on its own, so both can be found (the genes regulate each other).
    Scenario 2 (regulation): |z_rho_dag| > z_rho_dag_threshold.
    Scenario 4 (heterogeneity): never directed, because no regulation was found.
    Other scenarios: a shared state correlates both directions, so the correlation must be larger than the shared state explains:
    z_rho_dag_minus_rho_s > z_rho_dag_minus_rho_s_threshold.

    Returns a list of (forward, z_rho_dag, directed). forward is True for gene_x to gene_y. If no direction is found, the list has the one with
    the larger |z_rho_dag| and directed=False. Without twin cross-correlation scores it is [(True, NaN, False)].
    """
    if pd.isna(z_rho_dag_xy) or pd.isna(z_rho_dag_yx):
        return [(True, np.nan, False)]
    if scenario == 2:
        significant = (abs(z_rho_dag_xy) > z_rho_dag_threshold, abs(z_rho_dag_yx) > z_rho_dag_threshold)
    elif scenario == 4:
        significant = (False, False)
    else:
        significant = (z_rho_dag_minus_rho_s_xy > z_rho_dag_minus_rho_s_threshold, z_rho_dag_minus_rho_s_yx > z_rho_dag_minus_rho_s_threshold)
    found = [(forward, z, True) for forward, z, passed in zip((True, False), (z_rho_dag_xy, z_rho_dag_yx), significant) if passed]
    if not found:
        forward = abs(z_rho_dag_xy) >= abs(z_rho_dag_yx)
        found = [(forward, z_rho_dag_xy if forward else z_rho_dag_yx, False)]
    return found


def ranked_edge_lists(result, scores=None, time=None, significant_rho_only=True, fdr=0.05, z_rho_threshold=1.96, top=None,
                      z_rho_dag_threshold=1.96, z_rho_dag_minus_rho_s_threshold=1.96):
    """Rank the gene pairs by each score.

    Parameters
    ----------
    result : pandas.DataFrame
        Returned by infer_with_twinfer.
    scores : list of str, optional
        Scores to rank by. Default: z_rho_s and z_rho_Delta, plus z_rho_dag with two time points.
    time : number, optional
        Two time points: the one whose scores are used, as given in time_points of infer_with_twinfer, e.g. 20. Default: the second one.
    significant_rho_only, fdr, z_rho_threshold : bool, float, float
        List only co-expressed pairs: q_rho <= fdr if the result has q-values, otherwise ``|z_rho|`` > z_rho_threshold.
    top : int, optional
        Keep only the first `top` rows of each list.
    z_rho_dag_threshold, z_rho_dag_minus_rho_s_threshold : float
        Thresholds for the direction, see `pair_directions`.

    Returns
    -------
    dict {score: pandas.DataFrame}
        Each table has the columns rank, gene_x, gene_y, the score, z_rho and, where present, the q-values and the inference scenario. The z_rho_dag
        table has source, target and directed instead of gene_x and gene_y, with one row per direction. Pairs without the score are left out.
    """
    has_cross = {"z_rho_dag_xy", "z_rho_dag_yx"} <= set(result.columns)
    if scores is None:
        scores = ("z_rho_s", "z_rho_Delta") + (("z_rho_dag",) if has_cross else ())
    # With two time points, use the columns of the chosen time.
    suffix = time_suffix(result, time)
    if f"z_rho{suffix}" not in result.columns:
        raise ValueError(f"result has no column z_rho{suffix}")
    table = result.rename(columns={c: c[: -len(suffix)] for c in result.columns if suffix and c.endswith(suffix)})
    # Keep the co-expressed pairs.
    if significant_rho_only:
        if "q_rho" in table.columns:
            table = table[table["q_rho"] <= fdr]
        else:
            table = table[np.abs(table["z_rho"]) > z_rho_threshold]
    extra = [c for c in ("z_rho", "q_rho", "q_rho_s", "q_rho_Delta", "inference_scenario") if c in table.columns]
    lists = {}
    # One row per direction found.
    if "z_rho_dag" in scores:
        if not has_cross:
            raise ValueError("z_rho_dag needs a result with two time points (columns z_rho_dag_xy, z_rho_dag_yx)")
        scenario = table["inference_scenario"] if "inference_scenario" in table.columns else pd.Series(np.nan, index=table.index)
        cross_rows = []
        for (_, row), s in zip(table.iterrows(), scenario):
            for forward, z, directed in pair_directions(row["z_rho_dag_xy"], row["z_rho_dag_yx"], row["z_rho_dag_minus_rho_s_xy"],
                                                        row["z_rho_dag_minus_rho_s_yx"], s, z_rho_dag_threshold,
                                                        z_rho_dag_minus_rho_s_threshold):
                cross_rows.append(row.to_dict() | dict(source=row["gene_x"] if forward else row["gene_y"],
                                                       target=row["gene_y"] if forward else row["gene_x"], z_rho_dag=z, directed=directed))
        cross_table = pd.DataFrame(cross_rows, columns=list(table.columns) + ["source", "target", "z_rho_dag", "directed"])
    for score in scores:
        source_table = cross_table if score == "z_rho_dag" else table
        if score not in source_table.columns:
            raise ValueError(f"result has no column {score}{suffix}")
        ranked = source_table.dropna(subset=[score])
        # Largest size first; equal scores keep their order.
        ranked = ranked.iloc[np.argsort(-np.abs(ranked[score].to_numpy()), kind="stable")]
        if top is not None:
            ranked = ranked.head(top)
        if score == "z_rho_dag":
            columns = ["source", "target", "directed", "z_rho_dag", "z_rho_dag_xy", "z_rho_dag_yx", "z_rho_dag_minus_rho_s_xy",
                       "z_rho_dag_minus_rho_s_yx"] + extra
        else:
            columns = ["gene_x", "gene_y", score] + [c for c in extra if c != score]
        ranked = ranked[columns].reset_index(drop=True)
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
        lists[score] = ranked
    return lists
