"""Ranked lists of gene pairs from a result of infer_with_twinfer.

One list per score, strongest first (by size, the sign is ignored):
    z_rho_s       pairs that share a cell state
    z_rho_Delta   pairs linked by regulation
    z_dag         only with two time points: directed pairs, source to target
By default only pairs with a significant z_rho are listed.

Example
    from twinfer.utils.ranked_edges import ranked_edge_lists
    lists = ranked_edge_lists(result, top=100)
    lists["z_rho_Delta"]
"""
import numpy as np
import pandas as pd


def pair_directions(z_dag_xy, z_dag_yx, delta, p_delta, scenario, direction_alpha=0.05, z_dag_threshold=1.96, two_way_scenarios=(2,)):
    """Decide the direction of one gene pair from its cross-time scores.

    Scenario 2 (regulation): each direction counts on its own when |z_dag| > z_dag_threshold, so both can be found (the genes regulate each
    other). Other scenarios: a shared state correlates both directions, so only their difference counts. The stronger one is taken when
    p_delta < direction_alpha.

    Returns a list of (forward, z_dag, directed). forward is True for gene_x to gene_y. If no direction is found, the list has the stronger one
    with directed=False. Without cross-time scores it is [(True, NaN, False)].
    """
    if pd.isna(z_dag_xy) or pd.isna(z_dag_yx):
        return [(True, np.nan, False)]
    if scenario in two_way_scenarios:
        found = [(forward, z, True) for forward, z in ((True, z_dag_xy), (False, z_dag_yx)) if abs(z) > z_dag_threshold]
    elif p_delta < direction_alpha:
        found = [(True, z_dag_xy, True)] if delta >= 0 else [(False, z_dag_yx, True)]
    else:
        found = []
    if not found:
        forward = abs(z_dag_xy) >= abs(z_dag_yx)
        found = [(forward, z_dag_xy if forward else z_dag_yx, False)]
    return found


def ranked_edge_lists(result, scores=None, time="tb", significant_rho_only=True, fdr=0.05, z_rho_threshold=1.96, top=None,
                      direction_alpha=0.05, z_dag_threshold=1.96, two_way_scenarios=(2,)):
    """Rank the gene pairs by each score.

    Parameters
    ----------
    result : pandas.DataFrame
        Returned by infer_with_twinfer.
    scores : list of str, optional
        Scores to rank by. Default: z_rho_s and z_rho_Delta, plus z_dag with two time points.
    time : {"ta", "tb"}
        Two time points: use the scores of the first (ta) or the second time (tb).
    significant_rho_only, fdr, z_rho_threshold : bool, float, float
        List only co-expressed pairs: q_rho <= fdr if the result has q-values, otherwise |z_rho| > z_rho_threshold.
    top : int, optional
        Keep only the first `top` rows of each list.
    direction_alpha, z_dag_threshold, two_way_scenarios : float, float, tuple of int
        Rules for the direction, see `pair_directions`.

    Returns
    -------
    dict {score: pandas.DataFrame}
        Each table has the columns rank, gene_x, gene_y, the score, z_rho and, where present, the q-values and the inference scenario. The z_dag
        table has source, target and directed instead of gene_x and gene_y, with one row per direction. Pairs without the score are left out.
    """
    has_cross = {"z_dag_xy", "z_dag_yx"} <= set(result.columns)
    if scores is None:
        scores = ("z_rho_s", "z_rho_Delta") + (("z_dag",) if has_cross else ())
    # With two time points, use the columns of the chosen time.
    suffix = "" if "z_rho" in result.columns else f"_{time}"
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
    if "z_dag" in scores:
        if not has_cross:
            raise ValueError("z_dag needs a result with two time points (columns z_dag_xy, z_dag_yx)")
        scenario = table["inference_scenario"] if "inference_scenario" in table.columns else pd.Series(np.nan, index=table.index)
        cross_rows = []
        for (_, row), s in zip(table.iterrows(), scenario):
            for forward, z, directed in pair_directions(row["z_dag_xy"], row["z_dag_yx"], row["delta"], row["p_delta"], s,
                                                        direction_alpha, z_dag_threshold, two_way_scenarios):
                cross_rows.append(row.to_dict() | dict(source=row["gene_x"] if forward else row["gene_y"],
                                                       target=row["gene_y"] if forward else row["gene_x"], z_dag=z, directed=directed))
        cross_table = pd.DataFrame(cross_rows, columns=list(table.columns) + ["source", "target", "z_dag", "directed"])
    for score in scores:
        source_table = cross_table if score == "z_dag" else table
        if score not in source_table.columns:
            raise ValueError(f"result has no column {score}{suffix}")
        ranked = source_table.dropna(subset=[score])
        # Largest size first; equal scores keep their order.
        ranked = ranked.iloc[np.argsort(-np.abs(ranked[score].to_numpy()), kind="stable")]
        if top is not None:
            ranked = ranked.head(top)
        if score == "z_dag":
            columns = ["source", "target", "directed", "z_dag", "z_dag_xy", "z_dag_yx", "delta", "p_delta"] + extra
        else:
            columns = ["gene_x", "gene_y", score] + [c for c in extra if c != score]
        ranked = ranked[columns].reset_index(drop=True)
        ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
        lists[score] = ranked
    return lists
