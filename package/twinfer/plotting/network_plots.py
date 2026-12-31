"""Draw gene regulatory networks.

    plot_grn                  draws a signed, weighted network: arrows for activation, bars for repression, plain lines without direction
    network_from_scenarios    turns a result of `infer_with_twinfer` into the inputs of `plot_grn`
    low_crossing_circle       places the nodes on a circle so that few edges cross

Example
    from twinfer.plotting.network_plots import network_from_scenarios, plot_grn
    plot_kwargs, edges = network_from_scenarios(result)
    fig, ax = plot_grn(**plot_kwargs)
"""
from dataclasses import dataclass
from functools import partial

import numpy as np
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize, ListedColormap
import matplotlib.patheffects as pe
from adjustText import adjust_text

from twinfer.utils.ranked_edges import pair_directions, time_suffix


# ============================================================
# 1. Colormap
# ============================================================


def make_reds_blues_colormap(vmin=-0.05, vmax=0.18):
    """Colour map for signed weights: red below 0, white at 0, blue above 0.

    The side that reaches further from 0 gets the full colour range, the other side only its lighter part, so that weights of the same size
    look equally strong.

    Parameters
    ----------
    vmin, vmax : float
        Limits of the weights that will be coloured. Use the same limits in the colour scale (`matplotlib.colors.Normalize`).

    Returns
    -------
    matplotlib.colors.ListedColormap
    """
    vmin = float(vmin)
    vmax = float(vmax)

    if np.isclose(vmin, vmax):
        if np.isclose(vmin, 0.0):
            vmin = -1.0
            vmax = 1.0
        elif vmin > 0:
            vmin = 0.0
        else:
            vmax = 0.0

    zero_position = np.clip(
        (0.0 - vmin) / (vmax - vmin),
        0.0,
        1.0,
    )

    n_total = 256
    n_reds = int(round(zero_position * n_total))
    n_blues = n_total - n_reds

    denominator = max(
        abs(vmin),
        abs(vmax),
        1e-12,
    )

    red_intensity = abs(vmin) / denominator
    blue_intensity = abs(vmax) / denominator

    low_clip = 0.50
    color_parts = []

    if n_reds > 0:
        reds = plt.cm.Reds(
            np.linspace(
                low_clip
                + (1.0 - low_clip) * red_intensity,
                low_clip,
                n_reds,
            )
        )
        color_parts.append(reds)
    whites = np.ones((1, 4))  # pure white at 0
    color_parts.append(whites)
    if n_blues > 0:
        blues = plt.cm.Blues(
            np.linspace(
                low_clip,
                low_clip
                + (1.0 - low_clip) * blue_intensity,
                n_blues,
            )
        )
        color_parts.append(blues)

    colors = np.vstack(color_parts)

    # ListedColormap uses `colors` directly as the lookup table (no
    # resampling), so the single pure-white row placed at index n_reds
    # stays exactly white. LinearSegmentedColormap.from_list would instead
    # resample this list down to its own N-entry LUT, and since the white
    # row is a single entry out of ~257, it almost always got interpolated
    # away -- 0 rendered as a red/blue blend, never pure white.
    return ListedColormap(colors, name="RedsBlues")


# ============================================================
# 2. Angular helpers
# ============================================================

def _wrap_angle(angle):
    """The same angle (radians) between -pi and pi."""
    return np.arctan2(
        np.sin(angle),
        np.cos(angle),
    )


def _circular_angle_distance(angle_a, angle_b):
    """Smallest angle between two directions, in radians (0 to pi)."""
    return abs(
        _wrap_angle(angle_a - angle_b)
    )


def _circular_mean(angles):
    """Mean direction of several angles (radians). Angles just below pi and just above -pi average to pi, not to 0."""
    angles = np.asarray(
        angles,
        dtype=float,
    )

    return np.arctan2(
        np.mean(np.sin(angles)),
        np.mean(np.cos(angles)),
    )


def _centered_slots(count):
    """Evenly spaced positions around 0, one unit apart: 1 -> [0], 2 -> [-0.5, 0.5], 3 -> [-1, 0, 1]."""
    if count <= 0:
        return np.empty(
            0,
            dtype=float,
        )

    return (
        np.arange(count, dtype=float)
        - (count - 1) / 2.0
    )


# ============================================================
# 3. Group crowded terminals
# ============================================================

def _group_terminals(
    terminals,
    angle_tolerance,
):
    """Group the edge ends that arrive at a node from similar directions.

    Two ends closer than ``angle_tolerance`` are in one group, and so are ends connected through others.

    Parameters
    ----------
    terminals : list of ((source, target), angle)
        The edge ends at one node and the direction (radians) in which each edge leaves it.
    angle_tolerance : float
        Largest angle between neighbours, in radians.

    Returns
    -------
    list of groups, each a list of entries of ``terminals``
    """
    if not terminals:
        return []

    proximity_graph = nx.Graph()
    proximity_graph.add_nodes_from(
        range(len(terminals))
    )

    for first in range(len(terminals)):
        for second in range(
            first + 1,
            len(terminals),
        ):
            angle_difference = (
                _circular_angle_distance(
                    terminals[first][1],
                    terminals[second][1],
                )
            )

            if (
                angle_difference
                <= float(angle_tolerance)
            ):
                proximity_graph.add_edge(
                    first,
                    second,
                )

    groups = []

    for component in nx.connected_components(
        proximity_graph
    ):
        groups.append(
            [
                terminals[index]
                for index in component
            ]
        )

    return groups


def _assign_desired_contact_angles(
    terminals,
    angle_tolerance,
    terminal_spread,
):
    """Choose where the edge ends at one node should touch its circle.

    An end on its own keeps its natural direction. Ends in a crowded group are spread evenly around the mean direction of the group, in the
    same order.

    Parameters
    ----------
    terminals, angle_tolerance
        See `_group_terminals`.
    terminal_spread : float
        Angle between neighbours after spreading, in radians.

    Returns
    -------
    desired_angles : dict {(source, target): angle}
    crowded_edges : set of (source, target)
        The edges whose end was moved.
    """
    desired_angles = {}
    crowded_edges = set()

    groups = _group_terminals(
        terminals,
        angle_tolerance=angle_tolerance,
    )

    for group in groups:
        if len(group) == 1:
            edge, natural_angle = group[0]

            desired_angles[edge] = float(
                natural_angle
            )
            continue

        natural_angles = np.array(
            [
                natural_angle
                for _, natural_angle in group
            ],
            dtype=float,
        )

        mean_angle = _circular_mean(
            natural_angles
        )

        ordered_group = sorted(
            group,
            key=lambda item: _wrap_angle(
                item[1] - mean_angle
            ),
        )

        slots = _centered_slots(
            len(ordered_group)
        )

        for (
            edge,
            natural_angle,
        ), slot in zip(
            ordered_group,
            slots,
        ):
            desired_angle = (
                mean_angle
                + slot * float(terminal_spread)
            )

            desired_angles[edge] = float(
                _wrap_angle(desired_angle)
            )

            crowded_edges.add(edge)

    return desired_angles, crowded_edges


# ============================================================
# 4. Straight-line terminal shifts
# ============================================================

def _angle_towards(positions, node, other):
    """Direction from the centre of ``node`` to the centre of ``other``, in radians."""
    x, y = np.asarray(positions[other], dtype=float) - np.asarray(positions[node], dtype=float)
    return np.arctan2(y, x)


def _spread_contact_angles(graph, positions, terminal_angle_tolerance, terminal_spread):
    """Choose the contact angles of all edge ends that crowd on one side of a node.

    Returns
    -------
    at_source, at_target : dict {(source, target): angle}
        Wanted contact angle (radians) at the source and at the target. Only crowded ends are listed.
    """
    at_source, at_target = {}, {}
    for node in graph.nodes():
        outgoing = [((node, target), _angle_towards(positions, node, target)) for _, target in graph.out_edges(node)]
        incoming = [((source, node), _angle_towards(positions, node, source)) for source, _ in graph.in_edges(node)]
        for terminals, wanted in ((outgoing, at_source), (incoming, at_target)):
            angles, crowded = _assign_desired_contact_angles(terminals, angle_tolerance=terminal_angle_tolerance, terminal_spread=terminal_spread)
            wanted.update({edge: angles[edge] for edge in crowded})
    return at_source, at_target


def _shift_of_edge(edge, positions, at_source, at_target):
    """Sideways shift that brings the crowded ends of one edge to their wanted contact angles.

    An edge is shifted as a whole and stays parallel to the line between the two nodes, so one shift has to serve both ends. The target end
    decides, because the arrowhead or bar is drawn there.

    Returns
    -------
    float
        Shift as a fraction of the node radius, positive to the left of the edge direction. 0 if no end is crowded.
    """
    natural_source_angle = _angle_towards(positions, *edge)
    natural_target_angle = _wrap_angle(natural_source_angle + np.pi)
    source_shift = np.sin(_wrap_angle(at_source[edge] - natural_source_angle)) if edge in at_source else 0.0
    if edge not in at_target:
        return float(source_shift)
    # The target end has priority, because arrowheads and bars are drawn there. Its orientation is reversed relative to the source.
    shift = -np.sin(_wrap_angle(at_target[edge] - natural_target_angle))
    both_shifted = not np.isclose(source_shift, 0.0) and not np.isclose(shift, 0.0)
    if both_shifted and np.sign(source_shift) == np.sign(shift):
        shift += 0.15 * source_shift
    return float(shift)


def _separate_reciprocal_edges(graph, shifts, separation):
    """Move the edges u -> v and v -> u apart if they are closer than ``separation``.

    Curving one of the two only separates them in the middle; their arrowheads or bars could still lie on the same point.

    Parameters
    ----------
    shifts : dict {(source, target): shift}
        Sideways shift of every edge, as a fraction of the node radius. Changed in place.
    separation : float
        Smallest distance between the two edges, in the same unit.
    """
    for source, target in graph.edges():
        # Every pair once.
        if source > target or not graph.has_edge(target, source):
            continue
        # The two edges have opposite perpendicular directions, so their distance is the sum of the shifts.
        total = shifts[source, target] + shifts[target, source]
        if abs(total) < separation:
            extra = (1.0 if total >= 0.0 else -1.0) * ((separation - abs(total)) / 2.0)
            shifts[source, target] += extra
            shifts[target, source] += extra


def _build_edge_shift_fractions(graph, positions, terminal_angle_tolerance, terminal_spread, reciprocal_separation, max_shift_fraction):
    """Sideways shift of every edge, so that edge ends do not lie on top of each other.

    The parameters are those of `plot_grn`.

    Returns
    -------
    dict {(source, target): shift}
        Shift as a fraction of the node radius, between -max_shift_fraction and max_shift_fraction.
    """
    at_source, at_target = _spread_contact_angles(graph, positions, terminal_angle_tolerance, terminal_spread)
    shifts = {edge: _shift_of_edge(edge, positions, at_source, at_target) for edge in graph.edges()}
    _separate_reciprocal_edges(graph, shifts, float(reciprocal_separation))
    return {edge: float(np.clip(shift, -max_shift_fraction, max_shift_fraction)) for edge, shift in shifts.items()}


# ============================================================
# 5. Radial staggering of crowded target symbols
# ============================================================

def _build_terminal_depth_slots(
    graph,
    positions,
    terminal_angle_tolerance,
):
    """Let crowded arrowheads and bars stop at different distances from their target.

    In every group of crowded ends, the one closest to the middle of the group stays at the node (level 0); the others move back, one level
    each.

    Returns
    -------
    dict {(source, target): level}
        `plot_grn` multiplies the level by ``terminal_depth_step`` node radii.
    """
    depth_slots = {}

    for target in graph.nodes():
        target_position = np.asarray(
            positions[target],
            dtype=float,
        )

        incoming_terminals = []

        for source, _ in graph.in_edges(target):
            source_position = np.asarray(
                positions[source],
                dtype=float,
            )

            vector = (
                source_position
                - target_position
            )

            angle = np.arctan2(
                vector[1],
                vector[0],
            )

            incoming_terminals.append(
                (
                    (source, target),
                    angle,
                )
            )

        groups = _group_terminals(
            incoming_terminals,
            angle_tolerance=(
                terminal_angle_tolerance
            ),
        )

        for group in groups:
            if len(group) == 1:
                edge, angle = group[0]
                depth_slots[edge] = 0.0
                continue

            group_angles = np.array(
                [
                    angle
                    for _, angle in group
                ],
                dtype=float,
            )

            mean_angle = _circular_mean(
                group_angles
            )

            # The terminal nearest the center of the sector stays
            # closest to the node. Others move progressively back.
            ordered_group = sorted(
                group,
                key=lambda item: abs(
                    _wrap_angle(
                        item[1] - mean_angle
                    )
                ),
            )

            for depth_level, (
                edge,
                angle,
            ) in enumerate(ordered_group):
                depth_slots[edge] = float(
                    depth_level
                )

    return depth_slots


# ============================================================
# 6. Shifted straight-line geometry
# ============================================================

def _shifted_circle_contacts(
    source_center,
    target_center,
    node_radius,
    shift_fraction,
):
    """Points where an edge leaves its source and reaches its target.

    The line between the two centres is shifted sideways; the points are where it crosses the circles of the nodes.

    Parameters
    ----------
    source_center, target_center : array (x, y)
    node_radius : float
    shift_fraction : float
        Sideways shift as a fraction of the node radius, positive to the left of the edge direction.

    Returns
    -------
    start, end : array (x, y)
    unit : array
        Direction from source to target, length 1.
    perpendicular : array
        ``unit`` turned 90 degrees to the left.
    """
    source_center = np.asarray(
        source_center,
        dtype=float,
    )

    target_center = np.asarray(
        target_center,
        dtype=float,
    )

    center_difference = (
        target_center
        - source_center
    )

    center_distance = float(
        np.linalg.norm(
            center_difference
        )
    )

    if center_distance <= 1e-12:
        raise ValueError(
            "Source and target positions must differ."
        )

    unit = (
        center_difference
        / center_distance
    )

    perpendicular = np.array(
        [
            -unit[1],
            unit[0],
        ]
    )

    shift_fraction = float(
        np.clip(
            shift_fraction,
            -0.999,
            0.999,
        )
    )

    shift_distance = (
        shift_fraction
        * float(node_radius)
    )

    radial_fraction = np.sqrt(
        max(
            1.0
            - shift_fraction ** 2,
            0.0,
        )
    )

    radial_distance = (
        radial_fraction
        * float(node_radius)
    )

    start = (
        source_center
        + perpendicular * shift_distance
        + unit * radial_distance
    )

    end = (
        target_center
        + perpendicular * shift_distance
        - unit * radial_distance
    )

    return (
        start,
        end,
        unit,
        perpendicular,
    )


# ============================================================
# 7. Curve tangent
# ============================================================

def _arc3_end_tangent(
    start,
    end,
    radius,
):
    """Direction in which a curved edge arrives at its end, as a vector of length 1.

    Used to draw the repression bar at a right angle to the curve.

    Parameters
    ----------
    start, end : array (x, y)
    radius : float
        Curvature of the edge (``rad`` of Matplotlib's connection style "arc3").
    """
    start = np.asarray(
        start,
        dtype=float,
    )

    end = np.asarray(
        end,
        dtype=float,
    )

    difference = (
        end - start
    )

    control_point = (
        0.5 * (start + end)
        + float(radius)
        * np.array(
            [
                difference[1],
                -difference[0],
            ]
        )
    )

    tangent = (
        end - control_point
    )

    tangent_norm = float(
        np.linalg.norm(tangent)
    )

    if tangent_norm <= 1e-12:
        tangent = difference

        tangent_norm = float(
            np.linalg.norm(tangent)
        )

    if tangent_norm <= 1e-12:
        return np.array(
            [1.0, 0.0]
        )

    return (
        tangent / tangent_norm
    )


# ============================================================
# 8. Parts of plot_grn
# ============================================================

@dataclass
class _EdgeStyle:
    """Everything that decides how the edges of one network look.

    The dicts and the set use (source, target) for an edge and (node, node) for a self-loop.

    Attributes
    ----------
    node_radius : float
    head_scale : float
        Size of arrowheads and bars; 1 for a figure of 8 inches.
    line_width : float
        In points.
    halo : bool
        Draw a white outline under the edges.
    line_styles, colors, signs : dict
        Settings of single edges, from ``edge_styles``, ``edge_colors`` and ``edge_signs`` of `plot_grn`.
    undirected : set
        Edges without an arrowhead or bar.
    colormap, color_norm
        Colour scale of the weights.
    """
    node_radius: float
    head_scale: float
    line_width: float
    halo: bool
    line_styles: dict
    colors: dict
    signs: dict
    undirected: set
    colormap: ListedColormap
    color_norm: Normalize

    def color(self, edge, weight):
        """The colour given for this edge, otherwise the colour of its weight."""
        return self.colors.get(edge, self.colormap(self.color_norm(weight)))

    def line_style(self, edge):
        """Matplotlib line style of the edge."""
        return self.line_styles.get(edge, "solid")

    def is_repression(self, edge, weight):
        """True if the sign given for this edge, otherwise the sign of its weight, is negative."""
        return self.signs.get(edge, weight) < 0


def _check_matrix(matrix):
    """Return the matrix as an array of floats. Raises ValueError if it is empty, not square, or has missing or infinite values."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"Matrix is not 2D: shape={matrix.shape}")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Matrix is not square: shape={matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Matrix contains NaN or infinite values.")
    if len(matrix) == 0:
        raise ValueError("Matrix must contain at least one node.")
    return matrix


def _sizes(n_nodes, figsize, node_radius, font_size, label_font_size):
    """Fill in the sizes that were not given. The defaults depend on the number of nodes: more nodes, larger figure, smaller nodes and text.

    Returns
    -------
    figsize, node_radius, font_size, label_font_size
    """
    if figsize is None:
        side = max(6.0, min(20.0, np.sqrt(n_nodes) * 2.5))
        figsize = (side, side)
    node_radius = max(0.012, min(0.05, 0.15 / np.sqrt(n_nodes))) if node_radius is None else float(node_radius)
    if font_size is None:
        font_size = max(6, min(12, int(35 / np.log1p(n_nodes))))
    if label_font_size is None:
        label_font_size = max(font_size + 2, int(round(font_size * 1.30)))
    return figsize, node_radius, font_size, label_font_size


def _build_graph(matrix):
    """Directed graph with one edge per non-zero entry of the matrix and its value as ``weight``. Self-loops are drawn separately and left out."""
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(matrix)))
    for source, target in zip(*np.nonzero(matrix)):
        if source != target:
            graph.add_edge(int(source), int(target), weight=float(matrix[source, target]))
    return graph


def _node_positions(n_nodes, fixed_pos):
    """Centre of every node: {node: array (x, y)}.

    ``fixed_pos`` if given, otherwise evenly spaced on a circle, clockwise from the upper left.
    """
    if fixed_pos is not None:
        missing_nodes = [node for node in range(n_nodes) if node not in fixed_pos]
        if missing_nodes:
            raise ValueError(f"fixed_pos is missing nodes: {missing_nodes}")
        return {node: np.asarray(fixed_pos[node], dtype=float) for node in range(n_nodes)}
    angles = np.linspace(3.0 * np.pi / 4.0, 3.0 * np.pi / 4.0 - 2.0 * np.pi, n_nodes, endpoint=False)
    return {node: np.array([0.5 + 0.36 * np.cos(angle), 0.5 + 0.36 * np.sin(angle)]) for node, angle in enumerate(angles)}


def _weight_limits(graph, vmin, vmax):
    """Lowest and highest weight of the colour scale.

    ``vmin`` and ``vmax`` if given, otherwise the range of the weights, extended to include 0. The two are never equal.
    """
    weights = [weight for _, _, weight in graph.edges(data="weight")]
    low = float(vmin) if vmin is not None else min(0.0, *weights) if weights else -1.0
    high = float(vmax) if vmax is not None else max(0.0, *weights) if weights else 1.0
    if np.isclose(low, high):
        if np.isclose(low, 0.0):
            return -1.0, 1.0
        return (0.0, high) if low > 0 else (low, 0.0)
    return low, high


def _curve_of_edge(graph, edge, shifts, reciprocal_curve):
    """Curvature of one edge (``rad`` of Matplotlib's connection style "arc3"); 0 means straight.

    Only one edge of a reciprocal pair is curved: the one from the higher to the lower node number. It bends away from its partner.
    """
    source, target = edge
    if source < target or not graph.has_edge(target, source):
        return 0.0
    # Bow away from the partner. Its perpendicular is the opposite one, so the offset between the two edges is the sum of the shifts.
    # A positive rad bows towards -perpendicular, hence the minus sign.
    offset = shifts[edge] + shifts[target, source]
    sign = 1.0 if np.isclose(offset, 0.0) else -np.sign(offset)
    return sign * abs(float(reciprocal_curve))


def _draw_arc(ax, start, end, curve, color, line_width, zorder, line_style="solid"):
    """Draw a line without a head from ``start`` to ``end``. ``curve`` is its curvature, 0 = straight."""
    ax.annotate("", xy=end, xytext=start, zorder=zorder,
                arrowprops=dict(arrowstyle="-", color=color, lw=line_width, linestyle=line_style, connectionstyle=f"arc3,rad={curve}", shrinkA=0, shrinkB=0))


def _draw_segment(ax, start, end, color, line_width, zorder, line_style="solid", capstyle="round"):
    """Draw a straight line from ``start`` to ``end``."""
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color, lw=line_width, linestyle=line_style, solid_capstyle=capstyle, zorder=zorder)


def _draw_repression(ax, start, end, perpendicular, curve, color, line_style, style):
    """Draw an edge that ends in a bar.

    Parameters
    ----------
    start, end : array (x, y)
        Ends of the line; the bar is centred on ``end``.
    perpendicular : array
        Direction of the bar of a straight edge. The bar of a curved edge is at a right angle to the curve.
    curve : float
        Curvature, 0 = straight.
    style : _EdgeStyle
    """
    draw_line = partial(_draw_arc, ax, start, end, curve) if curve else partial(_draw_segment, ax, start, end)
    if style.halo:
        draw_line("white", style.line_width + 2.4, 1.3)
    draw_line(color, style.line_width, 2.0, line_style)
    if curve:
        tangent = _arc3_end_tangent(start, end, curve)
        perpendicular = np.array([-tangent[1], tangent[0]])
    half_length = style.node_radius * 0.50 * style.head_scale
    bar = end - perpendicular * half_length, end + perpendicular * half_length
    if style.halo:
        _draw_segment(ax, *bar, "white", style.line_width * 1.50 + 2.4, 2.2, capstyle="butt")
    _draw_segment(ax, *bar, color, style.line_width * 1.50, 2.6, capstyle="butt")


def _draw_activation(ax, start, end, curve, color, line_style, style):
    """Draw an edge that ends in a filled arrowhead.

    The line stops inside the head, and the head follows the last stretch of the curve, so that the two join without a kink.

    Parameters
    ----------
    start, end : array (x, y)
        Start of the line and tip of the arrowhead.
    curve : float
        Curvature, 0 = straight.
    style : _EdgeStyle
    """
    if style.halo:
        _draw_arc(ax, start, end, curve, "white", style.line_width + 2.4, 1.3)
    head_length = style.node_radius * 0.60 * style.head_scale
    control = (start + end) / 2 + curve * np.array([end[1] - start[1], -(end[0] - start[0])])

    def curve_points(first):
        """400 points of the quadratic curve that arc3 draws, from the fraction ``first`` of its length parameter to the end."""
        t = np.linspace(first, 1.0, 400)[:, None]
        return (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t ** 2 * end

    # The line stops just inside the base of the head.
    line = curve_points(0.0)
    line = line[np.linalg.norm(line - end, axis=1) > 0.9 * head_length]
    ax.plot(line[:, 0], line[:, 1], color=color, lw=style.line_width, linestyle=line_style, solid_capstyle="butt", dash_capstyle="butt", zorder=2.0)
    # The head points along the last stretch of the curve that is as long as the head.
    last_half = curve_points(0.5)
    base = last_half[np.argmin(np.abs(np.linalg.norm(last_half - end, axis=1) - head_length))]
    direction = (end - base) / np.linalg.norm(end - base)
    ax.add_patch(_filled_head(end, direction, head_length, style.node_radius * 0.26 * style.head_scale, color))


def _draw_edges(ax, graph, positions, style, shifts, depth_slots, terminal_depth_step, reciprocal_curve):
    """Draw all edges: arrowhead for activation, bar for repression, plain line without direction. Self-loops are drawn by `_draw_self_loops`.

    Parameters
    ----------
    style : _EdgeStyle
    shifts : dict
        Sideways shift of every edge (`_build_edge_shift_fractions`).
    depth_slots : dict
        Distance level of every arrowhead or bar (`_build_terminal_depth_slots`).
    terminal_depth_step, reciprocal_curve : float
        See `plot_grn`.
    """
    gap = style.node_radius * 0.40
    for source, target, weight in graph.edges(data="weight"):
        edge = (source, target)
        color, line_style = style.color(edge, weight), style.line_style(edge)
        curve = _curve_of_edge(graph, edge, shifts, reciprocal_curve)
        start, end, unit, perpendicular = _shifted_circle_contacts(
            source_center=positions[source], target_center=positions[target], node_radius=style.node_radius, shift_fraction=shifts[edge])
        # Crowded heads and bars stop at different distances from the node.
        depth = depth_slots.get(edge, 0.0) * float(terminal_depth_step) * style.node_radius
        tail = start + unit * 1.50 * gap
        if edge in style.undirected:
            end = end - unit * 1.50 * gap
            if style.halo:
                _draw_arc(ax, tail, end, curve, "white", style.line_width + 2.4, 1.3)
            _draw_arc(ax, tail, end, curve, color, style.line_width, 2.0, line_style)
        elif style.is_repression(edge, weight):
            _draw_repression(ax, start, end - unit * (gap + depth), perpendicular, curve, color, line_style, style)
        else:
            _draw_activation(ax, tail, end - unit * depth, curve, color, line_style, style)


def _outward_direction(position, centroid):
    """Direction from the centre of the network to a node, as a vector of length 1. Straight up if the node is at the centre."""
    outward = position - centroid
    length = np.linalg.norm(outward)
    return outward / length if length > 1e-6 else np.array([0.0, 1.0])


def _loop_and_label_angle(graph, positions, node, outward, loop_outward):
    """Choose on which side of a node its self-loop is drawn.

    By default the loop goes where it is farthest from the other edges and from the label; if several places are equally free, the most outward
    one. With ``loop_outward`` it points outward and the label moves to the freer side of the loop.

    Returns
    -------
    loop_angle : float
        In radians.
    label_angle : float or None
        In radians. None if the label stays at its usual place.
    """
    outward_angle = np.arctan2(outward[1], outward[0])
    incident = [_angle_towards(positions, node, other) for other in set(graph.successors(node)) | set(graph.predecessors(node))]
    distance = lambda a, b: np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    clearance = lambda angle, others: min([distance(angle, other) for other in others] + [np.pi])
    if loop_outward:
        side = max([1.0, -1.0], key=lambda sign: clearance(outward_angle + sign * np.deg2rad(55.0), incident))
        return outward_angle, outward_angle + side * np.deg2rad(55.0)
    candidates = outward_angle + np.deg2rad(np.arange(-180, 180, 10.0))
    score = lambda angle: min(clearance(angle, incident + [outward_angle]), np.deg2rad(70.0)) - 0.05 * distance(angle, outward_angle)
    return max(candidates, key=score), None


def _draw_self_loop(ax, centre, angle, edge, weight, style):
    """Draw one self-loop: a teardrop beside the node that ends in an arrowhead, a bar or, for an edge without direction, in nothing.

    Parameters
    ----------
    centre : array (x, y)
        Centre of the node.
    angle : float
        Side of the node on which the loop is drawn, in radians.
    edge : tuple (node, node)
    weight : float
    style : _EdgeStyle
    """
    color, radius = style.color(edge, weight), style.node_radius
    plain, repression = edge in style.undirected, style.is_repression(edge, weight)
    # A cubic Bezier curve that leaves the node and returns to it radially, 32 degrees to either side of the loop direction.
    beta = np.deg2rad(32.0)
    u_start = np.array([np.cos(angle + beta), np.sin(angle + beta)])
    u_end = np.array([np.cos(angle - beta), np.sin(angle - beta)])
    p0 = centre + radius * u_start
    p3 = centre + (radius + radius * 0.12) * u_end                        # the end stops short of the node, like the other edges
    p1, p2 = p0 + u_start * (radius * 2.6), p3 + u_end * (radius * 2.6)
    t = np.linspace(0.0, 1.0, 160)[:, None]
    curve = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
    head_length = radius * 0.60 * style.head_scale
    if not repression and not plain:                                      # the curve stops at the base of the arrowhead
        curve = curve[np.linalg.norm(curve - p3, axis=1) > head_length * 0.9]
    ax.plot(curve[:, 0], curve[:, 1], color=color, lw=style.line_width, linestyle=style.line_style(edge), solid_capstyle="round", zorder=4.2)
    if plain:
        return
    if repression:
        half_bar = np.array([u_end[1], -u_end[0]]) * (radius * 0.55)
        _draw_segment(ax, p3 - half_bar, p3 + half_bar, color, style.line_width * 1.8, 4.3, capstyle="butt")
    else:
        direction = (p3 - curve[-1]) / np.linalg.norm(p3 - curve[-1])
        ax.add_patch(_filled_head(p3, direction, head_length, radius * 0.26 * style.head_scale, color))


def _draw_self_loops(ax, matrix, graph, positions, centroid, style, loop_outward):
    """Draw a self-loop for every non-zero diagonal entry of the matrix.

    Returns
    -------
    dict {node: angle}
        Direction of the labels that have to make room for a loop, in radians.
    """
    label_angles = {}
    for node in np.flatnonzero(np.diag(matrix)).tolist():
        outward = _outward_direction(positions[node], centroid)
        loop_angle, label_angle = _loop_and_label_angle(graph, positions, node, outward, loop_outward)
        if label_angle is not None:
            label_angles[node] = label_angle
        _draw_self_loop(ax, positions[node], loop_angle, (node, node), float(matrix[node, node]), style)
    return label_angles


def _draw_nodes(ax, positions, node_radius, node_color, node_edge_width, node_styles):
    """Draw the nodes as filled circles, above the edges. ``node_styles`` changes the look of single nodes, see `plot_grn`."""
    for node, position in positions.items():
        look = dict(facecolor=node_color, edgecolor="white", linewidth=node_edge_width) | (node_styles or {}).get(node, {})
        ax.add_patch(plt.Circle(position, node_radius, zorder=4.0, **{key: look[key] for key in ("facecolor", "edgecolor", "linewidth")}))


def _draw_labels(ax, node_labels, positions, centroid, loop_label_angles, distance, anchored, halo, **text_style):
    """Write the node labels, each on the side of its node that faces away from the centre of the network.

    Parameters
    ----------
    loop_label_angles : dict {node: angle}
        Labels that make room for a self-loop: placed in this direction, twice as far away.
    distance : float
        Distance from the node centre, in axis units.
    anchored, halo : bool
        ``label_anchored`` and ``label_halo`` of `plot_grn`.
    **text_style
        Passed to ``ax.text``.

    Returns
    -------
    list of matplotlib.text.Text
    """
    texts = []
    for node, position in positions.items():
        direction, label_distance = _outward_direction(position, centroid), distance
        if node in loop_label_angles:                                     # make room for the self-loop
            direction = np.array([np.cos(loop_label_angles[node]), np.sin(loop_label_angles[node])])
            label_distance = distance * 2.0
        ha = va = "center"
        if anchored:                                                      # the edge of the text faces the node
            ha = "left" if direction[0] > 0.35 else "right" if direction[0] < -0.35 else "center"
            va = "bottom" if direction[1] > 0.35 else "top" if direction[1] < -0.35 else "center"
        text = ax.text(*(position + direction * label_distance), node_labels[node], ha=ha, va=va, zorder=6, **text_style)
        if halo:
            text.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white")])
        texts.append(text)
    return texts


def _move_labels_apart(ax, texts, positions):
    """Move overlapping labels apart with adjustText. A thin grey line connects a moved label to its node."""
    x, y = zip(*positions.values())
    adjust_text(texts, x=list(x), y=list(y), ax=ax, force_points=(0.8, 0.8), force_text=(0.2, 0.2), ensure_inside_axes=True,
                arrowprops=dict(arrowstyle="-", color="#bdbdc4", lw=0.4, alpha=0.4))


def _draw_colorbar(ax, colormap, color_norm, label):
    """Add a vertical colour bar of the edge weights to the right of the network."""
    mappable = plt.cm.ScalarMappable(cmap=colormap, norm=color_norm)
    mappable.set_array([])
    ax.get_figure().colorbar(mappable, ax=ax, orientation="vertical", fraction=0.03, pad=0.02, label=label)


# ============================================================
# 9. Main plotting function
# ============================================================

def plot_grn(
    matrix,
    node_labels=None,
    figsize=None,
    node_color="#1a1a1a",
    font_size=None,
    label_font_size=None,
    font_color="black",
    title=None,
    ax=None,
    fixed_pos=None,
    show_colorbar=True,
    vmin=None,
    vmax=None,
    *,
    terminal_spread=0.38,
    terminal_angle_tolerance=1.10,
    reciprocal_separation=0.30,
    reciprocal_curve=0.18,
    terminal_depth_step=0.35,
    max_shift_fraction=0.92,
    edge_halo=True,
    edge_styles=None,
    undirected_edges=None,
    colorbar_label="Edge Weight",
    edge_colors=None,
    edge_signs=None,
    show_self_loops=True,
    label_distance=2.0,
    label_fontweight="bold",
    label_halo=False,
    label_anchored=False,
    node_radius=None,
    loop_outward=False,
    node_styles=None,
    edge_linewidth=None,
    node_edge_width=2.0,
):
    """Draw a signed, weighted gene regulatory network.

    An entry ``matrix[i, j]`` is the effect of node i on node j. Positive values are drawn as arrows (activation), negative values as bars
    (repression), 0 means no edge. The colour shows the weight: blue above 0, red below 0, darker = larger.

    If two nodes regulate each other, the edge from the lower to the higher node number is straight and the other one is curved.

    Edges are named (source, target) in the options below, with node numbers from 0; a self-loop is (node, node).

    Parameters
    ----------
    matrix : array, nodes x nodes
        The weights. Missing or infinite values are not allowed.
    node_labels : list of str, optional
        One label per node. Default: g_1, g_2, ...
    figsize : (float, float), optional
        Width and height in inches. Default: 6 to 20 inches, growing with the number of nodes. The smaller side also sets the size of the
        arrowheads and bars and the default line width, also when ``ax`` is given.
    node_color : colour
        Fill colour of the nodes.
    font_size : float, optional
        Base text size in points: the title is 2 points larger, and labels are 1.3 times as large unless ``label_font_size`` is given.
        Default: 6 to 12, smaller for more nodes.
    label_font_size : float, optional
        Size of the node labels in points.
    font_color : colour
        Colour of the node labels.
    title : str, optional
        Title above the network.
    ax : matplotlib.axes.Axes, optional
        Draw into these axes. Default: a new figure. The limits of the axes are set to 0-1.
    fixed_pos : dict {node: (x, y)}, optional
        Centre of every node, with x and y between 0 and 1, for example from `low_crossing_circle`. Labels then stay exactly where they are
        placed. Default: a circle, clockwise from the upper left, and overlapping labels are moved apart.
    show_colorbar : bool
        Add a colour bar of the weights.
    vmin, vmax : float, optional
        Limits of the colour scale. Default: the range of the weights, extended to include 0. Set both to compare several networks.

    terminal_spread : float
        Angle in radians between neighbouring edge ends after crowded ends are spread around a node.
    terminal_angle_tolerance : float
        Edge ends closer than this angle (radians) count as crowded.
    reciprocal_separation : float
        Smallest distance between the two edges of a reciprocal pair, in node radii.
    reciprocal_curve : float
        How strongly one edge of a reciprocal pair is curved. 0 = straight.
    terminal_depth_step : float
        Crowded arrowheads and bars stop at different distances from the node; this is the step between them, in node radii. 0 = all at the
        same distance.
    max_shift_fraction : float
        Largest sideways shift of an edge from the line between the node centres, in node radii. Below 1.
    edge_halo : bool
        Draw a white outline under every edge, which makes crossings easier to read.
    edge_styles : dict {(source, target): line style}, optional
        For example ``{(0, 1): "--"}`` for a dashed edge. The other edges are solid. Arrowheads and bars are always solid.
    undirected_edges : collection of (source, target), optional
        Edges drawn as a plain line, without arrowhead or bar: an association without direction. Give each pair once, and keep the opposite
        entry of the matrix 0.
    colorbar_label : str
        Label of the colour bar.
    edge_colors : dict {(source, target): colour}, optional
        Edges drawn in this colour instead of the colour of their weight.
    edge_signs : dict {(source, target): +1 or -1}, optional
        Edges drawn with an arrowhead (+1) or a bar (-1) whatever the sign of their weight. The colour still follows the weight.
    show_self_loops : bool
        Draw the diagonal entries ``matrix[i, i]`` (autoregulation) as a small loop beside the node.
    label_distance : float
        Distance from the node centre to its label, in node radii.
    label_fontweight : str
        Font weight of the node labels.
    label_halo : bool
        Draw a white outline around the labels, so that they stay readable on top of edges.
    label_anchored : bool
        False: the middle of the text is at ``label_distance``. True: the side of the text that faces the node is, so long names do not cover
        the node.
    node_radius : float, optional
        Radius of the nodes; the axes are 1 wide. Default: 0.012 to 0.05, smaller for more nodes.
    loop_outward : bool
        True: self-loops point away from the centre of the network and the label moves beside the loop. False: the loop goes where most space
        is free.
    node_styles : dict {node: dict}, optional
        Look of single nodes, with any of the keys "facecolor", "edgecolor" and "linewidth".
    edge_linewidth : float, optional
        Line width of the edges in points. Default: 2 for a figure of 8 inches, in proportion for other sizes.
    node_edge_width : float
        Width of the white outline of the nodes, in points.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax : matplotlib.axes.Axes

    Raises
    ------
    ValueError
        If the matrix is not a square array of finite numbers, or if ``node_labels`` or ``fixed_pos`` does not cover every node.

    See Also
    --------
    network_from_scenarios : makes the matrix and the edge options from a result of `infer_with_twinfer`.

    Examples
    --------
    Gene 1 activates gene 2, gene 2 represses gene 3:

    >>> fig, ax = plot_grn([[0, 1, 0], [0, 0, -1], [0, 0, 0]], node_labels=["gene 1", "gene 2", "gene 3"])
    """
    # Check the input and fill in the defaults.
    matrix = _check_matrix(matrix)
    n_nodes = len(matrix)
    figsize, node_radius, font_size, label_font_size = _sizes(n_nodes, figsize, node_radius, font_size, label_font_size)
    if node_labels is None:
        node_labels = [f"$g_{{{node + 1}}}$" for node in range(n_nodes)]
    if len(node_labels) != n_nodes:
        raise ValueError("node_labels must contain one label per node.")
    graph = _build_graph(matrix)
    positions = _node_positions(n_nodes, fixed_pos)
    centroid = np.mean(list(positions.values()), axis=0)

    # Prepare the axes.
    own_figure = ax is None
    if own_figure:
        _, ax = plt.subplots(figsize=figsize)
    fig = ax.get_figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=font_size + 2, fontweight="bold", pad=10)

    # Colours and line widths of the edges.
    low, high = _weight_limits(graph, vmin, vmax)
    figure_scale = min(figsize) / 8.0
    style = _EdgeStyle(
        node_radius=node_radius, head_scale=figure_scale, line_width=2.0 * figure_scale if edge_linewidth is None else float(edge_linewidth),
        halo=edge_halo, line_styles=dict(edge_styles or {}), colors=dict(edge_colors or {}), signs=dict(edge_signs or {}),
        undirected={tuple(edge) for edge in (undirected_edges or ())},
        colormap=make_reds_blues_colormap(low, high), color_norm=Normalize(vmin=low, vmax=high))

    # Where the edges touch the nodes.
    shifts = _build_edge_shift_fractions(graph, positions, terminal_angle_tolerance, terminal_spread, reciprocal_separation, max_shift_fraction)
    depth_slots = _build_terminal_depth_slots(graph=graph, positions=positions, terminal_angle_tolerance=terminal_angle_tolerance)

    # Draw.
    _draw_edges(ax, graph, positions, style, shifts, depth_slots, terminal_depth_step, reciprocal_curve)
    loop_label_angles = _draw_self_loops(ax, matrix, graph, positions, centroid, style, loop_outward) if show_self_loops else {}
    _draw_nodes(ax, positions, node_radius, node_color, node_edge_width, node_styles)
    texts = _draw_labels(ax, node_labels, positions, centroid, loop_label_angles, node_radius * label_distance, label_anchored, label_halo,
                         fontsize=label_font_size, color=font_color, fontweight=label_fontweight)
    if fixed_pos is None:
        _move_labels_apart(ax, texts, positions)
    if show_colorbar:
        _draw_colorbar(ax, style.colormap, style.color_norm, colorbar_label)
    if own_figure:
        fig.tight_layout()
    return fig, ax


def network_from_scenarios(
    result,
    genes=None,
    time=None,
    weight=None,
    solid_scenarios=(2,),
    dashed_scenarios=(3, 4),
    scenario_colors=None,
    z_rho_dag_threshold=1.96,
    z_rho_dag_minus_rho_s_threshold=1.96,
):
    """Turn a result of `infer_with_twinfer` into the inputs of `plot_grn`.

    How a pair is drawn depends on its inference scenario:

    - 1 (no regulation), or no scenario: not drawn.
    - 2 (regulation): solid line. Directed if the size of z_rho_dag is above its threshold.
    - 3 (regulation + heterogeneity): dashed line. Directed if z_rho_dag_minus_rho_s is above its threshold.
    - 4 (heterogeneity): dashed line, never directed.

    A dashed line means that the cells of a clone share the correlation through their cell state (z_rho_s is significant).

    The two directions of a pair are tested separately (`twinfer.utils.ranked_edges.pair_directions`), so both can be drawn: the genes regulate
    each other. A pair without a significant direction, or a result with one time point, gives a plain line. A directed edge ends in an
    arrowhead if its z_rho_dag is positive and in a bar if it is negative, whatever its colour shows.

    Parameters
    ----------
    result : pandas.DataFrame
        Returned by `infer_with_twinfer`, one row per gene pair.
    genes : list of str, optional
        The genes to draw, in the order of the nodes. Pairs with other genes are left out. Default: all genes, in order of appearance.
    time : number, optional
        Two time points: the one whose scenario and scores are used, as given in ``time_points``, e.g. 20. Default: the second one.
    weight : str, optional
        Column that gives the colour of the edges, without _t1 or _t2. Default: "z_rho_Delta" with one time point. With two, "z_rho_dag" of the
        drawn direction; a line without direction takes the larger one, and a pair whose direction was not tested takes z_rho_Delta.
    solid_scenarios, dashed_scenarios : tuple of int
        Inference scenarios drawn as solid and as dashed lines. Others are not drawn.
    scenario_colors : dict {scenario: colour}, optional
        Draw all edges of a scenario in one colour instead of the colour of their weight, e.g. ``{4: "grey"}``.
    z_rho_dag_threshold, z_rho_dag_minus_rho_s_threshold : float
        Thresholds for the direction, see the list above.

    Returns
    -------
    plot_kwargs : dict
        matrix, node_labels, edge_styles, undirected_edges, edge_signs and, with ``scenario_colors``, edge_colors. Other options of `plot_grn`
        can be added in the call.
    edges : pandas.DataFrame
        One row per drawn edge: source, target, weight (the value behind the colour), inference_scenario, line_style, directed, and z_rho_dag of
        the drawn direction (NaN if it was not tested).

    Examples
    --------
    >>> result = infer_with_twinfer(table, genes, time_points=[20])
    >>> plot_kwargs, edges = network_from_scenarios(result)
    >>> fig, ax = plot_grn(**plot_kwargs, colorbar_label="z_rho_Delta")
    """
    suffix = time_suffix(result, time)

    scenario_column = f"inference_scenario{suffix}"
    has_cross = {"z_rho_dag_xy", "z_rho_dag_yx", "z_rho_dag_minus_rho_s_xy", "z_rho_dag_minus_rho_s_yx"} <= set(result.columns)
    if weight is None:
        weight = "z_rho_dag" if has_cross else "z_rho_Delta"
    if weight == "z_rho_dag" and not has_cross:
        raise ValueError("weight z_rho_dag needs a result with two time points (columns z_rho_dag_xy, z_rho_dag_yx, z_rho_dag_minus_rho_s_xy, z_rho_dag_minus_rho_s_yx)")
    weight_column = f"z_rho_Delta{suffix}" if weight == "z_rho_dag" else f"{weight}{suffix}"

    for column in (scenario_column, weight_column):
        if column not in result.columns:
            raise ValueError(
                f"result has no column {column}"
            )

    if result.duplicated(["gene_x", "gene_y"]).any():
        raise ValueError(
            "result has several rows for a gene pair: "
            "keep one time pair (t1, t2)"
        )

    if genes is None:
        genes = list(
            dict.fromkeys(
                list(result["gene_x"])
                + list(result["gene_y"])
            )
        )

    index = {
        gene: position
        for position, gene in enumerate(genes)
    }

    matrix = np.zeros(
        (len(genes), len(genes))
    )
    edge_styles = {}
    edge_colors = {}
    edge_signs = {}
    undirected_edges = set()
    edges = []

    for row in result.itertuples(index=False):
        row = row._asdict()
        scenario = row[scenario_column]

        if pd.isna(scenario):
            continue

        scenario = int(scenario)

        if scenario in solid_scenarios:
            line_style = "solid"
        elif scenario in dashed_scenarios:
            line_style = "--"
        else:
            continue

        if row["gene_x"] not in index or row["gene_y"] not in index:
            continue

        if has_cross:
            directions = pair_directions(row["z_rho_dag_xy"], row["z_rho_dag_yx"], row["z_rho_dag_minus_rho_s_xy"],
                                         row["z_rho_dag_minus_rho_s_yx"], scenario, z_rho_dag_threshold, z_rho_dag_minus_rho_s_threshold)
        else:
            directions = [(True, np.nan, False)]
        if scenario == 4:                                            # heterogeneity only: one edge without direction
            directions = [(directions[0][0], directions[0][1], False)] if len(directions) == 1 else \
                         [max(((f, z, False) for f, z, _ in directions), key=lambda d: abs(d[1]))]

        for forward, z_rho_dag, directed in directions:
            source = index[row["gene_x"] if forward else row["gene_y"]]
            target = index[row["gene_y"] if forward else row["gene_x"]]

            value = z_rho_dag if weight == "z_rho_dag" and not pd.isna(z_rho_dag) else row[weight_column]
            matrix[source, target] = value
            edge_styles[(source, target)] = line_style
            if scenario_colors and scenario in scenario_colors:
                edge_colors[(source, target)] = scenario_colors[scenario]

            if directed:
                edge_signs[(source, target)] = 1 if z_rho_dag >= 0 else -1
            else:
                undirected_edges.add(
                    (source, target)
                )

            edges.append(
                dict(
                    source=genes[source],
                    target=genes[target],
                    weight=value,
                    inference_scenario=scenario,
                    line_style=line_style,
                    directed=directed,
                    z_rho_dag=z_rho_dag,
                )
            )

    plot_kwargs = dict(
        matrix=matrix,
        node_labels=list(genes),
        edge_styles=edge_styles,
        undirected_edges=undirected_edges,
        edge_signs=edge_signs,
    )
    if scenario_colors:
        plot_kwargs["edge_colors"] = edge_colors

    edges = pd.DataFrame(
        edges,
        columns=[
            "source",
            "target",
            "weight",
            "inference_scenario",
            "line_style",
            "directed",
            "z_rho_dag",
        ],
    )

    return plot_kwargs, edges


def _filled_head(tip, direction, length, half_width, color):
    """Filled triangle used as arrowhead, without an outline.

    Parameters
    ----------
    tip : array (x, y)
    direction : array
        Direction in which the head points, length 1.
    length, half_width : float
        Length of the head and half the width of its base.

    Returns
    -------
    matplotlib.patches.Polygon
    """
    direction = np.asarray(direction, float)
    normal = np.array([-direction[1], direction[0]])
    base = np.asarray(tip, float) - direction * length
    return plt.Polygon([np.asarray(tip, float), base + normal * half_width, base - normal * half_width], closed=True, facecolor=color, edgecolor="none", linewidth=0, zorder=2.2)


def low_crossing_circle(n_nodes, edges, radius=0.36, centre=(0.5, 0.5), n_restarts=12, n_steps=2500, seed=0):
    """Place the nodes on a circle in an order in which few edges cross.

    The order is found by simulated annealing: two nodes are swapped again and again, and a swap is kept if fewer edges cross or, less often,
    if not. Linked nodes are also kept close to each other. The result is good, but not always the best possible.

    Parameters
    ----------
    n_nodes : int
        Number of nodes, numbered from 0.
    edges : iterable of (source, target)
        Direction and self-loops do not matter.
    radius : float
    centre : (float, float)
        Radius and centre of the circle. The defaults are those of `plot_grn`.
    n_restarts, n_steps : int
        Number of searches, and of swaps in each. More can give fewer crossings but take longer.
    seed : int
        Makes the search repeatable.

    Returns
    -------
    dict {node: array (x, y)}
        For ``fixed_pos`` of `plot_grn`. Use the same one to draw several networks of the same genes.
    """
    chords = sorted({tuple(sorted((int(a), int(b)))) for a, b in edges if a != b})
    rng = np.random.default_rng(seed)

    def cost(order):
        """Layout cost of a node order on the circle: number of crossing chords plus 0.01 x total chord length."""
        place = np.empty(n_nodes, dtype=int)
        place[order] = np.arange(n_nodes)
        crossings = 0
        for i in range(len(chords)):
            a, b = sorted((place[chords[i][0]], place[chords[i][1]]))
            for j in range(i + 1, len(chords)):
                c, d = place[chords[j][0]], place[chords[j][1]]
                if len({a, b, c, d}) == 4 and ((a < c < b) != (a < d < b)):
                    crossings += 1
        length = sum(min(abs(place[u] - place[v]), n_nodes - abs(place[u] - place[v])) for u, v in chords)
        return crossings + 0.01 * length

    best_order, best_cost = None, np.inf
    for _ in range(n_restarts):
        order = rng.permutation(n_nodes)
        current = cost(order)
        for step in range(n_steps):
            temperature = 1.5 * (1 - step / n_steps) + 0.02
            i, j = rng.choice(n_nodes, 2, replace=False)
            trial = order.copy()
            trial[i], trial[j] = trial[j], trial[i]
            new = cost(trial)
            if new <= current or rng.random() < np.exp((current - new) / temperature):
                order, current = trial, new
        if current < best_cost:
            best_order, best_cost = order.copy(), current
    angles = np.linspace(3.0 * np.pi / 4.0, 3.0 * np.pi / 4.0 - 2.0 * np.pi, n_nodes, endpoint=False)
    return {int(node): np.array([centre[0] + radius * np.cos(angles[k]), centre[1] + radius * np.sin(angles[k])]) for k, node in enumerate(best_order)}
