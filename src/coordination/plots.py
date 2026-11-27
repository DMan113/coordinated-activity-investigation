"""Figures for the notebook and the report. Each function returns a matplotlib Figure.

Colours follow a validated categorical palette (colour-blind safe on adjacent
pairs). Groups keep the same colour in every figure; identity never relies on
colour alone (direct labels or a legend are always present).
"""

from __future__ import annotations

import unicodedata
from typing import Final

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from coordination.narratives import NARRATIVES
from coordination.schema import Col

PALETTE: Final = [
    "#257de0", "#f47230", "#00b894", "#f2a600",
    "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
]  # fmt: skip
GROUP_COLORS: Final = {"high": PALETTE[0], "medium": PALETTE[1], "not flagged": "#9c9c9c"}
TEXT: Final = "#191919"
MUTED: Final = "#666666"
GRID: Final = "#e6e6e6"
UNCLEAR: Final = "#c8c8c8"


def display_name(name: str) -> str:
    """Readable label: fold stylised Unicode, and make look-alike spellings visible."""
    folded = " ".join(unicodedata.normalize("NFKC", name).split())
    return f"{folded} (spelt with L, not I)" if folded.lower() == "lran" else folded


def _style(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def timeline(daily: pd.DataFrame, events: dict[str, str], start: str) -> Figure:
    """Posts per day by group, with dated events as vertical rules."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    data = daily.loc[start:]
    for group in ("high", "medium", "not flagged"):
        if group in data:
            ax.plot(data.index, data[group], color=GROUP_COLORS[group], linewidth=2, label=group)
    top = data.max().max()
    for i, (date, label) in enumerate(events.items()):
        ax.axvline(pd.Timestamp(date), color=MUTED, linewidth=1, linestyle="--")
        ax.text(pd.Timestamp(date), top * (1.0 - 0.12 * i), f" {label}",
                color=MUTED, fontsize=8, va="top")  # fmt: skip
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylabel("posts per day", color=MUTED, fontsize=9)
    _style(ax)
    fig.tight_layout()
    return fig


def narrative_shares(shares: pd.DataFrame) -> Figure:
    """100% horizontal bars: narrative mix per account group."""
    groups = [g for g in ("high", "medium", "not flagged") if g in shares.columns]
    fig, ax = plt.subplots(figsize=(9, 2.8))
    left = np.zeros(len(groups))
    colors = {n: (UNCLEAR if n == "unclear" else PALETTE[i]) for i, n in enumerate(NARRATIVES)}
    for narrative in NARRATIVES:
        values = shares.loc[narrative, groups].to_numpy() * 100
        ax.barh(groups, values, left=left, color=colors[narrative], edgecolor="white", linewidth=2,
                label=narrative.replace("_", " "))  # fmt: skip
        for y, (x0, v) in enumerate(zip(left, values, strict=True)):
            if v >= 8:
                ax.text(x0 + v / 2, y, f"{v:.0f}%", ha="center", va="center",
                        color=TEXT if narrative == "unclear" else "white",
                        fontsize=8, fontweight="bold")  # fmt: skip
        left += values
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the group's posts, %", color=MUTED, fontsize=9)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    _style(ax)
    ax.grid(False)
    fig.tight_layout()
    return fig


def fingerprint_network(
    edges: pd.DataFrame, accounts: pd.DataFrame, min_weight: float, seed: int = 1
) -> Figure:
    """Accounts linked by rare shared artefacts; node colour = assessment group.

    ``accounts`` is indexed by user id with columns ``user_name``, ``group``, ``n_posts``.
    """
    kept = edges[edges["weight"] >= min_weight]
    graph: nx.Graph = nx.Graph()
    graph.add_weighted_edges_from(
        kept[["user_id_a", "user_id_b", "weight"]].itertuples(index=False)
    )
    pos = _component_layout(graph, seed)
    fig, ax = plt.subplots(figsize=(9, 5))
    widths = [0.4 + 0.25 * graph[u][v]["weight"] for u, v in graph.edges]
    nx.draw_networkx_edges(graph, pos, ax=ax, width=widths, edge_color="#c8c8c8")
    nodes = list(graph.nodes)
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        nodelist=nodes,
        node_color=[GROUP_COLORS[accounts.at[n, "group"]] for n in nodes],
        node_size=[40 + 4 * accounts.at[n, "n_posts"] for n in nodes],
        edgecolors="white",
        linewidths=2,
    )
    for n in nodes:
        x, y = pos[n]
        label = display_name(accounts.at[n, "user_name"])
        ax.text(x, y + 0.07, label, fontsize=10, ha="center", color=TEXT)
    handles = [
        Line2D([], [], marker="o", linestyle="", color=c, markersize=8, label=g)
        for g, c in GROUP_COLORS.items()
    ]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower right")
    ax.axis("off")
    ax.margins(x=0.08, y=0.08)
    fig.tight_layout()
    return fig


def _component_layout(graph: nx.Graph, seed: int) -> dict[str, np.ndarray]:
    """Spring layout per connected component; the largest on the left, the rest stacked right."""
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    pos: dict[str, np.ndarray] = {}
    x_offset, side_y = 0.0, 1.0
    for i, nodes in enumerate(components):
        sub = graph.subgraph(nodes)
        local = nx.spring_layout(sub, weight="weight", seed=seed, k=1.6, iterations=200)
        coords = np.array(list(local.values()))
        span = np.ptp(coords, axis=0).max() or 1.0
        scale = 2.6 if i == 0 else 0.5 + 0.1 * len(nodes)
        coords = (coords - coords.mean(axis=0)) / span * scale
        if i == 0:
            shift = np.array([0.0, 0.0])
            x_offset = coords[:, 0].max() + 0.9
        else:
            shift = np.array([x_offset, side_y])
            side_y -= 0.9
        for node, xy in zip(local, coords + shift, strict=True):
            pos[node] = xy
    return pos


def null_distribution(null: np.ndarray, observed: float, label: str) -> Figure:
    """Permutation null distribution with the observed value marked."""
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(null, bins=range(int(null.min()), int(max(null.max(), observed)) + 2),
            color=PALETTE[0], edgecolor="white", linewidth=1)  # fmt: skip
    ax.axvline(observed, color=PALETTE[7], linewidth=2)
    ax.text(observed, ax.get_ylim()[1] * 0.9, f"  observed: {observed:.0f}", color=TEXT, fontsize=9)
    ax.set_xlabel(label, color=MUTED, fontsize=9)
    ax.set_ylabel("permutations", color=MUTED, fontsize=9)
    _style(ax)
    fig.tight_layout()
    return fig


def engagement_concentration(table: pd.DataFrame, top: int = 12) -> Figure:
    """Share of all engagement per account (top N), coloured by group."""
    data = table.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(data["user_name"].map(display_name), data["share"] * 100,
            color=[GROUP_COLORS[g] for g in data["group"]], height=0.7)  # fmt: skip
    for y, v in enumerate(data["share"] * 100):
        ax.text(v + 0.4, y, f"{v:.1f}%", va="center", fontsize=8, color=TEXT)
    handles = [Rectangle((0, 0), 1, 1, color=c, label=g) for g, c in GROUP_COLORS.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    ax.set_xlabel("share of all engagement in the dataset, %", color=MUTED, fontsize=9)
    _style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def posting_clock(posts: pd.DataFrame, user_id: str) -> Figure:
    """One account's posts: date vs time of day. Scheduler grids show as straight rows."""
    mine = posts[posts[Col.USER_ID] == user_id]
    t = mine[Col.CREATED_AT]
    hour = t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600
    on_zero = t.dt.second == 0
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.scatter(t[~on_zero], hour[~on_zero], s=14, color="#9c9c9c", label="other posts")
    ax.scatter(t[on_zero], hour[on_zero], s=22, color=PALETTE[7], label="posted at second :00")
    ax.set_ylim(0, 24)
    ax.set_yticks(range(0, 25, 6))
    ax.set_ylabel("time of day (h)", color=MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    return fig
