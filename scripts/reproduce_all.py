#!/usr/bin/env python3
"""Deterministic standalone regeneration of all 10 main figures (Fig. 1--10) and
3 supplementary figures (Fig. S1--S3) from processed summary CSV tables and
processed 2D figure-source arrays using strictly relative repository paths.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.tri import Triangulation
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_2D_DIR = ROOT / "data" / "figure_source_2d"
ORIG_TBL_ROOT = ROOT / "tables"
REV1_TBL_ROOT = ROOT / "tables"
FIG_DIR = ROOT / "reproduced_figures"
QA_DIR = ROOT / "reproduced_figures" / "qa"
QA_PNG_DIR = ROOT / "reproduced_figures" / "png"

MM_PER_INCH = 25.4
DEPTH_DATUM_M = 2000.0
PRESSURE_GATE_KPA = 50.0

CP_CODES_8 = ["30d", "1yr", "2yr", "3yr", "4yr", "5yr", "5yr30d", "5yr90d"]
CP_SHORT = {
    "30d": "30 d",
    "1yr": "1 yr",
    "2yr": "2 yr",
    "3yr": "3 yr",
    "4yr": "4 yr",
    "5yr": "5 yr",
    "5yr30d": "+30 d",
    "5yr90d": "+90 d",
}
CP_LABELS_8 = [CP_SHORT[c] for c in CP_CODES_8]

INTERVALS_ALL = ["S_L", "S_R", "S_C", "S_T"]
INTERVALS_EVAL = ["S_R", "S_C", "S_T"]
IV_TEX = {
    "S_L": r"$S_{\mathrm{L}}$",
    "S_R": r"$S_{\mathrm{R}}$",
    "S_C": r"$S_{\mathrm{C}}$",
    "S_T": r"$S_{\mathrm{T}}$",
    "Tied": "Tied",
    "< 50 kPa": "< 50 kPa",
}
INTERVAL_COLORS = {
    "S_L": "#64748B",
    "S_R": "#D88B2B",
    "S_C": "#2F78B7",
    "S_T": "#5C8F70",
    "Tied (<5 pp lead)": "#B8BDC6",
    "Below threshold": "#E5E8EB",
}

STATE_COLORS = {
    "Hydraulic inactive (mechanical only)": "#496A70",
    "Hydraulically & mechanically partitioned": "#B84A39",
    "Co-located": "#2A9D8F",
    "Unresolved tie": "#B8BDC6",
    "Below threshold": "#E5E8EB",
}
STATE_SHORT = {
    "Hydraulic inactive (mechanical only)": "shear\nonly",
    "Hydraulically & mechanically partitioned": "partitioned",
    "Co-located": "co-located",
    "Unresolved tie": "tied\n(<5 pp)",
    "Below threshold": "below\n50 kPa",
}
STATE_LEGEND_LABELS = {
    "Hydraulic inactive (mechanical only)": r"Shear-active only ($\overline{\Delta p_w}^{\,+} < 50$ kPa)",
    "Hydraulically & mechanically partitioned": r"Partitioned ($\Delta p_w^+$ and $|\Delta\tau|$ in distinct intervals)",
    "Co-located": r"Co-located (both in $S_{\mathrm{R}}$)",
    "Unresolved tie": "Hydraulic share tie (<5 pp lead)",
}

SN_LEVELS = [0.0, 0.02, 0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.85]
SN_COLORS = ["#F8FAFC", "#FEF0D9", "#FDD49E", "#FDBB84", "#FC8D59", "#E34A33", "#B30000", "#67001F"]

DPW_LEVELS = [-1600, -1000, -400, -150, -50, 50, 200, 600, 1200, 2200]
DPW_COLORS = [
    "#164E63",
    "#2166AC",
    "#4393C3",
    "#92C5DE",
    "#F5F7FA",
    "#FDDBC7",
    "#F4A582",
    "#D6604D",
    "#B2182B",
]

DTAU_LEVELS = [0, 25, 50, 100, 200, 350, 500, 750, 1050]
DTAU_COLORS = [
    "#F5F7FA",
    "#E2E8F0",
    "#FEF0D9",
    "#FDCC8A",
    "#FC8D59",
    "#E34A33",
    "#B30000",
    "#67001F",
]


def configure_style() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7.9,
            "axes.titlesize": 8.4,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#1E293B",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3.1,
            "ytick.major.size": 3.1,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            "lines.linewidth": 1.35,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def mm_size(w_mm: float, h_mm: float) -> tuple[float, float]:
    return (w_mm / MM_PER_INCH, h_mm / MM_PER_INCH)


def style_axis(ax: plt.Axes, grid: str = "y", top_ticks: bool = True, right_ticks: bool = True) -> None:
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#1E293B")
        sp.set_linewidth(0.75)
    ax.tick_params(
        which="major",
        direction="in",
        length=3.1,
        width=0.75,
        colors="#1E293B",
        top=top_ticks,
        right=right_ticks,
    )
    if grid:
        ax.grid(True, axis=grid, color="#DCE1E7", lw=0.55, alpha=0.85)
        ax.set_axisbelow(True)


def add_panel_caption(ax: plt.Axes, text: str, y_offset: float = -0.24) -> None:
    ax.text(
        0.5,
        y_offset,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="#1E293B",
        clip_on=False,
    )


def save_all_formats(fig: plt.Figure, stem: str, pad_inches: float = 0.16) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    QA_PNG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    svg_path = FIG_DIR / f"{stem}.svg"
    png_path = QA_PNG_DIR / f"{stem}.png"

    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(svg_path, facecolor="white", bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(png_path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    return pdf_path


def _tex_iv_label(val: str) -> str:
    raw = val.replace("-dominated", "") if val.endswith("-dominated") else val
    if raw in IV_TEX:
        return IV_TEX[raw]
    if raw == "Tied (<5 pp lead)":
        return "Tied"
    if raw == "Below threshold":
        return "< 50 kPa"
    return raw


def load_2d_snapshot(name: str) -> dict[str, Any]:
    npz_path = DATA_2D_DIR / f"{name}.npz"
    with np.load(npz_path, allow_pickle=False) as z:
        x = z["x"].astype(float)
        d = z["d"].astype(float)
        triangles = z["triangles"].astype(np.int32)
        tri_sn_t = z["tri_sn_triangles"].astype(np.int32)
        out: dict[str, Any] = {
            "x": x,
            "d": d,
            "triangles": triangles,
            "tri": Triangulation(x, d, triangles),
            "tri_sn": Triangulation(x, d, tri_sn_t),
            "seal_verts": z["seal_verts"].astype(float),
            "sn": z["sn"].astype(float),
            "dpw_kpa": z["dpw_kpa"].astype(float),
            "dtau_kpa": z["dtau_kpa"].astype(float),
            "fault_segs": z["fault_segs"].astype(float),
            "strata_segs": z["strata_segs"].astype(float),
            "well_a": tuple(float(v) for v in z["well_a"]),
            "well_b": tuple(float(v) for v in z["well_b"]),
        }
        if "display_cats" in z:
            out["display_cats"] = z["display_cats"]
            out["core_mask"] = z["core_mask"].astype(bool)
            out["core_d"] = z["core_d"].astype(float)
            out["core_x"] = z["core_x"].astype(float)
        return out


def _overlay_structure(
    ax: plt.Axes,
    state: dict[str, Any],
    show_well_b: bool = True,
    show_well_labels: bool = False,
    show_interval_lines: bool = True,
) -> None:
    strata_lc = LineCollection(
        state["strata_segs"], colors="#475569", linewidths=0.45, linestyles="-", alpha=0.55, zorder=4
    )
    fault_lc = LineCollection(
        state["fault_segs"], colors="#111827", linewidths=0.75, linestyles="-", alpha=0.90, zorder=5
    )
    ax.add_collection(strata_lc)
    ax.add_collection(fault_lc)
    if show_interval_lines:
        for d_line in (1350.0, 1450.0, 1600.0):
            ax.axhline(d_line, color="#64748B", lw=0.45, ls=":", alpha=0.60, zorder=3)

    wa_x, wa_d = state["well_a"]
    ax.plot(
        wa_x,
        wa_d,
        marker="v",
        markersize=4.3,
        color="#991B1B",
        markeredgecolor="white",
        markeredgewidth=0.45,
        zorder=6,
    )
    if show_well_b:
        wb_x, wb_d = state["well_b"]
        ax.plot(
            wb_x,
            wb_d,
            marker="s",
            markersize=3.9,
            color="#1E3A8A",
            markeredgecolor="white",
            markeredgewidth=0.45,
            zorder=6,
        )
    pill = dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88)
    if show_well_labels:
        if show_well_b:
            ax.text(
                wa_x + 25.0,
                wa_d + 45.0,
                "Well A",
                fontsize=7.1,
                fontweight="bold",
                color="#7F1D1D",
                ha="left",
                va="top",
                bbox=pill,
                zorder=7,
            )
            wb_x, wb_d = state["well_b"]
            ax.text(
                wb_x,
                wb_d - 34.0,
                "Well B",
                fontsize=7.1,
                fontweight="bold",
                color="#1E3A8A",
                ha="center",
                va="bottom",
                bbox=pill,
                zorder=7,
            )
        else:
            ax.annotate(
                "Well A",
                xy=(wa_x, wa_d),
                xytext=(wa_x - 95.0, wa_d - 8.0),
                fontsize=7.1,
                fontweight="bold",
                color="#7F1D1D",
                ha="right",
                va="center",
                bbox=pill,
                arrowprops={"arrowstyle": "->", "color": "#7F1D1D", "lw": 0.7},
                zorder=7,
            )


# ---------------------------------------------------------------------------
# MAIN FIG. 1: Merged Geometry + Fault Intervals + Operational Schedule
# ---------------------------------------------------------------------------
def build_fig01_geometry_and_schedule(b00_state: dict[str, Any]) -> Path:
    x_n = b00_state["x"]
    d_n = b00_state["d"]
    tris = b00_state["triangles"]

    cat_map = {
        "Overburden": "Overburden",
        "Aquifer": "Aquifer",
        "Upper_caprock": "Upper/under caprock",
        "Under_caprock": "Upper/under caprock",
        "Transition_zone": "Transition zone",
        "Reservoir": "Reservoir",
        "Well_A": "Reservoir",
        "Well_B": "Reservoir",
        "Underburden": "Underburden",
        "Fault_damage_upper": "Fault damage zone",
        "Fault_damage_reservoir": "Fault damage zone",
        "Fault_damage_under": "Fault damage zone",
        "Fault_core": "Fault core",
    }
    colors = {
        "Overburden": "#E8ECEF",
        "Aquifer": "#BFE4DD",
        "Upper/under caprock": "#BFD7EA",
        "Transition zone": "#F2DEA4",
        "Reservoir": "#E9B96E",
        "Underburden": "#D7CEC2",
        "Fault damage zone": "#B7B1A8",
        "Fault core": "#4F4A45",
    }
    draw_order = [
        "Overburden",
        "Aquifer",
        "Upper/under caprock",
        "Transition zone",
        "Reservoir",
        "Underburden",
        "Fault damage zone",
        "Fault core",
    ]
    cats = np.asarray(b00_state["display_cats"], dtype=object)
    verts_all = np.stack([x_n[tris], d_n[tris]], axis=-1)

    fig = plt.figure(figsize=mm_size(156, 146))
    gs_top = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.97, bottom=0.49, width_ratios=[1.68, 1.0], wspace=0.28)
    gs_bot = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.31, bottom=0.09, width_ratios=[1.20, 2.25], wspace=0.22)

    ax = fig.add_subplot(gs_top[0, 0])
    for cat in draw_order:
        mask = cats == cat
        if not np.any(mask):
            continue
        pc = PolyCollection(
            verts_all[mask],
            facecolors=colors[cat],
            edgecolors=colors[cat],
            linewidths=0.08,
            zorder=2 if cat.startswith("Fault") else 1,
        )
        ax.add_collection(pc)

    ax.add_collection(LineCollection(b00_state["strata_segs"], colors="#475569", linewidths=0.45, alpha=0.65, zorder=3))
    ax.add_collection(LineCollection(b00_state["fault_segs"], colors="#1E293B", linewidths=0.70, alpha=0.90, zorder=4))

    wa_x, wa_d = b00_state["well_a"]
    wb_x, wb_d = b00_state["well_b"]
    ax.plot(wa_x, wa_d, marker="v", ms=5.3, color="#B6403A", markeredgecolor="white", markeredgewidth=0.55, zorder=6)
    ax.plot(wb_x, wb_d, marker="s", ms=4.8, color="#1D4ED8", markeredgecolor="white", markeredgewidth=0.55, zorder=6)
    pill = dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.90)
    ax.text(
        wa_x - 35,
        wa_d - 28,
        "Well A\n" + r"($\mathrm{CO}_2$ inj.)",
        fontsize=7.0,
        fontweight="bold",
        color="#991B1B",
        ha="right",
        va="bottom",
        bbox=pill,
        zorder=7,
    )
    ax.text(
        wb_x + 35,
        wb_d - 28,
        "Well B\n(relief)",
        fontsize=7.0,
        fontweight="bold",
        color="#1E3A8A",
        ha="left",
        va="bottom",
        bbox=pill,
        zorder=7,
    )
    # Explicit structural geology block tags (Left = Hanging wall, Right = Footwall)
    block_pill = dict(boxstyle="round,pad=0.10", fc="white", ec="#CBD5E1", lw=0.45, alpha=0.93)
    ax.text(650.0, 1110.0, "Hanging wall (uplifted)", fontsize=7.1, fontweight="bold", color="#1E293B", ha="center", va="center", bbox=block_pill, zorder=7)
    ax.text(2360.0, 1110.0, "Footwall", fontsize=7.1, fontweight="bold", color="#1E293B", ha="center", va="center", bbox=block_pill, zorder=7)

    ax.set_xlim(0, 3000)
    ax.set_ylim(2000, 1000)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Horizontal coordinate, $x$ (m)")
    ax.set_ylabel(r"Burial depth, $D$ (m)")
    style_axis(ax, grid="", top_ticks=True, right_ticks=True)

    ax1 = fig.add_subplot(gs_top[0, 1])
    dz_mask = cats == "Fault damage zone"
    ax1.add_collection(
        PolyCollection(verts_all[dz_mask], facecolors="#E2E5E9", edgecolors="#E2E5E9", linewidths=0.08, zorder=1)
    )
    core_mask = b00_state["core_mask"]
    core_d = b00_state["core_d"]
    core_x = b00_state["core_x"]

    iv_defs = [
        ("S_T", 1300.0, 1350.0),
        ("S_C", 1350.0, 1450.0),
        ("S_R", 1450.0, 1600.0),
        ("S_L", 1600.0, 1800.0),
    ]
    for iv, d_lo, d_hi in iv_defs:
        m_iv = core_mask & (core_d >= d_lo - 1e-6) & (core_d <= d_hi + 1e-6)
        ax1.add_collection(
            PolyCollection(
                verts_all[m_iv],
                facecolors=INTERVAL_COLORS[iv],
                edgecolors=INTERVAL_COLORS[iv],
                linewidths=0.15,
                zorder=3,
            )
        )
        if np.any(m_iv):
            x_right = float(np.mean(core_x[m_iv])) + 28.0
            ax1.text(
                x_right,
                0.5 * (d_lo + d_hi),
                f"{IV_TEX[iv]} ({int(d_lo)}–{int(d_hi)} m)",
                color=INTERVAL_COLORS[iv],
                fontweight="bold",
                fontsize=7.2,
                va="center",
                ha="left",
                bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.92},
                zorder=5,
            )
    for d_sep in (1350, 1450, 1600):
        ax1.axhline(d_sep, color="#64748B", lw=0.65, ls="--", zorder=4)
    ax1.set_xlim(1310, 2080)
    ax1.set_ylim(1825, 1275)
    ax1.set_xlabel(r"Horizontal coordinate, $x$ (m)")
    ax1.set_ylabel(r"Burial depth, $D$ (m)")
    style_axis(ax1, grid="", top_ticks=True, right_ticks=True)

    pos0 = ax.get_position()
    pos1 = ax1.get_position()
    y_cap_top = min(pos0.y0, pos1.y0) - 0.062
    fig.text(0.5 * (pos0.x0 + pos0.x1), y_cap_top, "(a) Reverse-fault stratigraphy and well layout", ha="center", va="top", fontsize=7.9, fontweight="bold", color="#1E293B")
    fig.text(0.5 * (pos1.x0 + pos1.x1), y_cap_top, "(b) Prespecified fault-core intervals", ha="center", va="top", fontsize=7.9, fontweight="bold", color="#1E293B")

    leg_handles = [Patch(facecolor=colors[c], edgecolor="#64748B", lw=0.4, label=c) for c in draw_order]
    leg_handles.append(Line2D([0], [0], marker="v", color="w", markerfacecolor="#B6403A", ms=5.2, label="Well A (hanging wall)"))
    leg_handles.append(Line2D([0], [0], marker="s", color="w", markerfacecolor="#1D4ED8", ms=4.8, label="Well B (footwall)"))
    fig.legend(
        handles=leg_handles,
        loc="center",
        bbox_to_anchor=(0.53, 0.365),
        ncol=5,
        frameon=False,
        handletextpad=0.32,
        columnspacing=0.75,
        fontsize=7.1,
    )

    # Bottom row: operational schedule
    early = fig.add_subplot(gs_bot[0, 0])
    stages = fig.add_subplot(gs_bot[0, 1])

    early.set_xlim(0, 4800)
    early.set_ylim(0.10, 1.94)
    early.hlines(1.38, 660, 4800, color="#2878B5", lw=5.0)
    early.hlines(0.76, 660, 4260, color="#D98C24", lw=5.0)
    early.hlines(0.76, 4260, 4800, color="#9B5B12", lw=5.0)
    for xv in (660, 4260):
        early.axvline(xv, color="#4B5963", lw=0.8, ls=":")
    pill_w = {"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.92}
    early.annotate(
        "660 s datum",
        xy=(660, 0.76),
        xytext=(920, 0.35),
        arrowprops={"arrowstyle": "-", "color": "#4B5963", "lw": 0.7},
        ha="left",
        va="center",
        fontsize=7.1,
        bbox=pill_w,
        zorder=5,
    )
    early.annotate(
        "4260 s hold",
        xy=(4260, 0.76),
        xytext=(4020, 0.21),
        arrowprops={"arrowstyle": "-", "color": "#4B5963", "lw": 0.7},
        ha="right",
        va="center",
        fontsize=7.1,
        bbox=pill_w,
        zorder=5,
    )
    early.text(760, 1.58, r"Well A $\mathrm{CO}_2$ active", color="#205E8C", fontsize=7.1, bbox=pill_w, zorder=5)
    early.text(760, 0.98, "15.95 to 14.45 MPa", color="#955C16", fontsize=7.1, bbox=pill_w, zorder=5)
    early.set_xticks([0, 1500, 3000, 4500])
    early.set_yticks([0.76, 1.38], ["Well B", "Well A"])
    early.set_xlabel("Elapsed time (s)")

    x_cp = np.arange(len(CP_LABELS_8), dtype=float)
    stages.set_xlim(-0.55, 7.55)
    stages.set_ylim(0.08, 2.04)
    stages.hlines(1.34, -0.45, 4.95, color="#2878B5", lw=5.0)
    stages.hlines(0.74, -0.45, 4.95, color="#9B5B12", lw=5.0)
    stages.hlines(1.34, 5.05, 7.45, color="#D5DAE0", lw=5.0)
    stages.hlines(0.74, 5.05, 7.45, color="#D5DAE0", lw=5.0)
    for xi in x_cp:
        stages.vlines(xi, 0.36, 1.84, color="#3F6F6F", lw=0.75, alpha=0.45, zorder=2)
        stages.scatter([xi], [1.86], s=14, color="#3F6F6F", zorder=3)
    stages.axvline(5.0, color="#B6403A", lw=1.0, ls="--")
    stages.annotate(
        "5 yr shut-in",
        xy=(5.0, 0.74),
        xytext=(5.18, 0.28),
        arrowprops={"arrowstyle": "-", "color": "#9F332F", "lw": 0.75},
        ha="left",
        va="center",
        fontsize=7.1,
        color="#9F332F",
        bbox=pill_w,
        zorder=5,
    )
    text_pill = dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=0.93)
    stages.text(2.2, 1.54, r"Well A: $0.0050$ kg$\,$m$^{-1}\,$s$^{-1}$", ha="center", va="center", color="#205E8C", fontsize=7.05, bbox=text_pill, zorder=5)
    stages.text(2.2, 0.96, r"Well B: $\Delta p_B = -1.50$ MPa (0 in pure inj.)", ha="center", va="center", color="#955C16", fontsize=7.05, bbox=text_pill, zorder=5)
    stages.text(6.32, 1.05, "shut in", ha="center", va="center", color="#5F6B75", fontsize=7.05, bbox=text_pill, zorder=5)
    stages.set_xticks(x_cp, CP_LABELS_8)
    stages.set_yticks([0.74, 1.34], ["Well B", "Well A"])
    stages.set_xlabel("Mechanical evaluation checkpoints")

    style_axis(early, grid="x", top_ticks=True, right_ticks=False)
    style_axis(stages, grid="x", top_ticks=True, right_ticks=False)
    early.tick_params(axis="y", length=0)
    stages.tick_params(axis="y", length=0)

    pos_e = early.get_position()
    pos_s = stages.get_position()
    y_cap_bot = min(pos_e.y0, pos_s.y0) - 0.058
    fig.text(0.5 * (pos_e.x0 + pos_e.x1), y_cap_bot, "(c) Early boundary ramp (0–4800 s)", ha="center", va="top", fontsize=7.9, fontweight="bold", color="#1E293B")
    fig.text(0.5 * (pos_s.x0 + pos_s.x1), y_cap_bot, "(d) Five-year operation and post-shut-in schedule", ha="center", va="top", fontsize=7.9, fontweight="bold", color="#1E293B")

    return save_all_formats(fig, "fig01_geometry_and_schedule")


# ---------------------------------------------------------------------------
# MAIN FIG. 2: 2D Baseline Simulation Fields (Refined 70,846-Element Mesh)
# ---------------------------------------------------------------------------
def build_fig02_2d_baseline_fields(
    fine_states: dict[str, dict[str, Any]],
) -> Path:
    fig = plt.figure(figsize=mm_size(156, 148), layout="constrained")
    gs = fig.add_gridspec(3, 4, width_ratios=[1.0, 1.0, 1.0, 0.055], wspace=0.07, hspace=0.28)

    sn_cmap = ListedColormap(SN_COLORS)
    sn_norm = BoundaryNorm(SN_LEVELS, sn_cmap.N)
    dpw_cmap = ListedColormap(DPW_COLORS)
    dpw_norm = BoundaryNorm(DPW_LEVELS, dpw_cmap.N)
    dtau_cmap = ListedColormap(DTAU_COLORS)
    dtau_norm = BoundaryNorm(DTAU_LEVELS, dtau_cmap.N)

    panel_letters = [["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]]
    col_keys = [("30d", "30 d"), ("1yr", "1 yr"), ("5yr", "5 yr")]

    mappable_sn = mappable_dpw = mappable_dtau = None

    for c_idx, (cp_key, col_lbl) in enumerate(col_keys):
        st = fine_states[cp_key]
        ax0 = fig.add_subplot(gs[0, c_idx])
        ax0.add_collection(PolyCollection(st["seal_verts"], facecolors="#EBF1F6", edgecolors="none", zorder=0))
        mappable_sn = ax0.tricontourf(
            st["tri_sn"], np.clip(st["sn"], 0.0, 0.849), levels=SN_LEVELS, cmap=sn_cmap, norm=sn_norm, zorder=1
        )
        _overlay_structure(ax0, st, show_well_b=False, show_well_labels=(c_idx == 0), show_interval_lines=False)
        ax0.set_xlim(550.0, 1600.0)
        ax0.set_ylim(1560.0, 1410.0)
        ax0.set_yticks([1420, 1450, 1500, 1550])
        seal_pill = {"boxstyle": "round,pad=0.07", "fc": "white", "ec": "none", "alpha": 0.90}
        if c_idx == 0:
            ax0.set_ylabel("Depth, $D$ (m)\n[reservoir zoom]")
            ax0.text(
                1480.0,
                1500.0,
                "Fault\ncore",
                fontsize=7.0,
                fontweight="bold",
                color="#111827",
                ha="right",
                va="center",
                bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.90},
                zorder=7,
            )
            ax0.text(
                980.0,
                1425.0,
                r"Upper caprock seal ($S_n = 0$)",
                fontsize=7.0,
                fontweight="bold",
                color="#334155",
                va="center",
                ha="center",
                bbox=seal_pill,
                zorder=7,
            )
        else:
            ax0.set_yticklabels([])
            ax0.text(
                980.0,
                1425.0,
                r"Upper caprock ($S_n = 0$)",
                fontsize=7.0,
                color="#334155",
                va="center",
                ha="center",
                bbox=seal_pill,
                zorder=7,
            )
        ax0.set_xticks([600, 900, 1200, 1500])
        ax0.set_xlabel("$x$ (m)")
        style_axis(ax0, grid="", top_ticks=True, right_ticks=True)
        add_panel_caption(ax0, rf"({panel_letters[0][c_idx]}) $\mathrm{{CO}}_2$ plume, {col_lbl}", y_offset=-0.34)

        ax1 = fig.add_subplot(gs[1, c_idx])
        mappable_dpw = ax1.tricontourf(
            st["tri"], np.clip(st["dpw_kpa"], -1599.0, 2199.0), levels=DPW_LEVELS, cmap=dpw_cmap, norm=dpw_norm, zorder=1
        )
        _overlay_structure(ax1, st, show_well_b=True, show_well_labels=(c_idx == 0), show_interval_lines=True)
        if c_idx == 0:
            ax1.add_patch(
                Rectangle((602.0, 1410.0), 998.0, 150.0, fill=False, edgecolor="#111827", lw=0.65, ls="--", zorder=7)
            )
            pill = dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.90)
            for iv_key, d_mid in [("S_T", 1322), ("S_C", 1382), ("S_R", 1515), ("S_L", 1705)]:
                ax1.text(
                    675.0,
                    d_mid,
                    IV_TEX[iv_key],
                    fontsize=7.1,
                    fontweight="bold",
                    color="#334155",
                    va="center",
                    ha="left",
                    bbox=pill,
                    zorder=7,
                )
            ax1.text(2330.0, 1250.0, "Aquifer", fontsize=7.0, fontweight="bold", color="#334155", va="center", ha="right", bbox=pill, zorder=7)
            ax1.set_ylabel("Depth, $D$ (m)")
        else:
            ax1.set_yticklabels([])
        ax1.set_xlim(600.0, 2400.0)
        ax1.set_ylim(1850.0, 1200.0)
        ax1.set_xticks([800, 1200, 1600, 2000, 2400])
        ax1.set_xticklabels([])
        style_axis(ax1, grid="", top_ticks=True, right_ticks=True)
        add_panel_caption(ax1, rf"({panel_letters[1][c_idx]}) $\Delta p_w$, {col_lbl}", y_offset=-0.12)

        ax2 = fig.add_subplot(gs[2, c_idx])
        mappable_dtau = ax2.tricontourf(
            st["tri"], np.clip(st["dtau_kpa"], 0.0, 1050.0), levels=DTAU_LEVELS, cmap=dtau_cmap, norm=dtau_norm, zorder=1
        )
        _overlay_structure(ax2, st, show_well_b=True, show_well_labels=False, show_interval_lines=True)
        ax2.set_xlim(600.0, 2400.0)
        ax2.set_ylim(1850.0, 1200.0)
        ax2.set_xticks([800, 1200, 1600, 2000, 2400])
        ax2.set_xlabel(r"Horizontal coordinate, $x$ (m)")
        if c_idx == 0:
            ax2.set_ylabel("Depth, $D$ (m)")
        else:
            ax2.set_yticklabels([])
        style_axis(ax2, grid="", top_ticks=True, right_ticks=True)
        add_panel_caption(ax2, rf"({panel_letters[2][c_idx]}) $\Delta\tau_{{\max}}$, {col_lbl}", y_offset=-0.34)

    cax0 = fig.add_subplot(gs[0, 3])
    cb0 = fig.colorbar(mappable_sn, cax=cax0, ticks=[0.02, 0.15, 0.30, 0.60, 0.85])
    cb0.set_label(r"$\mathrm{CO}_2$ saturation, $S_n$ (-)")

    cax1 = fig.add_subplot(gs[1, 3])
    cb1 = fig.colorbar(mappable_dpw, cax=cax1, ticks=[-1600, -400, -50, 50, 600, 2200])
    cb1.set_label(r"$\Delta p_w$ (kPa)")

    cax2 = fig.add_subplot(gs[2, 3])
    cb2 = fig.colorbar(mappable_dtau, cax=cax2, ticks=[0, 50, 200, 500, 1050])
    cb2.set_label(r"$\Delta\tau_{\max}$ (kPa)")

    return save_all_formats(fig, "fig02_2d_baseline_fields")


# ---------------------------------------------------------------------------
# MAIN FIG. 3: Along-Fault Profiles with Smooth Centerline + Wall Envelope
# ---------------------------------------------------------------------------
def _plot_profile_step(
    ax: plt.Axes,
    sdf: pd.DataFrame,
    col: str,
    color: str,
    sign: float = 1.0,
    ls: str = "-",
    lw: float = 1.25,
) -> None:
    for iv in INTERVALS_ALL:
        idf = sdf[sdf["interval"] == iv].sort_values("depth_m")
        if idf.empty:
            continue
        ax.step(idf["depth_m"], sign * idf[col], where="mid", color=color, ls=ls, lw=lw)


def build_fig03_along_fault_profiles() -> Path:
    prof_b00 = pd.read_csv(ORIG_TBL_ROOT / "Profile_Source_8cp.csv")
    smooth_df = pd.read_csv(REV1_TBL_ROOT / "smooth_fault_centerline_and_wall_envelopes.csv")

    prof_c2 = pd.read_csv(ORIG_TBL_ROOT / "c2_along_fault_profiles_5m.csv")

    selected = ["30d", "1yr", "5yr", "5yr90d"]
    mech_rows = [
        ("dn_comp_kpa", 1.0, r"$\Delta\sigma_n$ (kPa, comp. +)", "#5B6B7C"),
        ("signed_dtau_kpa", 1.0, r"Signed $\Delta\tau$ (kPa)", "#C06C17"),
        ("dmc_kpa", -1.0, r"Margin loss, $L_M$ (kPa)", "#B6403A"),
    ]
    col_letters = ["a", "b", "c", "d"]
    fig, axes = plt.subplots(4, 4, figsize=mm_size(156, 152), sharex=True, layout="constrained")

    for c, cp in enumerate(selected):
        # Row 0: Smooth fault-core centerline Delta pw + B00 cross-core wall envelope
        ax0 = axes[0, c]
        smb = smooth_df[(smooth_df["case"] == "RA_B00_60") & (smooth_df["cp_code"] == cp)].sort_values("depth_m")
        smc = smooth_df[(smooth_df["case"] == "RA_C2_NORELIEF_60") & (smooth_df["cp_code"] == cp)].sort_values("depth_m")
        ax0.fill_between(
            smb["depth_m"],
            np.minimum(smb["dpw_fw_wall_kpa"], smb["dpw_hw_wall_kpa"]),
            np.maximum(smb["dpw_fw_wall_kpa"], smb["dpw_hw_wall_kpa"]),
            color="#2878B5",
            alpha=0.22,
            linewidth=0.0,
            zorder=2,
        )
        ax0.plot(smc["depth_m"], smc["dpw_centerline_kpa"], color="#64748B", ls="--", lw=1.05, zorder=3)
        ax0.plot(smb["depth_m"], smb["dpw_centerline_kpa"], color="#2878B5", ls="-", lw=1.35, zorder=4)
        ax0.axhline(0.0, color="#334155", lw=0.55)
        for depth in (1350, 1450, 1600):
            ax0.axvline(depth, color="#9AA2AA", lw=0.55, ls=":")
        style_axis(ax0, grid="y", top_ticks=True, right_ticks=True)
        ax0.set_xlim(1300, 1800)
        if c == 0:
            ax0.set_ylabel(r"Signed $\Delta p_w$ (kPa)", fontsize=7.4)
            tag_pill = {"boxstyle": "round,pad=0.04", "fc": "white", "ec": "none", "alpha": 0.88}
            for iv_k, dm in [("S_T", 1323), ("S_C", 1400), ("S_R", 1525), ("S_L", 1700)]:
                ax0.text(dm, 2120, IV_TEX[iv_k], ha="center", va="top", fontsize=7.05, color="#334155", bbox=tag_pill, zorder=6)
        ax0.set_ylim(-1650, 2250)
        ax0.set_yticks([-1000, 0, 1000, 2000])
        ax0.tick_params(labelsize=7.1)

        sb = prof_b00[prof_b00["cp_code"] == cp]
        sc = prof_c2[prof_c2["cp_code"] == cp]
        for r_off, (col_name, sgn, ylabel, color) in enumerate(mech_rows, start=1):
            ax = axes[r_off, c]
            if r_off == 3:
                # Positive margin loss L_M = max(0, -dmc)
                sc_plot = sc.copy()
                sb_plot = sb.copy()
                sc_plot[col_name] = np.maximum(-sc_plot["dmc_kpa"], 0.0)
                sb_plot[col_name] = np.maximum(-sb_plot["dmc_kpa"], 0.0)
                _plot_profile_step(ax, sc_plot, col_name, "#64748B", sign=1.0, ls="--", lw=1.0)
                _plot_profile_step(ax, sb_plot, col_name, color, sign=1.0, ls="-", lw=1.35)
            else:
                _plot_profile_step(ax, sc, col_name, "#64748B", sign=sgn, ls="--", lw=1.0)
                _plot_profile_step(ax, sb, col_name, color, sign=sgn, ls="-", lw=1.35)
            ax.axhline(0.0, color="#334155", lw=0.55)
            for depth in (1350, 1450, 1600):
                ax.axvline(depth, color="#9AA2AA", lw=0.55, ls=":")
            style_axis(ax, grid="y", top_ticks=True, right_ticks=True)
            ax.set_xlim(1300, 1800)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=7.4)
            if r_off == 3:
                ax.set_xlabel("Burial depth, $D$ (m)", fontsize=7.4)
                add_panel_caption(ax, f"({col_letters[c]}) {CP_SHORT[cp]}", y_offset=-0.35)
            ax.set_xticks([1350, 1500, 1650, 1800])
            ax.tick_params(labelsize=7.1)

    leg_handles = [
        Line2D([0], [0], color="#1E293B", lw=1.4, ls="-", label="Injection + footwall relief (centerline)"),
        Patch(facecolor="#2878B5", alpha=0.25, edgecolor="none", label="Cross-core wall envelope (hanging/footwall)"),
        Line2D([0], [0], color="#64748B", lw=1.1, ls="--", label="Pure injection control (no relief)"),
    ]
    fig.legend(handles=leg_handles, loc="outside upper center", ncol=3, frameon=False, columnspacing=0.9, fontsize=7.2)
    return save_all_formats(fig, "fig03_along_fault_profiles")


# ---------------------------------------------------------------------------
# MAIN FIG. 4: Hydraulic Redistribution
# ---------------------------------------------------------------------------
def build_fig04_hydraulic_redistribution() -> Path:
    df = pd.read_csv(ORIG_TBL_ROOT / "F03_nominal_hydraulic_response.csv")
    tl = pd.read_csv(ORIG_TBL_ROOT / "F05_nominal_cross_domain_timeline.csv").set_index("cp_code").loc[CP_CODES_8]
    df["cp_code"] = pd.Categorical(df["cp_code"], CP_CODES_8, ordered=True)
    df = df.sort_values(["cp_code", "interval"])
    x = np.arange(len(CP_CODES_8))

    fig, axes = plt.subplots(1, 2, figsize=mm_size(156, 95))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.955, bottom=0.275, wspace=0.27)
    ax = axes[0]
    ax.axhspan(0, PRESSURE_GATE_KPA, color="#F0F2F4", alpha=0.80, zorder=0)
    for iv in INTERVALS_EVAL:
        part = df[df["interval"] == iv]
        ax.plot(
            x,
            part["dpw_pos_mean_kpa"].to_numpy(float),
            marker="o",
            ms=4.2,
            color=INTERVAL_COLORS[iv],
            label=IV_TEX[iv],
        )
    ax.axhline(PRESSURE_GATE_KPA, color="#4F5962", ls="--", lw=0.9, label="50 kPa gate")
    ax.axvline(5.5, color="#9AA2A9", ls=":", lw=0.85)
    ax.set_xticks(x, CP_LABELS_8, rotation=32, ha="right")
    ax.set_ylabel(r"Mean positive overpressure, $\overline{\Delta p_w}^{\,+}$ (kPa)")
    ax.set_ylim(-15, 455)
    leg = ax.legend(frameon=True, facecolor="white", edgecolor="#DCE1E7", framealpha=0.94, ncol=2, loc="upper left")
    leg.set_zorder(6)
    style_axis(ax, grid="y", top_ticks=False, right_ticks=True)
    add_panel_caption(ax, r"(a) Local interval-mean overpressure ($S_{\mathrm{C}}$ peaks)", y_offset=-0.24)
    ax.text(0.5, -0.34, " ", transform=ax.transAxes, fontsize=4.0, clip_on=False)

    ax1 = axes[1]
    bottoms = np.zeros(len(CP_CODES_8))
    for iv in INTERVALS_EVAL:
        part = df[df["interval"] == iv]
        vals = part["dpw_pos_frac3_pct"].to_numpy(float) / 100.0
        ax1.bar(x, vals, bottom=bottoms, width=0.66, color=INTERVAL_COLORS[iv], edgecolor="white", linewidth=0.35, label=IV_TEX[iv])
        bottoms += vals

    for idx, cp in enumerate(CP_CODES_8):
        asg = _tex_iv_label(str(tl.loc[cp, "hydraulic_3int"]))
        y_lbl = 0.04 if bottoms[idx] < 0.01 else 1.03
        ax1.text(
            idx,
            y_lbl,
            asg,
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#2B343B",
            bbox={"boxstyle": "round,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.92},
            zorder=5,
        )
    ax1.axvline(5.5, color="#9AA2A9", ls=":", lw=0.85)
    ax1.set_ylim(0, 1.19)
    ax1.set_xticks(x, CP_LABELS_8, rotation=32, ha="right")
    ax1.set_ylabel(r"Length-integrated $\Delta p_w^+$ share")
    style_axis(ax1, grid="y", top_ticks=False, right_ticks=True)
    add_panel_caption(ax1, "(b) Integrated share and 50 kPa gate assignment", y_offset=-0.24)
    ax1.text(0.5, -0.34, " ", transform=ax1.transAxes, fontsize=4.0, clip_on=False)

    return save_all_formats(fig, "fig04_hydraulic_redistribution")


# ---------------------------------------------------------------------------
# MAIN FIG. 5: Mechanical Partitioning
# ---------------------------------------------------------------------------
def build_fig05_mechanical_partitioning() -> Path:
    df = pd.read_csv(ORIG_TBL_ROOT / "Nominal_Mechanical_Response.csv")
    tl = pd.read_csv(ORIG_TBL_ROOT / "F05_nominal_cross_domain_timeline.csv").set_index("cp_code").loc[CP_CODES_8]
    df["cp_code"] = pd.Categorical(df["cp_code"], CP_CODES_8, ordered=True)
    df = df.sort_values(["cp_code", "interval"])

    fig = plt.figure(figsize=mm_size(156, 130), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.96], hspace=0.25)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])
    x = np.arange(len(CP_CODES_8))

    ax_a.axhspan(0, PRESSURE_GATE_KPA, color="#F0F2F4", alpha=0.80, zorder=0)
    for iv in INTERVALS_EVAL:
        part = df[df["interval"] == iv]
        ax_a.plot(
            x,
            part["abs_dtau_mean_kpa"].to_numpy(float),
            marker="o",
            ms=4.0,
            color=INTERVAL_COLORS[iv],
            label=IV_TEX[iv],
        )
    ax_a.axhline(PRESSURE_GATE_KPA, color="#4F5962", ls="--", lw=0.9, label="50 kPa gate")
    ax_a.set_ylim(0, 530)
    ax_a.set_ylabel(r"Mean shear magnitude, $\overline{|\Delta\tau|}$ (kPa)")
    leg_a = ax_a.legend(frameon=True, facecolor="white", edgecolor="#DCE1E7", framealpha=0.94, ncol=2, loc="upper left")
    leg_a.set_zorder(6)

    bottoms = np.zeros(len(CP_CODES_8))
    for iv in INTERVALS_EVAL:
        part = df[df["interval"] == iv]
        vals = part["abs_dtau_frac3_pct"].to_numpy(float) / 100.0
        ax_b.bar(x, vals, bottom=bottoms, width=0.66, color=INTERVAL_COLORS[iv], edgecolor="white", linewidth=0.35)
        bottoms += vals
    for idx, cp in enumerate(CP_CODES_8):
        lbl = _tex_iv_label(str(tl.loc[cp, "shear_3int"]))
        ax_b.text(
            idx,
            1.03,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#2B343B",
            bbox={"boxstyle": "round,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.92},
            zorder=5,
        )
    ax_b.set_ylim(0, 1.19)
    ax_b.set_ylabel(r"Length-integrated $|\Delta\tau|$ share")

    ax_c.axhspan(0, PRESSURE_GATE_KPA, color="#F0F2F4", alpha=0.80, zorder=0)
    for iv in INTERVALS_ALL:
        part = df[df["interval"] == iv]
        ax_c.plot(
            x,
            part["ml_loss_mean_kpa"].to_numpy(float),
            marker="s" if iv != "S_L" else "^",
            ms=4.0,
            ls="-" if iv != "S_L" else "--",
            color=INTERVAL_COLORS[iv],
            label=f"{IV_TEX[iv]} (control)" if iv == "S_L" else IV_TEX[iv],
        )
    ax_c.axhline(PRESSURE_GATE_KPA, color="#4F5962", ls="--", lw=0.9, label="50 kPa gate")
    sr_5yr = float(df[(df["cp_code"] == "5yr") & (df["interval"] == "S_R")]["ml_loss_mean_kpa"].iloc[0])
    ax_c.annotate(
        rf"$S_{{\mathrm{{R}}}} = {sr_5yr:.1f}$ kPa at 5 yr" + "\n(vs. 591.2 kPa under pure injection)",
        xy=(5, sr_5yr),
        xytext=(1.80, 54.0),
        arrowprops={"arrowstyle": "->", "color": "#38444D", "lw": 0.85},
        fontsize=7.3,
        fontweight="bold",
        color="#2B343B",
        bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.92},
        zorder=5,
    )
    ax_c.set_ylim(-4, 98)
    ax_c.set_ylabel(r"Mohr–Coulomb margin loss, $\overline{L_M}$ (kPa)")
    leg_c = ax_c.legend(frameon=True, facecolor="white", edgecolor="#DCE1E7", framealpha=0.94, ncol=5, loc="upper left")
    leg_c.set_zorder(6)

    for ax in (ax_a, ax_b, ax_c):
        ax.set_xticks(x, CP_LABELS_8, rotation=30 if ax is not ax_c else 0, ha="right" if ax is not ax_c else "center")
        ax.axvline(5.5, color="#9AA2A9", ls=":", lw=0.85)
        style_axis(ax, grid="y", top_ticks=False, right_ticks=True)

    add_panel_caption(ax_a, r"(a) Local shear intensity ($S_{\mathrm{C}}$ crosses above $S_{\mathrm{R}}$ at 3 yr)", y_offset=-0.25)
    add_panel_caption(ax_b, "(b) Reservoir-anchored integrated shear share", y_offset=-0.25)
    add_panel_caption(ax_c, "(c) Stability-margin loss clamped by footwall pressure relief", y_offset=-0.19)

    return save_all_formats(fig, "fig05_mechanical_partitioning")


# ---------------------------------------------------------------------------
# MAIN FIG. 6: Consolidated Baseline Timeline & Cross-Scenario Synthesis
# ---------------------------------------------------------------------------
def build_fig06_timeline_and_scenarios() -> Path:
    iv_df = pd.read_csv(ORIG_TBL_ROOT / "routeA_all_interval_metrics.csv")
    tl_df = pd.read_csv(ORIG_TBL_ROOT / "F05_nominal_cross_domain_timeline.csv").set_index("cp_code").loc[CP_CODES_8]
    audit = pd.read_csv(ORIG_TBL_ROOT / "m0_m4_cross_scenario_audit.csv")
    b00_iv = iv_df[(iv_df["case"] == "RA_B00_60") & (iv_df["interval"].isin(INTERVALS_EVAL))]

    fig = plt.figure(figsize=mm_size(156, 135))
    grid = fig.add_gridspec(
        2,
        3,
        left=0.185,
        right=0.980,
        top=0.965,
        bottom=0.178,
        height_ratios=[1.06, 1.15],
        hspace=0.36,
        wspace=0.09,
    )

    # Panel (a): 8-checkpoint 5-lane timeline
    ax_top = fig.add_subplot(grid[0, :])
    ax_top.set_xlim(-0.08, 8.08)
    ax_top.set_ylim(-0.14, 5.14)
    lanes = [
        (r"Peak local $\overline{\Delta p_w}^{\,+}$", "local_p", 4.08),
        (r"Integrated $\Delta p_w^+$ share", "share_p", 3.08),
        (r"Peak local $\overline{|\Delta\tau|}$", "local_t", 2.08),
        (r"Integrated $|\Delta\tau|$ share", "share_t", 1.08),
        ("Target-window state", "state", 0.08),
    ]
    for _, mode, y in lanes:
        for idx, cp in enumerate(CP_CODES_8):
            sub = b00_iv[b00_iv["cp_code"] == cp].set_index("interval")
            tlr = tl_df.loc[cp]
            if mode == "local_p":
                pvals = {k: float(sub.loc[k, "dpw_pos_mean_kpa"]) for k in INTERVALS_EVAL}
                top_k = max(pvals, key=pvals.get)
                if pvals[top_k] <= 0.01:
                    face, lbl, tc = "#E5E8EB", "0 kPa", "#25313A"
                elif pvals[top_k] < 50.0:
                    face, lbl, tc = "#93C5FD", f"{IV_TEX[top_k]} ({pvals[top_k]:.0f})", "#1E293B"
                else:
                    face, lbl, tc = INTERVAL_COLORS[top_k], f"{IV_TEX[top_k]} ({pvals[top_k]:.0f})", "white"
            elif mode == "share_p":
                raw = str(tlr["hydraulic_3int"])
                face = INTERVAL_COLORS.get(raw.replace("-dominated", ""), INTERVAL_COLORS.get(raw, "#E5E8EB"))
                lbl = _tex_iv_label(raw)
                tc = "#25313A" if raw in {"Below threshold", "Tied (<5 pp lead)"} else "white"
            elif mode == "local_t":
                tvals = {k: float(sub.loc[k, "abs_dtau_mean_kpa"]) for k in INTERVALS_EVAL}
                top_k = max(tvals, key=tvals.get)
                face, lbl, tc = INTERVAL_COLORS[top_k], f"{IV_TEX[top_k]} ({tvals[top_k]:.0f})", "white"
            elif mode == "share_t":
                raw = str(tlr["shear_3int"])
                k = raw.replace("-dominated", "")
                face, lbl, tc = INTERVAL_COLORS[k], IV_TEX[k], "white"
            else:
                st = str(tlr["cross_domain_state"])
                face = STATE_COLORS[st]
                lbl = STATE_SHORT[st].replace("\n", " ")
                tc = "#25313A" if st in {"Unresolved tie", "Below threshold"} else "white"

            ax_top.add_patch(Rectangle((idx + 0.04, y), 0.92, 0.80, facecolor=face, edgecolor="white", linewidth=0.8))
            ax_top.text(idx + 0.50, y + 0.40, lbl, ha="center", va="center", fontsize=7.0, fontweight="bold", color=tc)

    ax_top.axvline(6.0, color="#475569", lw=0.95, ls=":")
    ax_top.set_xticks([idx + 0.5 for idx in range(len(CP_LABELS_8))], CP_LABELS_8)
    ax_top.set_yticks([y + 0.40 for _, _, y in lanes], [lbl for lbl, _, _ in lanes])
    style_axis(ax_top, grid="", top_ticks=False, right_ticks=False)
    ax_top.tick_params(length=0, pad=3.5)
    add_panel_caption(
        ax_top,
        r"(a) Eight-checkpoint baseline synthesis (kPa in parentheses; light blue at 1 yr = 29 kPa sub-gate $S_{\mathrm{C}}$ peak)",
        y_offset=-0.16,
    )

    # Bottom row: 1 x 3 cross-scenario matrices
    cases = [
        ("RA_B00_60", "Relief baseline"),
        ("RA_C2_NORELIEF_60", "Pure injection"),
        ("RA_M1_LOWRATE", r"$0.5\times$ inj. rate"),
        ("RA_M2_HIGHRATE", r"$2.0\times$ inj. rate"),
        ("RA_M3_LOWKFC", r"Low $k_{\mathrm{fc}}$ ($10^{-18}$)"),
        ("RA_M4_HIGHKFC", r"High $k_{\mathrm{fc}}$ ($10^{-16}$)"),
    ]
    cps = ["30d", "1yr", "5yr"]
    panels_bot = [
        (0, "hydraulic_3int", r"(b) $\Delta p_w^+$ share leader", True),
        (1, "shear_3int", r"(c) $|\Delta\tau|$ share leader", False),
        (2, "cross_domain_state", "(d) Target-window state", False),
    ]
    for col_i, col_name, cap, show_y in panels_bot:
        ax = fig.add_subplot(grid[1, col_i])
        is_state = col_name == "cross_domain_state"
        for y_idx, (cid, _) in enumerate(cases):
            for x_idx, cp in enumerate(cps):
                row = audit[(audit["case"] == cid) & (audit["cp_code"] == cp)].iloc[0]
                raw = str(row[col_name])
                if is_state:
                    face = STATE_COLORS[raw]
                    lbl = STATE_SHORT[raw]
                    tc = "#1F2933" if raw in {"Unresolved tie", "Below threshold"} else "white"
                else:
                    k = raw.replace("-dominated", "")
                    face = INTERVAL_COLORS.get(k, INTERVAL_COLORS.get(raw, "#E5E8EB"))
                    lbl = _tex_iv_label(raw)
                    tc = "#1F2933" if raw in {"Below threshold", "Tied (<5 pp lead)"} else "white"
                ax.add_patch(Rectangle((x_idx - 0.46, y_idx - 0.40), 0.92, 0.80, facecolor=face, edgecolor="white", lw=0.65))
                ax.text(x_idx, y_idx, lbl, ha="center", va="center", fontsize=7.0, fontweight="bold", color=tc)
        ax.set_xlim(-0.56, len(cps) - 0.44)
        ax.set_ylim(len(cases) - 0.38, -0.62)
        ax.set_xticks(range(len(cps)), [CP_SHORT[c] for c in cps])
        if show_y:
            ax.set_yticks(range(len(cases)), [lbl for _, lbl in cases])
        else:
            ax.set_yticks(range(len(cases)), [""] * len(cases))
        style_axis(ax, grid="", top_ticks=False, right_ticks=False)
        ax.tick_params(length=0, pad=3.5)
        add_panel_caption(ax, cap, y_offset=-0.16)

    legend_handles = [
        Patch(facecolor=INTERVAL_COLORS["S_R"], label=r"$S_{\mathrm{R}}$"),
        Patch(facecolor=INTERVAL_COLORS["S_C"], label=r"$S_{\mathrm{C}}$"),
        Patch(facecolor=INTERVAL_COLORS["Tied (<5 pp lead)"], label="Tied (<5 pp)"),
        Patch(facecolor=INTERVAL_COLORS["Below threshold"], label="< 50 kPa"),
        Patch(facecolor=STATE_COLORS["Co-located"], label="Co-located"),
        Patch(facecolor=STATE_COLORS["Hydraulically & mechanically partitioned"], label="Partitioned"),
        Patch(facecolor=STATE_COLORS["Hydraulic inactive (mechanical only)"], label="Shear only"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.040),
        ncol=7,
        frameon=False,
        handletextpad=0.30,
        columnspacing=0.65,
        fontsize=7.05,
    )
    fig.text(0.52, 0.004, " ", fontsize=4.0)
    return save_all_formats(fig, "fig06_timeline_and_scenarios", pad_inches=0.22)


# ---------------------------------------------------------------------------
# MAIN FIG. 7: Three-Dip Comparison (45, 60, 75 deg) -- Fixed Panel (c) Margin
# ---------------------------------------------------------------------------
def build_fig07_three_dip_comparison() -> Path:
    metrics = pd.read_csv(ORIG_TBL_ROOT / "three_dip_interval_metrics.csv")
    timeline = pd.read_csv(ORIG_TBL_ROOT / "three_dip_timeline.csv")

    cps = ["30d", "1yr", "5yr", "5yr90d"]
    cp_lbls = [CP_SHORT[c] for c in cps]
    cases = ["RA_G01_45", "RA_B00_60", "RA_G02_75"]
    case_titles = {"RA_G01_45": r"$45^{\circ}$ dip", "RA_B00_60": r"$60^{\circ}$ dip", "RA_G02_75": r"$75^{\circ}$ dip"}
    case_colors = {"RA_G01_45": "#2F78B7", "RA_B00_60": "#D88B2B", "RA_G02_75": "#5C8F70"}

    fig = plt.figure(figsize=mm_size(156, 138), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.02], hspace=0.25, wspace=0.14)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    x = np.arange(len(cps))
    w = 0.25

    ax_a.axhspan(0, 50.0, color="#F0F2F4", alpha=0.80, zorder=0)
    for idx, cid in enumerate(cases):
        vals = [
            float(timeline[(timeline["case"] == cid) & (timeline["cp_code"] == cp)]["max_target_dpw_pos_kpa"].iloc[0])
            for cp in cps
        ]
        ax_a.bar(x + (idx - 1) * w, vals, width=w * 0.92, color=case_colors[cid], label=case_titles[cid], zorder=3)
    ax_a.axhline(50.0, color="#374151", ls="--", lw=0.9, label="50 kPa gate")
    ax_a.set_xticks(x, cp_lbls)
    ax_a.set_ylim(0, 575)
    ax_a.set_ylabel(r"Max target $\overline{\Delta p_w}^{\,+}$ (kPa)")
    leg_a = ax_a.legend(frameon=True, facecolor="white", edgecolor="#DCE1E7", framealpha=0.94, ncol=2, loc="upper left")
    leg_a.set_zorder(6)
    style_axis(ax_a, grid="y", top_ticks=False, right_ticks=True)
    add_panel_caption(ax_a, "(a) Peak target interval-mean overpressure", y_offset=-0.20)

    dip_pts = [45, 60, 75]
    for iv, ls, marker, lbl, col in [
        ("S_R", "-", "o", r"$S_{\mathrm{R}}$ (1 yr)", "#D88B2B"),
        ("S_C", "--", "s", r"$S_{\mathrm{C}}$ (1 yr)", "#2F78B7"),
        ("S_R", "-", "^", r"$S_{\mathrm{R}}$ (5 yr)", "#9F332F"),
        ("S_C", "--", "d", r"$S_{\mathrm{C}}$ (5 yr)", "#1E3A8A"),
    ]:
        cp_t = "1yr" if "1 yr" in lbl else "5yr"
        y_vals = [
            float(metrics[(metrics["case"] == cid) & (metrics["cp_code"] == cp_t) & (metrics["interval"] == iv)]["abs_dtau_mean_kpa"].iloc[0])
            for cid in cases
        ]
        ax_b.plot(dip_pts, y_vals, ls=ls, marker=marker, ms=4.5, lw=1.55, color=col, label=lbl)
    ax_b.set_xticks(dip_pts, [r"$45^{\circ}$", r"$60^{\circ}$", r"$75^{\circ}$"])
    ax_b.set_xlim(41, 79)
    ax_b.set_ylim(115, 545)
    ax_b.set_ylabel(r"Interval-mean $\overline{|\Delta\tau|}$ (kPa)")
    leg_b = ax_b.legend(
        frameon=True, facecolor="white", edgecolor="#DCE1E7", framealpha=0.94, ncol=2, loc="upper left", columnspacing=0.85, handletextpad=0.35
    )
    leg_b.set_zorder(6)
    style_axis(ax_b, grid="y", top_ticks=False, right_ticks=True)
    add_panel_caption(ax_b, r"(b) Dip-driven $S_{\mathrm{C}} > S_{\mathrm{R}}$ local shear crossover", y_offset=-0.20)

    for r_idx, cid in enumerate(cases):
        for c_idx, cp in enumerate(cps):
            st = str(timeline[(timeline["case"] == cid) & (timeline["cp_code"] == cp)]["cross_domain_state"].iloc[0])
            face = STATE_COLORS[st]
            tc = "#1F2933" if st in {"Unresolved tie", "Below threshold"} else "white"
            ax_c.add_patch(Rectangle((c_idx - 0.46, r_idx - 0.37), 0.92, 0.74, facecolor=face, edgecolor="white", lw=0.7))
            ax_c.text(c_idx, r_idx, STATE_SHORT[st], ha="center", va="center", fontsize=7.1, fontweight="bold", color=tc)
    ax_c.set_xlim(-0.5, len(cps) - 0.5)
    ax_c.set_ylim(len(cases) - 0.5, -0.5)
    ax_c.set_xticks(range(len(cps)), cp_lbls)
    ax_c.set_yticks(range(len(cases)), [case_titles[c] for c in cases])
    style_axis(ax_c, grid="", top_ticks=False, right_ticks=False)
    ax_c.tick_params(length=0, pad=4)
    add_panel_caption(ax_c, r"(c) Target-window state ($S_{\mathrm{R}}, S_{\mathrm{C}}, S_{\mathrm{T}}$)", y_offset=-0.20)

    for r_idx, cid in enumerate(cases):
        for c_idx, cp in enumerate(cps):
            row = timeline[(timeline["case"] == cid) & (timeline["cp_code"] == cp)].iloc[0]
            st4 = str(row["shear_4int"])
            lead4 = float(row["shear_4int_lead_pp"])
            k = st4.replace("-dominated", "")
            face = INTERVAL_COLORS.get(k, INTERVAL_COLORS.get(st4, "#B8BDC6"))
            tc = "#1F2933" if st4 == "Tied (<5 pp lead)" else "white"
            lbl = f"{_tex_iv_label(st4)}\n(+{lead4:.1f} pp)"
            ax_d.add_patch(Rectangle((c_idx - 0.46, r_idx - 0.37), 0.92, 0.74, facecolor=face, edgecolor="white", lw=0.7))
            ax_d.text(c_idx, r_idx, lbl, ha="center", va="center", fontsize=7.1, fontweight="bold", color=tc)
    ax_d.set_xlim(-0.5, len(cps) - 0.5)
    ax_d.set_ylim(len(cases) - 0.5, -0.5)
    ax_d.set_xticks(range(len(cps)), cp_lbls)
    ax_d.set_yticks(range(len(cases)), [case_titles[c] for c in cases])
    style_axis(ax_d, grid="", top_ticks=False, right_ticks=False)
    ax_d.tick_params(length=0, pad=4)
    add_panel_caption(ax_d, r"(d) Four-interval full-fault shear lead (with $S_{\mathrm{L}}$)", y_offset=-0.20)

    return save_all_formats(fig, "fig07_three_dip_comparison")


# ---------------------------------------------------------------------------
# MAIN FIG. 8: 2D Three-Dip Fields at 5 yr
# ---------------------------------------------------------------------------
def build_fig08_2d_three_dip_fields(dip_states: list[tuple[str, dict[str, Any]]]) -> Path:
    fig = plt.figure(figsize=mm_size(156, 112), layout="constrained")
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 1.0, 0.055], wspace=0.07, hspace=0.25)

    dpw_cmap = ListedColormap(DPW_COLORS)
    dpw_norm = BoundaryNorm(DPW_LEVELS, dpw_cmap.N)
    dtau_cmap = ListedColormap(DTAU_COLORS)
    dtau_norm = BoundaryNorm(DTAU_LEVELS, dtau_cmap.N)

    panel_letters = [["a", "b", "c"], ["d", "e", "f"]]
    mappable_dpw = mappable_dtau = None

    for c_idx, (title_lbl, st) in enumerate(dip_states):
        ax0 = fig.add_subplot(gs[0, c_idx])
        mappable_dpw = ax0.tricontourf(
            st["tri"], np.clip(st["dpw_kpa"], -1599.0, 2199.0), levels=DPW_LEVELS, cmap=dpw_cmap, norm=dpw_norm, zorder=1
        )
        _overlay_structure(ax0, st, show_well_b=True, show_well_labels=(c_idx == 0), show_interval_lines=True)
        ax0.set_xlim(600.0, 2400.0)
        ax0.set_ylim(1850.0, 1200.0)
        ax0.set_xticks([800, 1200, 1600, 2000, 2400])
        ax0.set_xticklabels([])
        if c_idx == 0:
            ax0.set_ylabel("Depth, $D$ (m)")
            pill = dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.90)
            for iv_k, d_mid in [("S_T", 1322), ("S_C", 1400), ("S_R", 1515), ("S_L", 1705)]:
                ax0.text(675.0, d_mid, IV_TEX[iv_k], fontsize=7.1, fontweight="bold", color="#334155", va="center", ha="left", bbox=pill, zorder=7)
            ax0.text(2330.0, 1250.0, "Aquifer", fontsize=7.0, fontweight="bold", color="#334155", va="center", ha="right", bbox=pill, zorder=7)
        else:
            ax0.set_yticklabels([])
        style_axis(ax0, grid="", top_ticks=True, right_ticks=True)
        add_panel_caption(ax0, rf"({panel_letters[0][c_idx]}) $\Delta p_w$, {title_lbl}", y_offset=-0.11)

        ax1 = fig.add_subplot(gs[1, c_idx])
        mappable_dtau = ax1.tricontourf(
            st["tri"], np.clip(st["dtau_kpa"], 0.0, 1050.0), levels=DTAU_LEVELS, cmap=dtau_cmap, norm=dtau_norm, zorder=1
        )
        _overlay_structure(ax1, st, show_well_b=True, show_well_labels=False, show_interval_lines=True)
        ax1.set_xlim(600.0, 2400.0)
        ax1.set_ylim(1850.0, 1200.0)
        ax1.set_xticks([800, 1200, 1600, 2000, 2400])
        ax1.set_xlabel(r"Horizontal coordinate, $x$ (m)")
        if c_idx == 0:
            ax1.set_ylabel("Depth, $D$ (m)")
        else:
            ax1.set_yticklabels([])
        style_axis(ax1, grid="", top_ticks=True, right_ticks=True)
        add_panel_caption(ax1, rf"({panel_letters[1][c_idx]}) $\Delta\tau_{{\max}}$, {title_lbl}", y_offset=-0.30)

    cax0 = fig.add_subplot(gs[0, 3])
    cb0 = fig.colorbar(mappable_dpw, cax=cax0, ticks=[-1600, -400, -50, 50, 600, 2200])
    cb0.set_label(r"$\Delta p_w$ (kPa)")

    cax1 = fig.add_subplot(gs[1, 3])
    cb1 = fig.colorbar(mappable_dtau, cax=cax1, ticks=[0, 50, 200, 500, 1050])
    cb1.set_label(r"$\Delta\tau_{\max}$ (kPa)")

    return save_all_formats(fig, "fig08_2d_three_dip_fields")


# ---------------------------------------------------------------------------
# MAIN FIG. 9: Four-Fold Mesh Independence (Transparent Fine Mesh + Smooth dpw)
# ---------------------------------------------------------------------------
def _draw_zoomed_mesh(
    ax: plt.Axes,
    tri: Triangulation,
    x_lim: tuple[float, float],
    d_lim: tuple[float, float],
    lw: float,
    alpha: float,
) -> None:
    x = tri.x
    y = tri.y
    tris = tri.triangles
    x_lo, x_hi = x_lim[0] - 60.0, x_lim[1] + 60.0
    d_lo, d_hi = min(d_lim) - 60.0, max(d_lim) + 60.0
    tx = x[tris]
    td = y[tris]
    in_box = (
        (tx.max(axis=1) >= x_lo)
        & (tx.min(axis=1) <= x_hi)
        & (td.max(axis=1) >= d_lo)
        & (td.min(axis=1) <= d_hi)
    )
    sub = tris[in_box]
    if len(sub) == 0:
        return
    edges = np.vstack([np.sort(sub[:, [0, 1]], axis=1), np.sort(sub[:, [1, 2]], axis=1), np.sort(sub[:, [2, 0]], axis=1)])
    edges = np.unique(edges, axis=0)
    segs = np.stack(
        [
            np.column_stack([x[edges[:, 0]], y[edges[:, 0]]]),
            np.column_stack([x[edges[:, 1]], y[edges[:, 1]]]),
        ],
        axis=1,
    )
    ax.add_collection(LineCollection(segs, colors="#1E293B", linewidths=lw, alpha=alpha, zorder=2))


def build_fig09_mesh_independence(b00_5yr: dict[str, Any], fine_5yr: dict[str, Any]) -> Path:
    prof_c = pd.read_csv(ORIG_TBL_ROOT / "Profile_Source_8cp.csv")
    prof_f = pd.read_csv(ORIG_TBL_ROOT / "b00_fine_along_fault_profiles_5m.csv")
    smooth_df = pd.read_csv(REV1_TBL_ROOT / "smooth_fault_centerline_and_wall_envelopes.csv")
    tl_df = pd.read_csv(ORIG_TBL_ROOT / "routeA_all_timeline.csv")

    xc_5 = float(tl_df[(tl_df["case"] == "RA_B00_60") & (tl_df["cp_code"] == "5yr")]["plume_xmax_sn002_m"].iloc[0])
    xf_5 = float(tl_df[(tl_df["case"] == "RA_B00_FINE") & (tl_df["cp_code"] == "5yr")]["plume_xmax_sn002_m"].iloc[0])

    fig = plt.figure(figsize=mm_size(156, 138), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.048], height_ratios=[0.95, 1.08], wspace=0.08, hspace=0.28)

    sn_cmap = ListedColormap(SN_COLORS)
    sn_norm = BoundaryNorm(SN_LEVELS, sn_cmap.N)
    pill = dict(boxstyle="round,pad=0.09", fc="white", ec="none", alpha=0.92)

    plume_panels = [
        (0, b00_5yr, xc_5, rf"(a) Nominal mesh (17,160 elem; $x_{{\max}} = {xc_5:.0f}$ m)", False),
        (1, fine_5yr, xf_5, rf"(b) $4\times$ fine mesh (70,846 elem; 4 m corridor; $x_{{\max}} = {xf_5:.0f}$ m)", True),
    ]
    mappable_sn = None
    for col, st, x_max, cap, is_fine in plume_panels:
        ax = fig.add_subplot(gs[0, col])
        ax.add_collection(PolyCollection(st["seal_verts"], facecolors="#EBF1F6", edgecolors="none", zorder=0))
        mappable_sn = ax.tricontourf(
            st["tri_sn"], np.clip(st["sn"], 0.0, 0.849), levels=SN_LEVELS, cmap=sn_cmap, norm=sn_norm, zorder=1
        )
        _draw_zoomed_mesh(
            ax,
            st["tri"],
            (550.0, 1600.0),
            (1410.0, 1560.0),
            lw=0.24 if not is_fine else 0.10,
            alpha=0.34 if not is_fine else 0.11,
        )
        _overlay_structure(ax, st, show_well_b=False, show_well_labels=False, show_interval_lines=False)
        ax.axvline(x_max, color="#7F1D1D", lw=0.9, ls="--", zorder=6)
        ax.text(
            572.0,
            1425.0,
            r"Upper caprock seal ($S_n = 0$)",
            ha="left",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color="#334155",
            bbox=pill,
            zorder=7,
        )
        if not is_fine:
            wa_x, wa_d = st["well_a"]
            ax.annotate(
                "Well A",
                xy=(wa_x, wa_d),
                xytext=(wa_x - 105.0, 1536.0),
                fontsize=7.0,
                fontweight="bold",
                color="#7F1D1D",
                ha="right",
                va="center",
                bbox=pill,
                arrowprops={"arrowstyle": "->", "color": "#7F1D1D", "lw": 0.7},
                zorder=7,
            )
            ax.text(
                x_max + 18.0,
                1490.0,
                r"$x_{\max}$" + f"\n{x_max:.0f} m",
                ha="left",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color="#7F1D1D",
                bbox=pill,
                zorder=7,
            )
            ax.set_ylabel("Depth, $D$ (m) [5 yr plume]")
            ax.text(605.0, 1498.0, "~35 m coarse\ntriangles", ha="left", va="center", fontsize=7.0, fontweight="bold", color="#334155", bbox=pill, zorder=7)
            ax.text(1475.0, 1528.0, "Fault\ncore", fontsize=7.0, fontweight="bold", color="#111827", ha="right", va="center", bbox=pill, zorder=7)
        else:
            ax.text(
                x_max - 22.0,
                1494.0,
                r"$x_{\max}$" + f"\n{x_max:.0f} m",
                ha="right",
                va="center",
                fontsize=7.0,
                fontweight="bold",
                color="#7F1D1D",
                bbox=pill,
                zorder=7,
            )
            ax.set_yticklabels([])
            ax.text(605.0, 1498.0, "4 m corridor\n(sharp override)", ha="left", va="center", fontsize=7.0, fontweight="bold", color="#1E3A8A", bbox=pill, zorder=7)
            ax.text(1255.0, 1554.0, r"Fault core $S_n = 0$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#334155", bbox=pill, zorder=7)
        ax.set_xlim(550.0, 1600.0)
        ax.set_ylim(1560.0, 1410.0)
        ax.set_yticks([1420, 1450, 1500, 1550])
        ax.set_xticks([600, 900, 1200, 1500])
        ax.set_xlabel(r"Horizontal coordinate, $x$ (m)")
        style_axis(ax, grid="", top_ticks=True, right_ticks=True)
        add_panel_caption(ax, cap, y_offset=-0.27)

    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(mappable_sn, cax=cax, ticks=[0.02, 0.15, 0.30, 0.60, 0.85])
    cb.set_label(r"$\mathrm{CO}_2$ saturation, $S_n$ (-)")

    ax_p = fig.add_subplot(gs[1, 0])
    ax_t = fig.add_subplot(gs[1, 1])

    # Panel (c): Smooth centerline Delta pw + subtle 5 yr cross-core envelope
    sm_c5 = smooth_df[(smooth_df["case"] == "RA_B00_60") & (smooth_df["cp_code"] == "5yr")].sort_values("depth_m")
    sm_f5 = smooth_df[(smooth_df["case"] == "RA_B00_FINE") & (smooth_df["cp_code"] == "5yr")].sort_values("depth_m")
    ax_p.fill_between(
        sm_f5["depth_m"],
        np.minimum(sm_f5["dpw_fw_wall_kpa"], sm_f5["dpw_hw_wall_kpa"]),
        np.maximum(sm_f5["dpw_fw_wall_kpa"], sm_f5["dpw_hw_wall_kpa"]),
        color="#7F1D1D",
        alpha=0.12,
        linewidth=0.0,
        zorder=1,
    )
    p_styles = [
        ("1yr", "RA_B00_60", prof_c, "#2F78B7", "-", "1 yr: nominal (17,160 elem)", 1.35),
        ("1yr", "RA_B00_FINE", prof_f, "#60A5FA", "--", r"1 yr: $4\times$ fine (70,846 elem)", 1.45),
        ("5yr", "RA_B00_60", prof_c, "#D88B2B", "-", "5 yr: nominal (17,160 elem)", 1.35),
        ("5yr", "RA_B00_FINE", prof_f, "#7F1D1D", "--", r"5 yr: $4\times$ fine (70,846 elem)", 1.45),
    ]
    for cp_k, case_k, t_src, col_hex, ls, lbl, lw in p_styles:
        sm_sub = smooth_df[(smooth_df["case"] == case_k) & (smooth_df["cp_code"] == cp_k)].sort_values("depth_m")
        ax_p.plot(sm_sub["depth_m"], sm_sub["dpw_centerline_kpa"], ls=ls, color=col_hex, lw=lw, label=lbl, zorder=4 if ls == "--" else 3)
        sub_t = t_src[t_src["cp_code"] == cp_k].sort_values("depth_m")
        ax_t.plot(sub_t["depth_m"], sub_t["signed_dtau_kpa"], ls=ls, color=col_hex, lw=lw, label=lbl, zorder=4 if ls == "--" else 3)

    for ax, y_lbl, ylim, y_int in [
        (ax_p, r"Centerline $\Delta p_w$ (kPa)", (-1600, 1450), 1350),
        (ax_t, r"Along-fault signed $\Delta\tau$ (kPa)", (-860, 780), 705),
    ]:
        ax.axhline(0.0, color="#64748B", lw=0.6)
        if ax is ax_p:
            ax.axhline(50.0, color="#1E293B", lw=0.75, ls=":")
        for d_line in (1350.0, 1450.0, 1600.0):
            ax.axvline(d_line, color="#94A3B8", lw=0.65, ls=":")
        tag_pill = {"boxstyle": "round,pad=0.05", "fc": "white", "ec": "none", "alpha": 0.92}
        for iv_k, d_mid in [("S_T", 1320), ("S_C", 1402), ("S_R", 1525), ("S_L", 1700)]:
            ax.text(d_mid, y_int, IV_TEX[iv_k], ha="center", va="top", fontsize=7.0, fontweight="bold", color="#334155", bbox=tag_pill, zorder=6)
        ax.set_xlim(1285, 1805)
        ax.set_ylim(*ylim)
        ax.set_xticks([1350, 1500, 1650, 1800])
        ax.set_xlabel("Burial depth along fault, $D$ (m)")
        ax.set_ylabel(y_lbl)
        style_axis(ax, grid="y", top_ticks=True, right_ticks=True)

    add_panel_caption(ax_p, r"(c) Centerline $\Delta p_w$ ($S_{\mathrm{C}}$ peaks on both meshes)", y_offset=-0.24)
    add_panel_caption(ax_t, r"(d) Along-fault $\Delta\tau$ (0.22%–2.57% $|\Delta\tau|$ change)", y_offset=-0.24)

    handles_p, labels_p = ax_p.get_legend_handles_labels()
    handles_p.append(Patch(facecolor="#7F1D1D", alpha=0.16, edgecolor="none", label="5 yr fine cross-core envelope"))
    labels_p.append("5 yr fine cross-core envelope")
    fig.legend(handles_p, labels_p, loc="outside lower center", ncol=3, frameon=False, columnspacing=0.95, handlelength=2.0, fontsize=7.15)

    return save_all_formats(fig, "fig09_mesh_independence", pad_inches=0.22)


# ---------------------------------------------------------------------------
# MAIN FIG. 10: High-Leverage Physics Controls (V01 Viscosity, K0=1.50, Contact)
# ---------------------------------------------------------------------------
def build_fig10_physics_controls(v01_b00_5yr: dict[str, Any]) -> Path:
    v01_iv = pd.read_csv(REV1_TBL_ROOT / "v01_viscosity_interval_metrics.csv")
    v01_tl = pd.read_csv(REV1_TBL_ROOT / "v01_viscosity_timeline.csv")
    orig_iv = pd.read_csv(ORIG_TBL_ROOT / "routeA_all_interval_metrics.csv")
    orig_tl = pd.read_csv(ORIG_TBL_ROOT / "routeA_all_timeline.csv")
    k0_prof = pd.read_csv(REV1_TBL_ROOT / "k0_compressional_profiles_5m.csv")
    cnt_prof = pd.read_csv(REV1_TBL_ROOT / "c2_frictional_contact_profiles.csv")

    fig = plt.figure(figsize=mm_size(156, 144))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.095,
        right=0.905,
        top=0.945,
        bottom=0.105,
        height_ratios=[1.0, 1.06],
        hspace=0.44,
        wspace=0.46,
    )

    pill = dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=0.92)
    sn_cmap = ListedColormap(SN_COLORS)
    sn_norm = BoundaryNorm(SN_LEVELS, sn_cmap.N)

    # Panel (a): 2D 5 yr plume under realistic supercritical CO2 viscosity (0.06 mPa.s)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.add_collection(PolyCollection(v01_b00_5yr["seal_verts"], facecolors="#EBF1F6", edgecolors="none", zorder=0))
    m_sn = ax_a.tricontourf(
        v01_b00_5yr["tri_sn"],
        np.clip(v01_b00_5yr["sn"], 0.0, 0.849),
        levels=SN_LEVELS,
        cmap=sn_cmap,
        norm=sn_norm,
        zorder=1,
    )
    _overlay_structure(ax_a, v01_b00_5yr, show_well_b=False, show_well_labels=True, show_interval_lines=False)
    x_nom5 = float(orig_tl[(orig_tl["case"] == "RA_B00_60") & (orig_tl["cp_code"] == "5yr")]["plume_xmax_sn002_m"].iloc[0])
    x_v015 = float(v01_tl[(v01_tl["case"] == "RA_V01_B00_60") & (v01_tl["cp_code"] == "5yr")]["plume_xmax_sn002_m"].iloc[0])
    fc_sn_v01 = float(v01_tl[(v01_tl["case"] == "RA_V01_B00_60") & (v01_tl["cp_code"] == "5yr")]["fc_sn_max"].iloc[0])
    ax_a.axvline(x_nom5, color="#475569", lw=0.9, ls=":", zorder=6)
    ax_a.axvline(x_v015, color="#7F1D1D", lw=1.0, ls="--", zorder=6)
    ax_a.text(572.0, 1425.0, r"Upper caprock ($S_n = 0$)", ha="left", va="center", fontsize=7.05, fontweight="bold", color="#334155", bbox=pill, zorder=7)
    ax_a.text(x_nom5 - 16.0, 1500.0, "1.0 mPa·s\n" + f"{x_nom5:.0f} m", ha="right", va="center", fontsize=7.05, color="#334155", bbox=pill, zorder=7)
    ax_a.text(
        x_v015 - 22.0,
        1479.0,
        "0.06 mPa·s\n" + f"{x_v015:.0f} m",
        ha="right",
        va="center",
        fontsize=7.05,
        fontweight="bold",
        color="#7F1D1D",
        bbox=pill,
        zorder=7,
    )
    fc_pill = dict(boxstyle="round,pad=0.16", fc="white", ec="#CBD5E1", lw=0.45, alpha=0.96)
    ax_a.text(
        1190.0,
        1536.5,
        rf"Fault core $S_n = {fc_sn_v01:.2f}$",
        ha="center",
        va="center",
        fontsize=7.05,
        fontweight="bold",
        color="#1E293B",
        bbox=fc_pill,
        zorder=7,
    )
    ax_a.set_xlim(550.0, 1600.0)
    ax_a.set_ylim(1560.0, 1410.0)
    ax_a.set_xticks([600, 900, 1200, 1500])
    ax_a.set_yticks([1420, 1450, 1500, 1550])
    ax_a.set_xlabel(r"Horizontal coordinate, $x$ (m)")
    ax_a.set_ylabel("Depth, $D$ (m)")
    style_axis(ax_a, grid="", top_ticks=True, right_ticks=True)
    cax_a = ax_a.inset_axes([1.036, 0.0, 0.040, 1.0])
    cb_a = fig.colorbar(m_sn, cax=cax_a, ticks=[0.02, 0.30, 0.60, 0.85])
    cb_a.ax.tick_params(labelsize=7.05, direction="in", length=2.4, pad=2.0)
    cb_a.ax.set_title(r"$S_n$ (-)", loc="left", fontsize=7.2, pad=5.5)
    add_panel_caption(ax_a, r"(a) 5 yr $\mathrm{CO}_2$ plume at $\mu_n = 0.06$ mPa$\cdot$s", y_offset=-0.27)

    # Panel (b): 5 yr interval overpressure & shear comparison across mu_n = 1.0 vs 0.06 mPa.s
    ax_b = fig.add_subplot(gs[0, 1])
    x_iv = np.arange(3)
    bw = 0.19
    b00_nom5 = orig_iv[(orig_iv["case"] == "RA_B00_60") & (orig_iv["cp_code"] == "5yr")].set_index("interval")
    b00_v015 = v01_iv[(v01_iv["case"] == "RA_V01_B00_60") & (v01_iv["cp_code"] == "5yr")].set_index("interval")
    p_nom = [float(b00_nom5.loc[k, "dpw_pos_mean_kpa"]) for k in INTERVALS_EVAL]
    p_v01 = [float(b00_v015.loc[k, "dpw_pos_mean_kpa"]) for k in INTERVALS_EVAL]
    t_nom = [float(b00_nom5.loc[k, "abs_dtau_mean_kpa"]) for k in INTERVALS_EVAL]
    t_v01 = [float(b00_v015.loc[k, "abs_dtau_mean_kpa"]) for k in INTERVALS_EVAL]

    ax_b.bar(x_iv - 1.5 * bw, p_nom, width=bw * 0.93, color="#93C5FD", edgecolor="#1E3A8A", lw=0.45, label=r"$\overline{\Delta p_w}^{\,+}$ ($1.0$ mPa$\cdot$s)")
    ax_b.bar(x_iv - 0.5 * bw, p_v01, width=bw * 0.93, color="#2563EB", edgecolor="#1E3A8A", lw=0.45, label=r"$\overline{\Delta p_w}^{\,+}$ ($0.06$ mPa$\cdot$s)")
    ax_b.bar(x_iv + 0.5 * bw, t_nom, width=bw * 0.93, color="#FDBA74", edgecolor="#9A3412", lw=0.45, label=r"$\overline{|\Delta\tau|}$ ($1.0$ mPa$\cdot$s)")
    ax_b.bar(x_iv + 1.5 * bw, t_v01, width=bw * 0.93, color="#D97706", edgecolor="#9A3412", lw=0.45, label=r"$\overline{|\Delta\tau|}$ ($0.06$ mPa$\cdot$s)")
    ax_b.axhline(50.0, color="#374151", lw=0.8, ls="--")
    ax_b.set_xticks(x_iv, [IV_TEX[k] for k in INTERVALS_EVAL])
    ax_b.set_ylabel("5 yr interval-mean (kPa)")
    ax_b.set_ylim(0, 680)
    leg_b = ax_b.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#DCE1E7",
        framealpha=0.94,
        ncol=2,
        loc="upper center",
        columnspacing=0.65,
        handletextpad=0.30,
        handlelength=1.1,
        fontsize=7.05,
    )
    leg_b.set_zorder(6)
    style_axis(ax_b, grid="y", top_ticks=False, right_ticks=True)
    add_panel_caption(ax_b, "(b) Viscosity invariance across intervals (5 yr)", y_offset=-0.27)

    # Panel (c): Compressional reverse-fault regime K0 = 1.50 vs relaxed K0 along-fault margin loss L_M at 5 yr
    ax_c = fig.add_subplot(gs[1, 0])
    k0_curves = [
        ("K0_rev_C2_60", "#B91C1C", "-", 1.45, r"Pure inj., $K_0 = 1.50$ ($60^{\circ}$)"),
        ("K0_nom_C2_60", "#94A3B8", "--", 1.15, r"Pure inj., $K_0 < 1$ ($60^{\circ}$)"),
        ("K0_rev_B00_60", "#2563EB", "-", 1.45, r"Relief, $K_0 = 1.50$ ($60^{\circ}$)"),
        ("K0_rev_G01_45", "#0D9488", "-.", 1.35, r"Relief, $K_0 = 1.50$ ($45^{\circ}$)"),
    ]
    for cfg, col_h, ls, lw, lbl in k0_curves:
        sub = k0_prof[(k0_prof["config"] == cfg) & (k0_prof["cp_code"] == "5yr")].sort_values("depth_m")
        ax_c.plot(sub["depth_m"], sub["lm_mu070_kpa"], color=col_h, ls=ls, lw=lw, label=lbl)
    for d_line in (1350.0, 1450.0, 1600.0):
        ax_c.axvline(d_line, color="#94A3B8", lw=0.6, ls=":")
    for iv_k, d_mid in [("S_T", 1322), ("S_C", 1400), ("S_R", 1525), ("S_L", 1700)]:
        ax_c.text(d_mid, 2190, IV_TEX[iv_k], ha="center", va="top", fontsize=7.05, fontweight="bold", color="#334155", bbox=pill, zorder=6)
    ax_c.set_xlim(1295, 1805)
    ax_c.set_ylim(-60, 2320)
    ax_c.set_xticks([1350, 1500, 1650, 1800])
    ax_c.set_xlabel("Burial depth along fault, $D$ (m)")
    ax_c.set_ylabel(r"5 yr margin loss, $L_M$ (kPa)")
    leg_c = ax_c.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#DCE1E7",
        framealpha=0.94,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.85),
        handlelength=1.5,
        fontsize=7.05,
    )
    leg_c.set_zorder(6)
    style_axis(ax_c, grid="y", top_ticks=True, right_ticks=True)
    add_panel_caption(ax_c, r"(c) Thrust geostress regime ($K_0 = 1.50$, $\mu_f = 0.70$)", y_offset=-0.26)

    # Panel (d): Nonlinear Abaqus Coulomb frictional contact vs continuum elastic (C2, 5 yr, mu_f = 0.50)
    ax_d = fig.add_subplot(gs[1, 1])
    c_nom = cnt_prof[cnt_prof["contact_case"] == "C2_5yr_mu050_nomK0"].sort_values("depth_m")
    c_rev = cnt_prof[cnt_prof["contact_case"] == "C2_5yr_mu050_revK0_1p5"].sort_values("depth_m")
    cont_c2 = k0_prof[(k0_prof["config"] == "K0_nom_C2_60") & (k0_prof["cp_code"] == "5yr")].sort_values("depth_m")

    ax_d.plot(cont_c2["depth_m"], np.abs(cont_c2["signed_dtau_kpa"]), color="#1E293B", ls="-", lw=1.45, label=r"Continuum $|\Delta\tau|$")
    ax_d.plot(c_nom["depth_m"], c_nom["abs_delta_cshear_kpa"], color="#D97706", ls="--", lw=1.35, label=r"Contact $|\Delta\tau|$ ($K_0 < 1$)")
    ax_d.plot(c_rev["depth_m"], c_rev["abs_delta_cshear_kpa"], color="#2563EB", ls=":", lw=1.35, label=r"Contact $|\Delta\tau|$ ($K_0 = 1.50$)")
    ax_d_r = ax_d.twinx()
    ax_d_r.plot(c_nom["depth_m"], c_nom["abs_delta_cslip_um"], color="#059669", ls="-.", lw=1.25, label=r"Elastic disp. $|\Delta u_s|$")
    ax_d_r.set_ylabel(r"Elastic tangential disp., $|\Delta u_s|$ ($\mu$m)", color="#065F46", fontsize=7.5)
    ax_d_r.tick_params(axis="y", direction="in", length=3.0, width=0.75, colors="#065F46")
    ax_d_r.set_ylim(-20, 740)
    for sp in ax_d_r.spines.values():
        sp.set_visible(True)
        sp.set_color("#1E293B")
        sp.set_linewidth(0.75)

    for d_line in (1350.0, 1450.0, 1600.0):
        ax_d.axvline(d_line, color="#94A3B8", lw=0.6, ls=":")
    for iv_k, d_mid in [("S_T", 1322), ("S_C", 1400), ("S_R", 1525), ("S_L", 1700)]:
        ax_d.text(d_mid, 705, IV_TEX[iv_k], ha="center", va="top", fontsize=7.05, fontweight="bold", color="#334155", bbox=pill, zorder=6)
    ax_d.set_xlim(1295, 1805)
    ax_d.set_ylim(-20, 740)
    ax_d.set_xticks([1350, 1500, 1650, 1800])
    ax_d.set_xlabel("Burial depth along fault, $D$ (m)")
    ax_d.set_ylabel(r"5 yr shear magnitude, $|\Delta\tau|$ (kPa)")
    style_axis(ax_d, grid="y", top_ticks=True, right_ticks=False)
    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d_r.get_legend_handles_labels()
    leg_d = ax_d.legend(
        h1 + h2,
        l1 + l2,
        frameon=True,
        facecolor="white",
        edgecolor="#DCE1E7",
        framealpha=0.94,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.85),
        handlelength=1.5,
        fontsize=7.05,
    )
    leg_d.set_zorder(6)
    add_panel_caption(ax_d, r"(d) Coulomb contact ($\mu_f = 0.50$, pure inj.)", y_offset=-0.26)

    return save_all_formats(fig, "fig10_physics_controls_v01_k0_contact")


# ---------------------------------------------------------------------------
# SUPPLEMENT FIG. S1: Sequential Coupled-Flow-to-Mechanics Workflow
# ---------------------------------------------------------------------------
def build_figS01_workflow() -> Path:
    fig, ax = plt.subplots(figsize=mm_size(156, 62), layout="constrained")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_axis_off()

    boxes = [
        (
            0.015,
            0.55,
            0.225,
            0.35,
            "Coupled two-phase flow\n" + r"($p_w, S_n$ + wetting gravity" + "\n& brine displacement)",
            "#EAF2F8",
            "#2F6F9F",
        ),
        (
            0.272,
            0.55,
            0.190,
            0.35,
            "Incremental Biot load\n" + r"$\Delta p_{\mathrm{eq}}(t) = p_{\mathrm{eq}}(t)$" + "\n" + r"$- p_{\mathrm{eq}}(660\ \mathrm{s})$",
            "#F5F1E8",
            "#8A6D3B",
        ),
        (
            0.494,
            0.55,
            0.222,
            0.35,
            "Abaqus/Standard replays\n(rebalanced geostress\n" + r"$K_0 = \nu/(1-\nu)$ & $1.50$)",
            "#EAF4F0",
            "#2A7F70",
        ),
        (
            0.748,
            0.55,
            0.237,
            0.35,
            "Fault-interval diagnostics\n(Local mean intensity &\nlength-integrated share)",
            "#F4EEF8",
            "#6D5A9E",
        ),
    ]
    for bx, by, bw, bh, txt, fc, ec in boxes:
        patch = FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.0,rounding_size=0.018",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.0,
        )
        ax.add_patch(patch)
        ax.text(bx + bw / 2, by + bh / 2, txt, ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1F2933")

    arrow_pairs = [
        ((boxes[0][0] + boxes[0][2], 0.725), (boxes[1][0], 0.725)),
        ((boxes[1][0] + boxes[1][2], 0.725), (boxes[2][0], 0.725)),
        ((boxes[2][0] + boxes[2][2], 0.725), (boxes[3][0], 0.725)),
    ]
    for start, end in arrow_pairs:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=10,
                shrinkA=2.5,
                shrinkB=2.5,
                color="#475569",
                linewidth=1.15,
            )
        )

    ax.text(
        0.50,
        0.40,
        r"30 d hydrostatic null drift $< 10^{-4}$ Pa  |  11 coupled flow runs  |  44 continuum replays + 2 Coulomb contact checks",
        ha="center",
        va="center",
        fontsize=7.35,
        color="#334155",
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.06, 0.08),
            0.88,
            0.20,
            boxstyle="round,pad=0.0,rounding_size=0.016",
            facecolor="#FFF3F0",
            edgecolor="#C75743",
            linewidth=0.95,
        )
    )
    ax.text(
        0.50,
        0.18,
        "One-way coupling boundary: static intrinsic permeability (no post-yield slip-induced permeability feedback)",
        ha="center",
        va="center",
        fontsize=7.35,
        color="#A84435",
        fontweight="bold",
    )
    return save_all_formats(fig, "figS01_one_way_workflow")


# ---------------------------------------------------------------------------
# SUPPLEMENT FIG. S2: 1 kPa Threshold Scan & 27-Partition Robustness
# ---------------------------------------------------------------------------
def build_figS02_threshold_robustness() -> Path:
    scan = pd.read_csv(ORIG_TBL_ROOT / "continuous_threshold_1kpa_scan.csv")
    part = pd.read_csv(ORIG_TBL_ROOT / "geometric_27_partition_summary.csv")

    fig, axes = plt.subplots(
        2, 1, figsize=mm_size(156, 122), gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.26}, layout="constrained"
    )

    ax0 = axes[0]
    for x_idx, cp in enumerate(CP_CODES_8):
        sdf = scan[scan["cp_code"] == cp].sort_values("threshold_kpa").reset_index(drop=True)
        run_start = 0
        for i in range(1, len(sdf) + 1):
            changed = i == len(sdf) or sdf.loc[i, "cross_domain_state"] != sdf.loc[run_start, "cross_domain_state"]
            if changed:
                st = str(sdf.loc[run_start, "cross_domain_state"])
                y_bot = float(sdf.loc[run_start, "threshold_kpa"]) - 0.5
                y_top = float(sdf.loc[i - 1, "threshold_kpa"]) + 0.5
                ax0.add_patch(
                    Rectangle(
                        (x_idx - 0.48, y_bot),
                        0.96,
                        y_top - y_bot,
                        facecolor=STATE_COLORS[st],
                        edgecolor="none",
                    )
                )
                run_start = i
    ax0.axhline(50.0, color="#111827", lw=0.95, ls="--")
    ax0.text(
        7.42,
        52.5,
        "nominal 50 kPa gate",
        ha="right",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color="#111827",
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        zorder=5,
    )
    ax0.set_xlim(-0.5, len(CP_CODES_8) - 0.5)
    ax0.set_ylim(19.5, 120.5)
    ax0.set_xticks(range(len(CP_CODES_8)), CP_LABELS_8)
    ax0.set_yticks([20, 30, 50, 75, 100, 120])
    ax0.set_ylabel(r"Overpressure gate, $\theta_p$ (kPa)")
    style_axis(ax0, grid="", top_ticks=False, right_ticks=True)
    ax0.tick_params(axis="x", length=0)
    add_panel_caption(ax0, r"(a) Continuous 1 kPa threshold scan (20–29 kPa exposes 1 yr $S_{\mathrm{C}}/S_{\mathrm{R}}$ partitioning)", y_offset=-0.16)

    ax1 = axes[1]
    thresholds = [25.0, 50.0, 100.0]
    for y_idx, thresh in enumerate(thresholds):
        rows = part[np.isclose(part["threshold_kpa"], thresh)].set_index("cp_code")
        for x_idx, cp in enumerate(CP_CODES_8):
            row = rows.loc[cp]
            st = str(row["nominal_state"])
            agree = int(row["agreeing_definitions"])
            total = int(row["total_definitions"])
            ax1.add_patch(
                Rectangle(
                    (x_idx - 0.47, y_idx - 0.37),
                    0.94,
                    0.74,
                    facecolor=STATE_COLORS[st],
                    edgecolor="white",
                    lw=0.5,
                )
            )
            txt_col = "#1F2933" if st == "Unresolved tie" else "white"
            ax1.text(x_idx, y_idx, f"{agree}/{total}", ha="center", va="center", fontsize=7.3, fontweight="bold", color=txt_col)
    ax1.set_xlim(-0.5, len(CP_CODES_8) - 0.5)
    ax1.set_ylim(-0.5, len(thresholds) - 0.5)
    ax1.set_xticks(range(len(CP_CODES_8)), CP_LABELS_8)
    ax1.set_yticks(range(len(thresholds)), [f"{int(v)} kPa" for v in thresholds])
    style_axis(ax1, grid="", top_ticks=False, right_ticks=False)
    ax1.tick_params(length=0, pad=4)
    add_panel_caption(ax1, "(b) State agreement across 27 geometric partition definitions (shear is 27/27 everywhere)", y_offset=-0.24)

    legend_handles = [Patch(facecolor=STATE_COLORS[s], label=STATE_LEGEND_LABELS[s]) for s in STATE_LEGEND_LABELS]
    fig.legend(handles=legend_handles, loc="outside lower center", ncol=2, frameon=False, handletextpad=0.4, columnspacing=1.1, fontsize=7.2)
    return save_all_formats(fig, "figS02_threshold_partition_robustness")


# ---------------------------------------------------------------------------
# SUPPLEMENT FIG. S3: Complete 8-Checkpoint Profiles (Smooth Centerline dpw)
# ---------------------------------------------------------------------------
def build_figS03_all_profiles() -> Path:
    prof_b00 = pd.read_csv(ORIG_TBL_ROOT / "Profile_Source_8cp.csv")
    smooth_df = pd.read_csv(REV1_TBL_ROOT / "smooth_fault_centerline_and_wall_envelopes.csv")

    mech_cols = [
        ("dn_comp_kpa", 1.0, r"(b) $\Delta\sigma_n$ (kPa)", "#5B6B7C"),
        ("signed_dtau_kpa", 1.0, r"(c) Signed $\Delta\tau$ (kPa)", "#C06C17"),
        ("dmc_kpa", -1.0, r"(d) Margin loss, $L_M$ (kPa)", "#B6403A"),
    ]
    fig, axes = plt.subplots(8, 4, figsize=mm_size(156, 212), sharex=True, gridspec_kw={"hspace": 0.28}, layout="constrained")
    for r, cp in enumerate(CP_CODES_8):
        # Col 0: Smooth centerline + cross-core wall envelope
        ax0 = axes[r, 0]
        smb = smooth_df[(smooth_df["case"] == "RA_B00_60") & (smooth_df["cp_code"] == cp)].sort_values("depth_m")
        ax0.fill_between(
            smb["depth_m"],
            np.minimum(smb["dpw_fw_wall_kpa"], smb["dpw_hw_wall_kpa"]),
            np.maximum(smb["dpw_fw_wall_kpa"], smb["dpw_hw_wall_kpa"]),
            color="#2878B5",
            alpha=0.22,
            linewidth=0.0,
        )
        ax0.plot(smb["depth_m"], smb["dpw_centerline_kpa"], color="#2878B5", lw=1.25)
        ax0.axhline(0.0, color="#334155", lw=0.55)
        for depth in (1350, 1450, 1600):
            ax0.axvline(depth, color="#9AA2AA", lw=0.55, ls=":")
        style_axis(ax0, grid="y", top_ticks=True, right_ticks=True)
        ax0.set_xlim(1300, 1800)
        ax0.set_ylabel(CP_SHORT[cp], fontsize=7.5, fontweight="bold")
        if r == 7:
            ax0.set_xlabel("Depth, $D$ (m)", fontsize=7.3)
            add_panel_caption(ax0, r"(a) Centerline $\Delta p_w$ (kPa)", y_offset=-0.42)
        ax0.set_xticks([1350, 1550, 1750])
        ax0.tick_params(labelsize=7.0)

        sb = prof_b00[prof_b00["cp_code"] == cp]
        for c_off, (col_name, sgn, col_title, color) in enumerate(mech_cols, start=1):
            ax = axes[r, c_off]
            if c_off == 3:
                sb_p = sb.copy()
                sb_p[col_name] = np.maximum(-sb_p["dmc_kpa"], 0.0)
                _plot_profile_step(ax, sb_p, col_name, color, sign=1.0, ls="-", lw=1.20)
            else:
                _plot_profile_step(ax, sb, col_name, color, sign=sgn, ls="-", lw=1.20)
            ax.axhline(0.0, color="#334155", lw=0.55)
            for depth in (1350, 1450, 1600):
                ax.axvline(depth, color="#9AA2AA", lw=0.55, ls=":")
            style_axis(ax, grid="y", top_ticks=True, right_ticks=True)
            ax.set_xlim(1300, 1800)
            if r == 7:
                ax.set_xlabel("Depth, $D$ (m)", fontsize=7.3)
                add_panel_caption(ax, col_title, y_offset=-0.42)
            ax.set_xticks([1350, 1550, 1750])
            ax.tick_params(labelsize=7.0)

    return save_all_formats(fig, "figS03_response_profiles_all")


# ---------------------------------------------------------------------------
# Strict PyMuPDF Vector, Font, Width, and Zero-Code-Underscore Audit
# ---------------------------------------------------------------------------
def main() -> None:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    QA_PNG_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading processed 2D figure-source arrays...", flush=True)
    b00_30d = load_2d_snapshot("b00_60_30d")
    b00_5yr = load_2d_snapshot("b00_60_5yr")
    fine_30d = load_2d_snapshot("b00_fine_30d")
    fine_1yr = load_2d_snapshot("b00_fine_1yr")
    fine_5yr = load_2d_snapshot("b00_fine_5yr")
    g01_5yr = load_2d_snapshot("g01_45_5yr")
    g02_5yr = load_2d_snapshot("g02_75_5yr")
    v01_b00_5yr = load_2d_snapshot("v01_b00_60_5yr")

    pdfs: list[Path] = [
        build_fig01_geometry_and_schedule(b00_30d),
        build_fig02_2d_baseline_fields({"30d": fine_30d, "1yr": fine_1yr, "5yr": fine_5yr}),
        build_fig03_along_fault_profiles(),
        build_fig04_hydraulic_redistribution(),
        build_fig05_mechanical_partitioning(),
        build_fig06_timeline_and_scenarios(),
        build_fig07_three_dip_comparison(),
        build_fig08_2d_three_dip_fields(
            [(r"$45^{\circ}$ dip (5 yr)", g01_5yr), (r"$60^{\circ}$ dip (5 yr)", b00_5yr), (r"$75^{\circ}$ dip (5 yr)", g02_5yr)]
        ),
        build_fig09_mesh_independence(b00_5yr, fine_5yr),
        build_fig10_physics_controls(v01_b00_5yr),
        build_figS01_workflow(),
        build_figS02_threshold_robustness(),
        build_figS03_all_profiles(),
    ]
    print(f"Successfully regenerated {len(pdfs)} publication figures (10 main + 3 supplementary) in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
