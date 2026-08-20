from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "figure_source"
TABLES = ROOT / "tables"
OUT = ROOT / "reproduced_figures"

STAGES = [
    "EARLY_30D",
    "INTERMEDIATE_1YR",
    "FLOW_ONLY_2YR",
    "FLOW_ONLY_3YR",
    "FLOW_ONLY_4YR",
    "END_INJECTION_5YR",
    "POST_5YR_PLUS30D",
    "POST_5YR_PLUS90D",
]
TIME_LABELS = ["30 d", "1 yr", "2 yr", "3 yr", "4 yr", "5 yr", "+30 d", "+90 d"]
INTERVALS = ["S_R", "S_C", "S_T"]
COLORS = {
    "S_R": "#1B7F79",
    "S_C": "#D97706",
    "S_T": "#3B82A0",
    "NOT_OBSERVED": "#B8C1C8",
    "NOT_AVAILABLE": "#6B7280",
}
STATE_COLORS = {
    "PRESSURE_QUALIFIED_ONLY": "#2B83BA",
    "SHEAR_QUALIFIED_ONLY": "#D97706",
    "PRESSURE_SHEAR_COQUALIFIED": "#1B7F79",
    "PRESSURE_SHEAR_PARTITIONED": "#B04A3A",
    "UNRESOLVED": "#A8ADB3",
}


def configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def figure_01() -> None:
    frame = pd.read_csv(DATA / "figure_01_geometry_elements.csv")
    palette = {
        "Underburden": "#9CA3AF",
        "Reservoir": "#D6A85F",
        "Transition zone": "#E6CFA8",
        "Caprock": "#8BB7A7",
        "Aquifer": "#7DB7D5",
        "Overburden": "#B6C3CE",
        "Fault damage zone": "#D9A0A0",
        "Fault core": "#A34A4A",
        "Well A": "#1F2937",
        "Well B": "#111827",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [2.25, 1]})
    ax = axes[0]
    for category, group in frame.groupby("display_category", sort=False):
        ax.scatter(
            group["centroid_x_m"],
            group["depth_below_model_top_m"],
            s=np.clip(group["area_m2"].to_numpy() / 8.0, 1.0, 13.0),
            c=palette.get(category, "#CCCCCC"),
            label=category,
            linewidths=0,
            alpha=0.88,
        )
    ax.invert_yaxis()
    ax.set_xlabel("Horizontal coordinate (m)")
    ax.set_ylabel("Burial depth (m)")
    ax.set_title("Faulted reservoir-caprock model")
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    ax = axes[1]
    zones = [(300, 450, "S_R", COLORS["S_R"]), (450, 550, "S_C", COLORS["S_C"]), (550, 600, "S_T", COLORS["S_T"]), (600, 800, "S_L", "#9CA3AF")]
    for top, bottom, name, color in zones:
        ax.barh((top + bottom) / 2, 1.0, height=bottom - top, color=color, alpha=0.82, edgecolor="white")
        ax.text(0.5, (top + bottom) / 2, name, ha="center", va="center", color="white", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(820, 280)
    ax.set_xticks([])
    ax.set_ylabel("Burial depth (m)")
    ax.set_title("Evaluated fault intervals")
    save(fig, "figure_01_structural_partition")


def figure_02() -> None:
    workflow = pd.read_csv(DATA / "figure_02_workflow.csv")
    nodes = workflow[workflow["kind"] == "node"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.0, 2.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    xs = np.linspace(0.13, 0.87, len(nodes))
    widths = [0.22, 0.19, 0.22, 0.22]
    fills = ["#E7F0F5", "#F6F0E6", "#E7F3EE", "#F1ECF8"]
    edges = ["#367FA9", "#A17835", "#258F77", "#7860A8"]
    for index, row in nodes.iterrows():
        x = xs[index]
        w = widths[index]
        box = FancyBboxPatch((x - w / 2, 0.43), w, 0.27, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor=fills[index], edgecolor=edges[index], linewidth=1.4)
        ax.add_patch(box)
        ax.text(x, 0.565, row["label"].replace(" snapshots", "\nsnapshots").replace(" transfer", "\ntransfer").replace(" mechanics", "\nmechanics").replace(" and sensitivity", "\n+ sensitivity"), ha="center", va="center", fontweight="bold")
        if index < len(nodes) - 1:
            right = x + w / 2
            next_left = xs[index + 1] - widths[index + 1] / 2
            ax.annotate("", xy=(next_left - 0.008, 0.565), xytext=(right + 0.008, 0.565), arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": "#6B7780"})
    ax.text(0.5, 0.86, "Sequential one-way evidence route", ha="center", fontweight="bold", fontsize=11)
    ax.text(0.5, 0.29, "Prescribed checkpoints: 30 d | 1 yr | 2 yr | 3 yr | 4 yr | 5 yr | +30 d | +90 d", ha="center", color="#52606A")
    ax.text(0.5, 0.10, "No mechanics-to-flow return; no deformation-controlled plume or permeability update", ha="center", color="#A23B32", fontweight="bold")
    save(fig, "figure_02_one_way_workflow")


def figure_03() -> None:
    frame = pd.read_csv(DATA / "figure_03_hydraulic_response.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    x = np.arange(len(STAGES))
    for interval in INTERVALS:
        group = frame[frame["interval"] == interval].set_index("stage").reindex(STAGES)
        axes[0].plot(x, group["mean_positive_delta_pw_pa"] / 1000.0, marker="o", label=interval, color=COLORS[interval])
        axes[1].plot(x, group["contribution_fraction"], marker="o", label=interval, color=COLORS[interval])
    for ax in axes:
        ax.set_xticks(x, TIME_LABELS, rotation=35, ha="right")
        ax.grid(axis="y", alpha=0.25)
    axes[0].axhline(50, color="#A23B32", linestyle="--", linewidth=1, label="50-kPa diagnostic gate")
    axes[0].set_ylabel("Mean positive pressure increment (kPa)")
    axes[0].set_title("Interval pressure response")
    axes[1].set_ylabel("Length-integrated contribution fraction")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Pressure-domain redistribution")
    axes[1].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    save(fig, "figure_03_hydraulic_redistribution")


def figure_04() -> None:
    frame = pd.read_csv(DATA / "figure_04_mechanical_response.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 3.7))
    x = np.arange(len(STAGES))
    for interval in INTERVALS:
        group = frame[frame["interval"] == interval].set_index("stage").reindex(STAGES)
        axes[0].plot(x, group["mean_abs_signed_shear_pa"] / 1000.0, marker="o", color=COLORS[interval], label=interval)
        axes[1].plot(x, group["shear_contribution"], marker="o", color=COLORS[interval], label=interval)
        axes[2].plot(x, group["mean_positive_stability_margin_loss_pa"] / 1000.0, marker="o", color=COLORS[interval], label=interval)
    for ax in axes:
        ax.set_xticks(x, TIME_LABELS, rotation=35, ha="right")
        ax.grid(axis="y", alpha=0.25)
    axes[0].axhline(50, color="#A23B32", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Mean absolute signed-shear change (kPa)")
    axes[0].set_title("Shear diagnostic")
    axes[1].set_ylabel("Length-integrated contribution fraction")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Persistent shear localization")
    axes[2].axhline(50, color="#A23B32", linestyle="--", linewidth=1)
    axes[2].set_ylabel("Mean positive margin loss (kPa)")
    axes[2].set_title("Corroborative margin lane")
    axes[2].annotate("49.63 kPa", xy=(0, 49.63), xytext=(0.55, 58), arrowprops={"arrowstyle": "->", "color": "#A23B32"}, color="#A23B32")
    axes[1].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    save(fig, "figure_04_mechanical_partitioning")


def figure_05() -> None:
    frame = pd.read_csv(DATA / "figure_05_cross_domain_timeline.csv").set_index("stage").reindex(STAGES)
    fig, ax = plt.subplots(figsize=(10.0, 3.4))
    states = frame["cross_domain_state"].tolist()
    for index, state in enumerate(states):
        ax.bar(index, 1, color=STATE_COLORS[state], edgecolor="white")
        ax.text(index, 0.5, state.replace("PRESSURE_SHEAR_", "P-S\n").replace("PRESSURE_", "P\n").replace("SHEAR_", "S\n").replace("_", " "), ha="center", va="center", color="white", fontsize=7, fontweight="bold")
    ax.set_xticks(np.arange(len(STAGES)), TIME_LABELS)
    ax.set_yticks([])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Checkpoint")
    ax.set_title("Threshold-qualified pressure-shear timeline")
    save(fig, "figure_05_cross_domain_timeline")


def state_code(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    labels = list(STATE_COLORS)
    lookup = {label: index for index, label in enumerate(labels)}
    return values.map(lookup).to_numpy(), labels


def figure_06() -> None:
    continuous = pd.read_csv(TABLES / "table_09_continuous_threshold_state_map.csv")
    partition = pd.read_csv(TABLES / "table_10_partition_definition_robustness.csv")
    thresholds = sorted(continuous["threshold_kpa"].unique())
    matrix = []
    for stage in STAGES:
        subset = continuous[continuous["stage"] == stage].set_index("threshold_kpa").reindex(thresholds)
        codes, labels = state_code(subset["cross_domain_state"])
        matrix.append(codes)
    matrix = np.asarray(matrix)
    cmap = plt.matplotlib.colors.ListedColormap([STATE_COLORS[label] for label in labels])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1), gridspec_kw={"width_ratios": [2.2, 1]})
    axes[0].imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-0.5, vmax=len(labels) - 0.5)
    tick_positions = np.linspace(0, len(thresholds) - 1, 7).astype(int)
    axes[0].set_xticks(tick_positions, [f"{thresholds[i]:.0f}" for i in tick_positions])
    axes[0].set_yticks(np.arange(len(STAGES)), TIME_LABELS)
    axes[0].set_xlabel("Diagnostic threshold (kPa)")
    axes[0].set_ylabel("Checkpoint")
    axes[0].set_title("Continuous threshold sensitivity")
    summary = partition.groupby("threshold_kpa", as_index=False)["agreeing_partition_definitions"].min()
    axes[1].bar(summary["threshold_kpa"].astype(str), summary["agreeing_partition_definitions"], color="#1B7F79")
    axes[1].axhline(27, color="#374151", linestyle="--", linewidth=1)
    axes[1].set_ylim(0, 29)
    axes[1].set_ylabel("Agreeing partition definitions (of 27)")
    axes[1].set_xlabel("Threshold (kPa)")
    axes[1].set_title("Partition-definition robustness")
    save(fig, "figure_06_threshold_partition_robustness")


def figure_07() -> None:
    audit = pd.read_csv(TABLES / "table_11_cross_scenario_partition_audit.csv")
    cases = ["M0", "M1", "M2", "M3", "M4"]
    checkpoints = ["30 d", "1 yr", "5 yr"]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    columns = ["delta_pw_interval", "delta_peq_interval", "signed_shear_interval"]
    titles = ["Wetting-pressure domain", "Mechanical-loading domain", "Signed-shear domain"]
    labels = ["NOT_OBSERVED", "NOT_AVAILABLE", "S_R", "S_C", "S_T"]
    cmap = plt.matplotlib.colors.ListedColormap([COLORS[label] for label in labels])
    lookup = {label: index for index, label in enumerate(labels)}
    for ax, column, title in zip(axes, columns, titles):
        matrix = np.full((len(cases), len(checkpoints)), np.nan)
        for i, case in enumerate(cases):
            for j, checkpoint in enumerate(checkpoints):
                row = audit[(audit["case"] == case) & (audit["time_label"] == checkpoint)]
                if len(row):
                    matrix[i, j] = lookup[row.iloc[0][column]]
        ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap=cmap, vmin=-0.5, vmax=len(labels) - 0.5)
        ax.set_xticks(np.arange(len(checkpoints)), checkpoints)
        ax.set_yticks(np.arange(len(cases)), cases)
        ax.set_title(title)
        for i in range(len(cases)):
            for j in range(len(checkpoints)):
                if np.isfinite(matrix[i, j]):
                    label = labels[int(matrix[i, j])]
                    short_label = label.replace("NOT_OBSERVED", "N/O").replace("NOT_AVAILABLE", "N/A")
                    ax.text(j, i, short_label, ha="center", va="center", color="white" if label != "S_C" else "black", fontweight="bold", fontsize=8)
    axes[0].set_ylabel("Archived scenario")
    save(fig, "figure_07_cross_scenario_partitioning")


def main() -> None:
    configure()
    figure_01()
    figure_02()
    figure_03()
    figure_04()
    figure_05()
    figure_06()
    figure_07()
    print(f"Wrote 21 files to {OUT}")


if __name__ == "__main__":
    main()
