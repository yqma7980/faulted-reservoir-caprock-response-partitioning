#!/usr/bin/env python3
"""Validate release integrity, manuscript numerical consistency, and path hygiene for v2.0.0."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "tables" / name)


def main() -> None:
    expected_tables = {
        "F03_nominal_hydraulic_response.csv": 32,
        "Nominal_Mechanical_Response.csv": 32,
        "F05_nominal_cross_domain_timeline.csv": 8,
        "Profile_Source_8cp.csv": 928,
        "b00_fine_along_fault_profiles_5m.csv": 464,
        "mesh_independence_comparison.csv": 16,
        "c2_norelief_vs_relief_comparison.csv": 32,
        "c2_norelief_vs_relief_timeline.csv": 8,
        "m0_m4_cross_scenario_audit.csv": 18,
        "three_dip_interval_metrics.csv": 48,
        "three_dip_timeline.csv": 12,
        "three_dip_lower_control_audit.csv": 12,
        "continuous_threshold_1kpa_scan.csv": 808,
        "geometric_27_partition_summary.csv": 24,
        "dominance_lead_sensitivity.csv": 120,
        "friction_mu_sensitivity.csv": 144,
        "pw_vs_peq_parity.csv": 8,
        "routeA_flow_gates.csv": 9,
        "routeA_mechanics_gates.csv": 36,
        "v01_viscosity_interval_metrics.csv": 32,
        "v01_viscosity_timeline.csv": 8,
        "k0_compressional_interval_metrics.csv": 96,
        "c2_frictional_contact_interval_summary.csv": 8,
        "smooth_fault_centerline_and_wall_envelopes.csv": 4824,
    }
    checks: dict[str, object] = {"version": "2.0.0"}
    for fname, exp_rows in expected_tables.items():
        df = read_table(fname)
        assert len(df) == exp_rows, f"{fname}: expected {exp_rows} rows, got {len(df)}"
        checks[f"rows:tables/{fname}"] = len(df)

    # Verify 8 processed 2D figure-source snapshots exist
    expected_npz = [
        "b00_60_30d.npz",
        "b00_60_5yr.npz",
        "b00_fine_30d.npz",
        "b00_fine_1yr.npz",
        "b00_fine_5yr.npz",
        "g01_45_5yr.npz",
        "g02_75_5yr.npz",
        "v01_b00_60_5yr.npz",
    ]
    for npz_name in expected_npz:
        p = ROOT / "data" / "figure_source_2d" / npz_name
        assert p.is_file(), f"Missing 2D figure-source file: {p}"
        with np.load(p, allow_pickle=False) as z:
            checks[f"nodes:data/figure_source_2d/{npz_name}"] = int(z["x"].shape[0])

    # Spot-check key headline metrics reported in the RMRE manuscript
    iv = read_table("routeA_all_interval_metrics.csv")
    b00_5_sc = iv[(iv["case"] == "RA_B00_60") & (iv["cp_code"] == "5yr") & (iv["interval"] == "S_C")].iloc[0]
    c2_5_sc = iv[(iv["case"] == "RA_C2_NORELIEF_60") & (iv["cp_code"] == "5yr") & (iv["interval"] == "S_C")].iloc[0]
    assert abs(float(b00_5_sc["dpw_pos_mean_kpa"]) - 407.29) < 0.02
    assert abs(float(c2_5_sc["abs_dtau_mean_kpa"]) - 344.24) < 0.02

    v01_tl = read_table("v01_viscosity_timeline.csv")
    v01_b00_5 = v01_tl[(v01_tl["case"] == "RA_V01_B00_60") & (v01_tl["cp_code"] == "5yr")].iloc[0]
    assert abs(float(v01_b00_5["plume_xmax_sn002_m"]) - 1504.9) < 0.1
    assert float(v01_b00_5["fc_sn_max"]) == 0.0

    k0_iv = read_table("k0_compressional_interval_metrics.csv")
    k0_c2_sc = k0_iv[(k0_iv["config"] == "K0_rev_C2_60") & (k0_iv["cp_code"] == "5yr") & (k0_iv["interval"] == "S_C")].iloc[0]
    k0_b00_sc = k0_iv[(k0_iv["config"] == "K0_rev_B00_60") & (k0_iv["cp_code"] == "5yr") & (k0_iv["interval"] == "S_C")].iloc[0]
    assert abs(float(k0_c2_sc["lm_mu070_mean_kpa"]) - 1527.61) < 0.02
    assert abs(float(k0_b00_sc["lm_mu070_mean_kpa"]) - 760.61) < 0.02

    cnt = read_table("c2_frictional_contact_interval_summary.csv")
    cnt_sc = cnt[(cnt["contact_case"] == "C2_5yr_mu050_nomK0") & (cnt["interval"] == "S_C")].iloc[0]
    assert abs(float(cnt_sc["mean_abs_delta_cshear_kpa"]) - 333.56) < 0.02
    assert abs(float(cnt_sc["max_abs_delta_cslip_um"]) - 417.08) < 0.02
    assert int(cnt_sc["slipping_nodes_util099"]) == 0
    checks["manuscript_headline_metrics_verified"] = True

    # Confidentiality & local-path hygiene scan
    bs = chr(92)
    forbidden_tokens = (f"F:{bs}", f"D:{bs}", f"C:{bs}Users{bs}", "/mnt/f", "Stage5-MASTER", "D6_R2", "GEOEN", "ENGEO")
    for path in ROOT.rglob("*"):
        if (
            path.is_file()
            and ".git" not in path.parts
            and path.resolve() != Path(__file__).resolve()
            and path.suffix.lower() in {".md", ".txt", ".py", ".cff", ".csv"}
        ):
            text = path.read_text(encoding="utf-8", errors="replace")
            for tok in forbidden_tokens:
                assert tok not in text, f"Forbidden token {tok!r} leaked in {path.relative_to(ROOT)}"
    checks["confidentiality_and_path_hygiene"] = "PASS"

    all_files = sorted(
        p for p in ROOT.rglob("*")
        if p.is_file() and ".git" not in p.parts and "reproduced_figures" not in p.parts
    )
    checks["file_count"] = len(all_files)
    checks["sha256"] = {
        p.relative_to(ROOT).as_posix(): sha256(p)
        for p in all_files
        if p.name != "release_validation.json"
    }
    (ROOT / "release_validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "version": "2.0.0", "tracked_files": len(all_files)}, indent=2))


if __name__ == "__main__":
    main()
