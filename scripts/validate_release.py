from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read(relative: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / relative)


def main() -> None:
    expected_rows = {
        "data/figure_source/figure_01_geometry_elements.csv": 17160,
        "data/figure_source/figure_02_workflow.csv": 7,
        "data/figure_source/figure_03_hydraulic_response.csv": 24,
        "data/figure_source/figure_04_mechanical_response.csv": 24,
        "data/figure_source/figure_05_cross_domain_timeline.csv": 8,
        "tables/table_09_continuous_threshold_state_map.csv": 808,
        "tables/table_10_partition_definition_robustness.csv": 24,
        "tables/table_11_cross_scenario_partition_audit.csv": 15,
    }
    checks: dict[str, object] = {}
    for relative, expected in expected_rows.items():
        actual = len(read(relative))
        assert actual == expected, f"{relative}: expected {expected}, got {actual}"
        checks[f"rows:{relative}"] = actual

    timeline = read("data/figure_source/figure_05_cross_domain_timeline.csv")
    assert timeline["cross_domain_state"].tolist() == [
        "PRESSURE_QUALIFIED_ONLY",
        "PRESSURE_SHEAR_PARTITIONED",
        "SHEAR_QUALIFIED_ONLY",
        "SHEAR_QUALIFIED_ONLY",
        "SHEAR_QUALIFIED_ONLY",
        "SHEAR_QUALIFIED_ONLY",
        "SHEAR_QUALIFIED_ONLY",
        "SHEAR_QUALIFIED_ONLY",
    ]
    checks["nominal_timeline"] = timeline["cross_domain_state"].tolist()

    partition = read("tables/table_10_partition_definition_robustness.csv")
    assert (partition["agreeing_partition_definitions"] == 27).all()
    assert (partition["total_partition_definitions"] == 27).all()
    checks["partition_definitions_all_agree"] = True

    cross = read("tables/table_11_cross_scenario_partition_audit.csv")
    assert set(cross["case"]) == {"M0", "M1", "M2", "M3", "M4"}
    checks["cross_scenario_cases"] = sorted(cross["case"].unique().tolist())

    forbidden = ("F:\\", "D:\\", "C:\\Users\\", "G05_", "G07_")
    text_files = [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.resolve() != Path(__file__).resolve()
        and path.suffix.lower() in {".md", ".txt", ".py", ".cff"}
    ]
    for path in text_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in forbidden:
            assert token not in text, f"forbidden internal token {token!r} in {path}"
    checks["local_path_and_internal_stage_scan"] = "PASS"

    files = sorted(path for path in ROOT.rglob("*") if path.is_file())
    checks["file_count"] = len(files)
    checks["sha256"] = {
        path.relative_to(ROOT).as_posix(): sha256(path)
        for path in files
        if path.name not in {"release_validation.json", "SHA256SUMS.txt"}
    }
    output = ROOT / "release_validation.json"
    output.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "files": len(files)}, indent=2))


if __name__ == "__main__":
    main()
