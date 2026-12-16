# Structure-resolved hydraulic and geomechanical fault-response partitioning — Processed data and figure-reproduction archive (v2.0.0)

This repository archives the processed numerical datasets, figure-source tables, publication vector figures, and deterministic post-processing/plotting scripts supporting the manuscript:

> **Structure-resolved separation of hydraulic and geomechanical response domains in a faulted reservoir-caprock system under coupled CO2 injection and pressure relief**
>
> Yangqi Ma, Bing Liang, Weiji Sun*, Shi He, and Bo Liang

It contains **only non-confidential, processed research outputs and standalone figure-reproduction scripts**. Raw two-phase flow solver code, Abaqus input decks/databases (`.inp`, `.odb`), UEL assets, raw simulation meshes, and internal project-governance files are intentionally excluded (see `PUBLIC_PROVENANCE.md`).

## What is new in v2.0.0

Version `2.0.0` updates the baseline `v1.0.0` archive to cover the full gravity-equilibrated coupled two-phase flow and sequential Abaqus/Standard multi-physics verification campaign:

- **11 coupled two-phase flow simulations** (retaining wetting-phase gravity and pore-volume brine-displacement coupling; verified to $<10^{-4}\,\mathrm{Pa}$ 30 d zero-well drift and $<6\times 10^{-15}$ global $\mathrm{CO_2}$ mass-balance relative error);
- **44 linear-elastic incremental Abaqus/Standard plane-strain replays** across hanging-wall injection with footwall pressure relief (`B00`, $\Delta p_B = -1.50\,\mathrm{MPa}$), pure injection (`C2`), injection-rate variants (`M1`, `M2`), fault-core permeability variants (`M3`, `M4`), three reverse-fault dips ($45^\circ$, $60^\circ$, $75^\circ$), four-fold mesh refinement (`70,846` elements with a `4.0 m` reservoir plume corridor), and realistic `1500 m`-depth supercritical $\mathrm{CO_2}$ viscosity (`V01`, $\mu_n = 0.06\,\mathrm{mPa\cdot s}$);
- **12 re-equilibrated compressional reverse-fault geostress evaluations** ($K_0 = 1.50$ across $60^\circ$ and $45^\circ$ meshes);
- **2 nonlinear Abaqus Surface-to-Surface Coulomb frictional contact verifications** ($\mu_f = 0.50, c = 0$, 290 split interface nodes);
- **Publication vector figures**: all **10 main figures (`Fig. 1`–`Fig. 10`)** and **3 supplementary figures (`Fig. S1`–`Fig. S3`)**.

## Repository structure

- `tables/`: 35 machine-readable CSV tables covering interval metrics, along-fault profiles, smooth fault-core centerline and cross-core wall envelopes, three-dip audits, four-fold mesh-independence comparisons, supercritical viscosity (`V01`), compressional geostress ($K_0 = 1.50$), Coulomb frictional contact summaries, 1 kPa continuous threshold scans, and 27-member geometric partition robustness checks.
- `data/figure_source_2d/`: compressed 2D plotting snapshots (`.npz`) storing processed plotting coordinates and scalar contours (`S_n`, `Delta p_w`, `Delta tau_max`) used solely by the 2D cross-section panels (`Fig. 1a,b`, `Fig. 2`, `Fig. 8`, `Fig. 9a,b`, `Fig. 10a`).
- `figures/`: publication-ready vector PDF and SVG files (`fig01`–`fig10` and `figS01`–`figS03`).
- `scripts/validate_release.py`: verifies table row counts, manuscript headline numerical claims, file-level SHA-256 checksums, and local-path/confidentiality hygiene.
- `scripts/reproduce_all.py`: deterministically regenerates all 10 main figures and 3 supplementary figures into `reproduced_figures/` using strictly relative repository paths.
- `DATA_DICTIONARY.md`: column-level documentation of all CSV tables and 2D plotting snapshots.
- `PUBLIC_PROVENANCE.md`: explicit inclusion/exclusion boundary and structural coordinate definitions.
- `release_validation.json`: machine-readable integrity report and SHA-256 manifest.

## Quick reproduction

Create a clean Python 3.10+ environment and run:

```bash
python -m pip install -r requirements.txt
python scripts/validate_release.py
python scripts/reproduce_all.py
```

All regenerated PDF, SVG, and 220 dpi QA PNG figures are written to `reproduced_figures/` without accessing any external workspace.

## Public records

- **GitHub**: https://github.com/yqma7980/faulted-reservoir-caprock-response-partitioning
- **Zenodo concept / baseline record**: https://doi.org/10.5281/zenodo.22021733
