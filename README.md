# Fault-response partitioning data and code

This archive supports the manuscript:

> Spatiotemporal partitioning of hydraulic and quasi-static mechanical
> responses along a faulted reservoir-caprock system during and after CO2
> injection

It contains only non-confidential, processed research outputs. Raw Abaqus,
UEL, model, and project-governance files are not included.

## Contents

- `data/figure_source/`: source tables for Figures 1-6.
- `data/processed_profiles/`: processed fault-profile records used in the
  interval and cross-scenario audits.
- `tables/`: machine-readable Tables 1-11 and provenance summaries.
- `figures/`: publication-vector figures used by the manuscript.
- `scripts/reproduce_all.py`: deterministic regeneration of Figures 1-7.
- `scripts/validate_release.py`: release-integrity and scientific-count checks.
- `environment.txt`: tested software environment.
- `release_validation.json`: release validation and file-level SHA-256 checksums.

## Reproduction

Create an isolated Python environment and run:

```text
python -m pip install -r requirements.txt
python scripts/validate_release.py
python scripts/reproduce_all.py
```

Generated files are written to `reproduced_figures/`. The plotting code uses
only relative paths and does not access the original simulation workspace.

## Scientific boundary

The archive supports interval-based postprocessing of a prescribed,
sequential one-way flow-to-mechanics workflow. It does not provide a fully
coupled simulator, a leakage predictor, a fault-reactivation forecast, or a
site-calibrated safety assessment. The threshold maps are diagnostic
sensitivity analyses rather than field detection limits or failure criteria.

## Public records

- GitHub: https://github.com/yqma7980/faulted-reservoir-caprock-response-partitioning
- Zenodo: https://doi.org/10.5281/zenodo.22021733

## License

Code is released under the MIT License. Processed data and figures are
released under Creative Commons Attribution 4.0 International (CC BY 4.0).
