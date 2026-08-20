# Data dictionary

## Figure-source tables

- `figure_01_geometry_elements.csv`: element centroids, areas, geological
  labels, and depth below the model top.
- `figure_02_workflow.csv`: nodes and edges of the sequential one-way route.
- `figure_03_hydraulic_response.csv`: interval means and contribution
  fractions for positive wetting-pressure increments.
- `figure_04_mechanical_response.csv`: interval means and contributions for
  signed-shear and stability-margin-loss diagnostics.
- `figure_05_cross_domain_timeline.csv`: nominal checkpoint assignments.
- `figure_06_threshold_partition_counts.csv`: state counts by threshold.
- `figure_06_threshold_patterns.csv`: threshold-specific temporal patterns.

## Processed profiles

Profile files contain one row per sampled fault element and checkpoint. The
primary coordinates are `x_m`, `y_m`, along-fault `s_m`, and normal `n_m`.
Fields with the `reference_` prefix define the prescribed reference state;
fields with the `delta_` prefix are differences from that state.

## Tables

Tables 6-11 contain the lower-segment inclusion audit, mean-versus-integral
leader audit, wetting-pressure versus equivalent-pressure comparison,
continuous threshold map, partition-definition robustness, and cross-scenario
audit. Units are encoded in column names where needed.

