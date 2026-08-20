# Public provenance and exclusions

## Included

The release contains processed, deterministic outputs used for the manuscript
figures and tables: finite-element centroid geometry, interval-reduced
hydraulic and quasi-static mechanical responses, diagnostic threshold maps,
cross-scenario classifications, and processed fault-profile records.

The SHA-256 columns retained in some processed profile tables identify the
frozen parent operands without revealing local paths or redistributing the
parent simulation assets.

## Excluded

The following are intentionally excluded:

- Abaqus databases, input decks, executables, UEL source, and compiled DLLs;
- raw or confidential project model assets;
- local absolute paths and source manifests containing those paths;
- internal author-approval, governance, debugging, and QA chronology;
- credentials, browser state, and submission-system metadata.

## Transformation

Internal stage labels were replaced with publication-facing descriptions.
Cross-domain states use the final terminology:

- `PRESSURE_QUALIFIED_ONLY`
- `SHEAR_QUALIFIED_ONLY`
- `PRESSURE_SHEAR_COQUALIFIED`
- `PRESSURE_SHEAR_PARTITIONED`
- `UNRESOLVED`

No scientific values, thresholds, or case outcomes were changed.

