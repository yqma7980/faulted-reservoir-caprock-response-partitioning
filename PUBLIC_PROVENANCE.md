# Public provenance and confidentiality boundary (v2.0.0)

## Included (non-core processed research outputs)

This public archive provides all processed numerical tables, figure-source arrays, publication vector figures (`Fig. 1`--`Fig. 10` and `Fig. S1`--`Fig. S3`), and standalone relative-path Python plotting and verification scripts (`scripts/reproduce_all.py`, `scripts/validate_release.py`) needed to audit and reproduce every table and figure in the manuscript.

Structural coordinate convention (consistent throughout all v2.0.0 scripts, figures, and tables):
- The reverse fault dips leftward (`x_f(y) = 1500 + (y - 450)/tan(theta)`, burial depth `D = 2000 m - y in [1000, 2000] m`);
- Left uplifted block (`50 m` reverse throw) = **hanging wall** (`Well A`, `CO2` injection at `(x, D) = (1003, 1545) m`);
- Right block = **footwall** (`Well B`, hydrostatic-anchored pressure relief `Delta p_B = -1.50 MPa` at `(x, D) = (1992, 1595) m`).

## Excluded (proprietary/core solver assets)

In accordance with project confidentiality and software boundaries, the following assets are intentionally excluded:
- Core coupled two-phase finite-element/finite-volume flow solver modules, Newton-Raphson transport kernels, and internal engineering contract YAML packages;
- Raw Abaqus/Standard input decks (`.inp`), output databases (`.odb`), geostatic rebalance driver scripts, UEL subroutines, and Gmsh mesh-generation pipelines;
- Local workstation/server absolute paths, internal audit ledgers, and submission-portal files.
