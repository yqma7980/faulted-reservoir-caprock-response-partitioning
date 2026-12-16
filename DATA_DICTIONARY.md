# Data dictionary (v2.0.0)

## 1. Summary and profile CSV tables (`tables/`)

- `routeA_all_interval_metrics.csv`, `routeA_all_timeline.csv`: complete interval-mean and length-integrated positive overpressure (`dpw_pos_*`), equivalent Biot pressure (`dpeq_pos_*`), shear traction magnitude (`abs_dtau_*`), signed shear (`signed_dtau_*`), and positive Mohr-Coulomb stability-margin loss (`lm_mu070_*`) across `B00`, `C2`, `M1`--`M4`, `G01`, `G02`, and `B00_fine`.
- `F03_nominal_hydraulic_response.csv`, `Nominal_Mechanical_Response.csv`, `F05_nominal_cross_domain_timeline.csv`: eight-checkpoint (`30 d` to `5 yr + 90 d`) hydraulic, mechanical, and target-window cross-domain timeline summaries for the `60 deg` pressure-relief baseline (`B00`).
- `Profile_Source_8cp.csv`, `b00_fine_along_fault_profiles_5m.csv`: `5 m` bin area-weighted along-fault profiles across burial depths `D = 1300--1800 m` (`S_T`, `S_C`, `S_R`, `S_L`) on the nominal (`17,160` elements) and four-fold refined (`70,846` elements) meshes.
- `smooth_fault_centerline_and_wall_envelopes.csv`: exact fault-core geometric centerline (`Delta x = 9.00 m`) wetting-pressure profiles alongside hanging-wall (`Delta x = 8.00 m`) and footwall (`Delta x = 10.00 m`) cross-core pressure envelopes.
- `c2_norelief_vs_relief_comparison.csv`, `c2_norelief_vs_relief_timeline.csv`, `m0_m4_cross_scenario_audit.csv`: pure-injection (`C2`) versus footwall pressure-relief (`B00`) and operational rate/permeability (`M1`--`M4`) comparisons.
- `three_dip_interval_metrics.csv`, `three_dip_timeline.csv`, `three_dip_lower_control_audit.csv`: `45 deg` (`G01`), `60 deg` (`B00`), and `75 deg` (`G02`) reverse-fault dip comparisons and four-interval `S_L` audits.
- `mesh_independence_comparison.csv`: four-fold mesh-refinement relative differences across `30 d`, `1 yr`, `5 yr`, and `5 yr + 90 d`.
- `v01_viscosity_interval_metrics.csv`, `v01_viscosity_timeline.csv`, `v01_viscosity_profiles_5m.csv`, `v01_viscosity_verification_gates.csv`: realistic `1500 m`-depth supercritical `CO2` viscosity (`mu_n = 0.06 mPa s`) results under relief (`V01-B00`) and pure injection (`V01-C2`).
- `k0_compressional_interval_metrics.csv`, `k0_compressional_timeline.csv`, `k0_compressional_profiles_5m.csv`: re-equilibrated compressional reverse-fault geostress (`K_0 = 1.50`) versus relaxed (`K_0 = nu/(1-nu)`) stability evaluations across `60 deg` and `45 deg`.
- `c2_frictional_contact_interval_summary.csv`, `c2_frictional_contact_profiles.csv`: nonlinear Abaqus Surface-to-Surface Coulomb frictional contact (`mu_f = 0.50, c = 0`, 290 split interface nodes) shear tractions, contact pressures, friction utilization, and pre-yield elastic tangential contact displacements (`|Delta u_s|`).
- `continuous_threshold_1kpa_scan.csv`, `continuous_threshold_20_120kpa.csv`, `geometric_27_partition_robustness.csv`, `geometric_27_partition_summary.csv`, `partition_27_robustness.csv`, `dominance_lead_sensitivity.csv`, `friction_mu_sensitivity.csv`, `pw_vs_peq_parity.csv`, `lower_control_4interval_audit.csv`: diagnostic threshold, 27-partition geometry, dominance-lead, friction-strength, and `Delta p_w == Delta p_eq` parity verifications.
- `routeA_flow_gates.csv`, `routeA_mechanics_gates.csv`: global mass-balance relative errors, step/cutback counts, and Abaqus global force-balance and virtual-work residuals.

## 2. Processed 2D figure-source arrays (`data/figure_source_2d/*.npz`)

Each compressed NumPy archive stores processed 2D plotting arrays (`x`, `d`, `triangles`, `sn`, `dpw_kpa`, `dtau_kpa`, `fault_segs`, `strata_segs`, `seal_verts`, `well_a`, `well_b`) required to render the 2D panels in `Fig. 1`, `Fig. 2`, `Fig. 8`, `Fig. 9`, and `Fig. 10` without redistributing raw simulation meshes or solver files.
