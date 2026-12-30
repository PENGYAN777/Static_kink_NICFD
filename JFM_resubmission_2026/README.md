# Data and code for the JFM resubmission (v2.0.0)

This directory is the data/code release associated with the JFM resubmission

**Real-fluid compound waves and a stability window for nonclassical kink modes in BZT fluids**

It is an additional layer on top of the original static Part I release; the original
`v1.0.1` data remain available at that tag.

## Version

- Repository: `https://github.com/PENGYAN777/Static_kink_NICFD`
- Tag: `v2.0.0`
- Real-fluid EOS: CoolProp HEOS; D5 follows Thol et al. (2019), D6 follows Colonna et al. (2008).

## Contents

### `data/`

- `states.csv` — upstream D5/D6 states used in the paper (one D5 direct state, one unified D6 state, one D5 compound state).
- `real_compound_solutions.csv`, `compound_s_scan.csv`, `supercritical_scan.csv` — single-phase real-fluid compound scans.
- `stable_window.csv`, `contact_scan_s.csv`, `d5_phase_M1.5.csv`, `fan_high_s_contact.csv`, `compound_high_s_contact.csv`, `d5_compound_high_s.csv` — high-s contact/stability-window data.
- `both_branch_data.csv`, `fan_branch_data.csv`, `compound_branch_data.csv` — static branch data used in the summary map.
- `onset_scaling_data.csv`, `fan_pressure_parity.csv` — normal-form validation data.

### `figures/`

Final figure files for the manuscript: geometry, branch topology, onset scaling, linear neutral curve, both-rarefaction branch, fan-family pressure parity, compound branch, static branch map, contact mechanism and combined phase windows.

### `code/`

- `code/stability/` — contact-KHI and stability-window scripts.
- `code/compound/` — real-fluid compound construction and scans.
- `code/figures/` — scripts that generate the figures and summary maps.

## Notes

- The D5 direct state and the D5 compound state are distinct upstream states; D6 is the unified state for all branches.
- All retained states are single phase (phase 5); no two-phase continuation is used.
- The repository is a research data release, not a peer-reviewed software package.

## Figure and table map

| manuscript item | file |
|---|---|
| Fig. 1 (kink geometry) | `figures/fig1_geometry.pdf` |
| Fig. 2 (branch topology) | `figures/fig2_topology.png` |
| Fig. 3 (onset scaling) | `figures/fig3_onset_scaling.png` |
| Fig. 4 (linear neutral curve) | `figures/fig3_sbif.png` |
| Fig. 5 (both-rarefaction branch) | `figures/fig2_both_branch.png` |
| Fig. 6 (fan-family pressure parity) | `figures/fig6_pressure_parity.png` |
| Fig. 7 (compound branch) | `figures/fig7_compound_branch.png` |
| Fig. 8 (static branch map) | `figures/fig8_static_map.png` |
| Fig. 9 (contact mechanism) | `figures/fig9_contact_mechanism.png` |
| Fig. 10 (combined phase windows) | `figures/fig10_phase_windows.png` |
| Table 1 (D5/D6 states) | `data/states.csv` |
| Table 2 (static branch inventory) | `data/both_branch_data.csv`, `data/fan_branch_data.csv`, `data/compound_branch_data.csv` |
| Table 3 (stable windows) | `data/stable_window.csv`, `data/d5_phase_M1.5.csv`, `data/compound_high_s_contact.csv`, `data/d5_compound_high_s.csv` |
