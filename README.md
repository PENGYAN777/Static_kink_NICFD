# Data and code for the JFM kink-mode study

> **v2.0.0**: the JFM resubmission data (real-fluid compound branch and high-$s$ stability windows) are in [`JFM_resubmission_2026/`](JFM_resubmission_2026/README.md). Tag `v1.0.1` remains the original static Part I release.

This repository contains the data, Python scripts and final figure files for the
JFM manuscript "Nonlinear kink modes of the Kelvin--Helmholtz instability in
BZT fluids: rarefaction shocks and fan-family branches" (static Part I).

The repository is a self-contained snapshot of the working layout under
`w2/`, `w3/`, `w4b/`, `w4c/` and `w5/`, so the relative imports used by the
scripts remain valid.

## Version

- Repository: `https://github.com/PENGYAN777/Static_kink_NICFD`
- Tag: `v1.0.1`

## Figure and table map

| manuscript item | source |
|---|---|
| Fig. 1 (schematic) | `figures/fig1_schematic.pdf` (and `.tex`) |
| Fig. 2 (both-rarefaction branch) | `figures/fig2_branch_topology.png`; data in `w4b/figures/` |
| Fig. 3 (onset scaling) | `figures/fig3_onset_scaling.png`; data in `w4c/figures/W4c_onset_validation.csv` |
| Fig. 4 (linear neutral curve) | `figures/fig3_sbif.png`; normal-form data in `w4c/figures/` |
| Fig. 5 (fan-family pressure parity) | `figures/W5_fig5_pressure_matching.png`; data in `w4c/figures/W4c_pressure_matching.csv` |
| Fig. 6 (D5/D6 both-rarefaction domains) | `figures/fig4_domains_both.png`; data in `w4b/figures/W4b_D6_domain_fine.csv`, `W4b_D5_domain_fine.csv` |
| Fig. 7 (D5/D6 fan-family domain) | `figures/fig7_fan_domain.png`; data in `w4c/figures/W4c_realfan_domain.csv` |
| Table 1 (BZT states) | `reduced_states.csv` |
| Table 2 (vdW model-level summary) | derived from the W4b/W4c data and `w4c/figures/W4c_pressure_matching.csv` |
| Table 3 (real-fluid validation counts) | `W4b_realfuild_validation.csv` (42 points), `W4c_realfan_domain.csv` (36 points) |

Some manuscript figures are assembled from the data in the `w4b/`, `w4c/` and
`w5/` directories; the final display files are included in `figures/` for
reference.

## Main data

- Both-rarefaction branch and real-fluid domains: `w4b/figures/W4b_realfuild_validation.csv`, `W4b_domain_scan_fine.csv`, `W4b_D6_domain_fine.csv`, `W4b_D5_domain_fine.csv`.
- Onset validation and normal-form data: `w4c/figures/W4c_onset_validation.csv`, `W4c_cubic_validation.csv`.
- Fan-family validation and pressure matching: `w4c/figures/W4c_realfan_domain.csv`, `W4c_pressure_matching.csv`; `w4b/figures/W4b_realfan_2d.csv`.
- Compound model-level branch: `w4b/figures/W4b_compound_2d.csv`, `W4b_arclength_compound.csv`.

## Main code

- `w2/general_eos/code/`: EOS wrappers and general wave curves.
- `w3/code/`: model-level controls.
- `w4b/code/`: both-shock, fan-family and compound solvers and continuation.
- `w4c/code/`: normal-form, pressure-matching and onset scripts.
- `w5/code/`: paper figure generation (`make_w5_figs.py`, `make_w5_fig5.py`).

## Environment

```text
Python 3.14
numpy 2.4.6
scipy 1.18.0
matplotlib 3.11.0
CoolProp 8.0.0
```

Install with `python -m pip install -r requirements.txt`. The scripts use
relative paths and should be run from their respective `code/` directories.

## Licensing and citation

Code is released under the MIT License (`LICENSE`); data are released under
CC-BY-4.0 (`LICENSE-DATA`). Citation metadata are in `CITATION.cff`. If you
use the data or code, please cite the JFM manuscript and this repository.

