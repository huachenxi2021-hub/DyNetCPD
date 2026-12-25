# DyNetCPD

**Dynamic network change-point detection for resting-state fMRI**

Research code accompanying the manuscript *Change-point detection in dynamic functional connectivity: A network-based framework for linking brain network stability to clinical diagnosis*.

DyNetCPD constructs dynamic functional connectivity networks from sliding-window correlations, summarises them using average connectivity strength, weighted clustering coefficient and global efficiency, and applies change-point detection to these network-level time series. The manuscript also investigates participant-level brain network stability using longest stable segments and Cox regression.

## Repository structure

| Directory | Contents |
| --- | --- |
| `core/` | Network construction, graph summaries, change-point detection, evaluation metrics and DCD/DCR baseline implementations |
| `simulations/models/` | Global, module-specific and hub-specific network generators and ROI simulation helper |
| `simulations/experiments/` | Refined network and ROI simulation drivers |
| `simulations/legacy/` | Earlier numbered scenarios, baseline experiments and alternative drivers |
| `simulations/figures/` | Simulation visualisations |
| `fmri/preprocessing/` | Dataset access, data preparation and exploration |
| `fmri/group_analysis/` | Group-level extraction and change-point analysis |
| `fmri/figures/` | Real-data figure scripts |
| `examples/` | Individual-subject examples and bootstrap experiments |
| `data/`, `outputs/` | Local inputs and outputs (excluded from version control) |

## Getting started

Create an isolated Python environment:

```bash
python -m venv .venv
```

Activate it on macOS/Linux with `source .venv/bin/activate` or on Windows PowerShell with `.venv\Scripts\Activate.ps1`, then:

```bash
python -m pip install -r requirements.txt
python run.py --list
python -m unittest discover -s tests
```

The dependency list is inferred from source imports. Exact versions and the original environment were not included in the supplied materials.

## Simulation studies

The primary candidates for the manuscript's network simulation and ROI simulation studies are the following scripts. The launcher preserves the original imports and runs scripts in isolated subprocesses, with relative outputs written to `outputs/`.

```bash
python run.py simulations/experiments/polishrunglobal.py
python run.py simulations/experiments/polishrunmodule.py
python run.py simulations/experiments/polishrunhub.py
python run.py simulations/experiments/polishsim_from_roi_global.py
python run.py simulations/experiments/polishsim_from_roi_module.py
python run.py simulations/experiments/polishsim_from_roi_hub.py
```

These are full experiment drivers and may take a long time. Confirm settings, seeds and final paper table correspondence before using them for formal replication.

## fMRI application

The data application uses OpenNeuro dataset [DS000030](https://openneuro.org/datasets/ds000030). See [workflow and limitations](docs/WORKFLOW.md) for setup and the likely processing sequence. Subject-level data, participant metadata and saved results are not distributed in this repository.

## Scope and reproducibility

This is an organised research snapshot, not a fully verified reproduction package. The supplied Python scripts have been preserved byte-for-byte, including original parameters and file names. They can retain machine-specific paths, exploratory code, duplicate in-file definitions or inconsistent comments. The Cox/LSS downstream analysis script is not identifiable in the supplied code and is not recreated here. No published license or software version has been assumed.

Keep the repository private pending author review and confirmation of data-sharing and licensing requirements.
