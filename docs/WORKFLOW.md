# Research workflow and verification notes

## Simulation workflow

- Network construction: `simulations/models/polishedsimulation_{global,module,hub}.py`
- Direct network simulations: `simulations/experiments/polishrun*.py`
- ROI simulations: `simulations/experiments/polishsim_from_roi_*.py`
- Summary statistics: `core/extract.py`; change-point detection: `core/cpdmethod.py`
- Performance metrics: `core/measure.py`; baseline methods: `core/methodbaseline.py`
- The numbered legacy scenarios and alternative drivers are retained separately for review. `poblishrunmodule.py` is retained as supplied and is not the primary recommended driver.

## fMRI workflow (inferred)

1. Obtain DS000030 and relevant preprocessed resting-state BOLD derivatives; review `fmri/preprocessing/datadownload.py` and `dataprep.py`.
2. Configure the actual local source and destination paths. The supplied scripts reference Windows D: and E: drives; they will not work unmodified on another machine.
3. Extract DMN average-strength series using `fmri/group_analysis/gen_groupdataDMN_s.py`.
4. Detect change points and link participant covariates using `fmri/group_analysis/gen_groupdataDMN_scpd.py`. It requires the preceding output and a local `participants.tsv`.
5. Review `fmri/figures/` for real-data visualisations. The similarly named non-DMN extraction and group scripts are retained as alternate workflows.
6. The manuscript's downstream LSS/Cox regression and sensitivity analysis code is not identifiable in this archive; supply that code separately before claiming complete reproduction.

To run any configured script, use `python run.py path/to/script.py`. For scripts reading relative inputs, use `--cwd data` (or a local working folder containing those inputs). Verify the output paths first; files with absolute paths ignore this working-directory setting. The data download script may request substantial data; inspect it before running.

## Changes and quality checks

- The more complete supplied `run_net/` folder is the primary source.
- All non-empty Python scripts from it are preserved exactly (no scientific parameter or algorithm changes).
- Old copula experiments, earlier DS000030 code, notebook checkpoints, editor settings, prior results, participant metadata and empty stubs remain in a separate private archive. Compiled Python caches were excluded.
- `simulation_case7.py` and `polishedsimulation_module.py` contain repeated definitions in the original; they need scientific review before consolidation.
- Some comments may not match the implementation: e.g., the polished global simulator docstring refers to two change points, while its current implementation generates one.
- Full simulation results, real-data results and paper-level numerical reproducibility have not been independently validated.
- No data, research outputs, manuscript PDF, or research-data license is included in the GitHub-ready code zip.
