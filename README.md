# New MATLAB-Parameter Workflow

This workflow is self-contained under `new/`. It includes the GUI, plotting, CSV, TIFF, CP, AH, benchmark, EM, and BIC code needed to run the analysis without importing from `old/`.

Tune non-GUI analysis constants in:

```text
new/analysis_parameters.txt
```

That file documents every user-tunable centralized value, what it affects, and which new module reads it. Safety-only numerical constants such as epsilon floors and the EM iteration cap are kept inside the code because they are not normal analysis knobs.

These pieces are overridden in `new/code`:

- `analysis_params.py`: reads `new/analysis_parameters.txt`.
- `findcp.py`: uses parameter-file values for CP error level and CP spacing.
- `EMclusterN.py`: calculates EM parameters like `matlab_code_and_publication/GaussianEMBIC/EMclusterN.m`.
- `cpbic_analysis.py`: keeps the old workflow API but routes parameter estimation through the MATLAB-style EM implementation.
- `BICtestN.py`: uses parameter-file values for max tested states and numerical floor.
- `tif_dot_detection.py`: uses parameter-file defaults for TIFF particle detection and extraction.
- `batch_analyze_qdots.py`: preserves batch output behavior while calling the MATLAB-style analysis directly.
- `main_gui.py`: reuses the old GUI workflow but removes the old experimental noise controls.

Run the GUI with:

```bash
python new/launch_gui.py
```

Run command-line modules with `new/code` before `old/code` on `PYTHONPATH`, for example:

```bash
PYTHONPATH="new/code:old/code" python -m batch_analyze_qdots --csv path/to/input.csv
```

The new workflow does not expose or apply the old experimental noise controls because the goal is to match the MATLAB parameter calculation.
