# CPA Quantum-Dot Analysis

The GUI supports the complete experimental workflow:

```text
TIFF stack
  -> emitter detection and trace extraction
  -> change-point and state analysis
  -> on/off dwell extraction
  -> power-law fitting and CCDF plots
```

## Run The GUI

From the repository root:

```bash
python launch_gui.py
```

For a complete TIFF run, select **Experimental TIFF**, choose a `.tif` or
`.tiff` file, enable **Power-law / CCDF analysis**, and run the analysis. The
drift option translates the extraction weights; it does not interpolate the
image data.

## Source Layout

```text
code/
├── CPA_analysis/       CPA, GUI, dwell, power-law, and CCDF modules
└── tif_detection/      TIFF emitter finder and CPA trace-export adapter

publication_plots/      Recreate selected per-dot publication figures
research/powerlaw/      Research notebooks and one-off plotting scripts
tests/                  Unit and end-to-end workflow tests
```

`launch_gui.py` and `notebook_analysis.py` remain at the repository root as
stable user entry points. Internal command-line modules should be run as
packages, for example:

```bash
PYTHONPATH=code python -m CPA_analysis.batch_analyze_qdots --help
PYTHONPATH=code python -m CPA_analysis.powerlaw.run_powerlaw_analysis --help
```

## TIFF Outputs

The TIFF stage writes these files to the GUI's **TIFF to CSV folder**:

- `<name>.csv`: frame-by-frame traces consumed by CPA
- `<name>_emitters.csv`: coordinates, fit results, quality flags, and trace QC
- `<name>_emitters.png`: accepted and rejected emitter overlay

The batch stage writes one run folder under **Batch results folder**. When CCDF
analysis is enabled, final tables and figures are under that run's `analysis/`
directory, including `ccdf_model_fits.pdf` and `ccdf_model_fits.png`.

TIFF detector and CPA numerical defaults are configured in
`analysis_parameters.txt`.

## Publication Plots

After CPA analysis, recreate selected dot plots without rerunning CPA:

```bash
python publication_plots/plot_cpa_publication.py \
  path/to/csv_data/dot_2_plot_data.csv
```

Publication figures default to `data/publication/`.
