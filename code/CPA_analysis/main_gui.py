from __future__ import annotations

import os


os.environ.setdefault("MPLBACKEND", "Agg")
try:
    import matplotlib
    matplotlib.use("Agg", force=True)
except Exception:
    pass


from .batch_analyze_qdots import run_batch
from tif_detection import process_tiff
from .powerlaw.run_powerlaw_analysis import analyze_gui_powerlaw_runs
from . import main_gui_base as _BASE_MAIN


class MainApp(_BASE_MAIN.MainApp):
    def _build_widgets(self):
        super()._build_widgets()
        self.analyze_probability_density = _BASE_MAIN.tk.BooleanVar(value=False)
        self.run_powerlaw_analysis = _BASE_MAIN.tk.BooleanVar(value=False)
        self.powerlaw_frame_time = _BASE_MAIN.tk.StringVar(value="0.1")
        self.powerlaw_t_min_on = _BASE_MAIN.tk.StringVar(value="4")
        self.powerlaw_t_min_off = _BASE_MAIN.tk.StringVar(value="5")

        opt_frame = self.chk_show_plots.master
        opt_frame.columnconfigure(2, weight=1)
        self.chk_probability_density = _BASE_MAIN.ttk.Checkbutton(
            opt_frame,
            text="Analyze probability density",
            variable=self.analyze_probability_density,
        )
        self.chk_probability_density.grid(row=1, column=2, sticky="w", pady=2)

        self.chk_powerlaw = _BASE_MAIN.ttk.Checkbutton(
            opt_frame,
            text="Power-law / CCDF analysis",
            variable=self.run_powerlaw_analysis,
        )
        self.chk_powerlaw.grid(row=2, column=2, sticky="w", pady=2)

        self.powerlaw_params_frame = _BASE_MAIN.ttk.Frame(opt_frame, style="CardInner.TFrame")
        self.powerlaw_params_frame.grid(row=3, column=2, sticky="w", pady=(8, 0))
        _BASE_MAIN.ttk.Label(self.powerlaw_params_frame, text="frame time (s)", style="Body.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        _BASE_MAIN.ttk.Entry(self.powerlaw_params_frame, textvariable=self.powerlaw_frame_time, width=6).grid(
            row=0, column=1, sticky="w", padx=(0, 10)
        )
        _BASE_MAIN.ttk.Label(self.powerlaw_params_frame, text="t_min on", style="Body.TLabel").grid(
            row=0, column=2, sticky="w", padx=(0, 6)
        )
        _BASE_MAIN.ttk.Entry(self.powerlaw_params_frame, textvariable=self.powerlaw_t_min_on, width=6).grid(
            row=0, column=3, sticky="w", padx=(0, 10)
        )
        _BASE_MAIN.ttk.Label(self.powerlaw_params_frame, text="t_min off", style="Body.TLabel").grid(
            row=0, column=4, sticky="w", padx=(0, 6)
        )
        _BASE_MAIN.ttk.Entry(self.powerlaw_params_frame, textvariable=self.powerlaw_t_min_off, width=6).grid(
            row=0, column=5, sticky="w")

        self.troubleshoot_bic_weight = _BASE_MAIN.tk.BooleanVar(value=False)
        self.chk_troubleshoot_bic = _BASE_MAIN.ttk.Checkbutton(
            self.dirs_frame,
            text="Troubleshoot BIC model weight",
            variable=self.troubleshoot_bic_weight,
        )
        self.chk_troubleshoot_bic.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self._remove_noise_controls()

    def _remove_noise_controls(self):
        if not hasattr(self, "noise_frame") or self.noise_frame is None:
            return

        keep = getattr(self, "chk_track_drift", None)
        for child in list(self.noise_frame.winfo_children()):
            if child is keep:
                continue
            child.destroy()

        self.noise_frame.configure(text="TIFF Options")
        self._on_mode_change()

    def _on_mode_change(self):
        super()._on_mode_change()
        if not hasattr(self, "noise_frame") or self.noise_frame is None:
            return

        mode = self.mode.get()
        powerlaw_widgets = [
            getattr(self, "chk_powerlaw", None),
            getattr(self, "powerlaw_params_frame", None),
        ]
        for widget in powerlaw_widgets:
            if widget is None:
                continue
            if mode in {"exp_csv", "exp_tiff"}:
                widget.grid()
            else:
                widget.grid_remove()

        chk_troubleshoot_bic = getattr(self, "chk_troubleshoot_bic", None)
        if chk_troubleshoot_bic is not None:
            if mode == "exp_csv":
                chk_troubleshoot_bic.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))
            else:
                chk_troubleshoot_bic.grid_remove()

        if mode == "exp_tiff":
            self.noise_frame.grid()
            if hasattr(self, "chk_track_drift"):
                self.chk_track_drift.grid()
        else:
            self.noise_frame.grid_remove()

    def _get_analysis_config(self) -> dict | None:
        try:
            cp_tolerance = max(0, int(self.cp_tolerance.get()))
        except (TypeError, ValueError):
            self._show_warning("Invalid CP tolerance", "CP tolerance must be a non-negative integer.")
            return None

        run_powerlaw = bool(self.run_powerlaw_analysis.get())
        powerlaw_frame_time = 0.1
        powerlaw_t_min_on = 4.0
        powerlaw_t_min_off = 5.0
        if run_powerlaw:
            try:
                powerlaw_frame_time = float(self.powerlaw_frame_time.get())
                powerlaw_t_min_on = float(self.powerlaw_t_min_on.get())
                powerlaw_t_min_off = float(self.powerlaw_t_min_off.get())
            except (TypeError, ValueError):
                self._show_warning("Invalid power-law settings", "Frame time and t_min values must be numeric.")
                return None

            if powerlaw_frame_time <= 0.0 or powerlaw_t_min_on <= 0.0 or powerlaw_t_min_off <= 0.0:
                self._show_warning("Invalid power-law settings", "Frame time and t_min values must be positive.")
                return None

        return {
            "has_truth": bool(self.has_truth.get()),
            "has_time": bool(self.has_time.get()),
            "use_em": True,
            "show_plots": bool(self.show_plots.get()),
            "run_benchmarks": bool(self.run_benchmarks.get()),
            "cp_tolerance": cp_tolerance,
            "save_benchmarks": bool(self.save_benchmarks.get()),
            "tif_csv_dir": self.tif_csv_dir.get().strip() or "tif_csv",
            "batch_out_dir": self.batch_out_dir.get().strip() or "batch_results",
            "track_tiff_drift": bool(self.track_tiff_drift.get()),
            "analyze_probability_density": bool(self.analyze_probability_density.get()),
            "run_powerlaw_analysis": run_powerlaw,
            "powerlaw_frame_time": powerlaw_frame_time,
            "powerlaw_t_min_on": powerlaw_t_min_on,
            "powerlaw_t_min_off": powerlaw_t_min_off,
            "troubleshoot_bic_weight": bool(getattr(self, "troubleshoot_bic_weight", False).get())
            if hasattr(getattr(self, "troubleshoot_bic_weight", None), "get") else False,
        }

    def _run_powerlaw_if_requested(self, summary: dict, config: dict) -> str:
        if not config.get("run_powerlaw_analysis", False):
            return ""
        if self._stop_requested or summary.get("stopped", False):
            return "\n\nPower-law analysis skipped because the batch run was stopped."

        run_root = summary.get("run_root")
        if not run_root:
            return "\n\nPower-law analysis skipped: batch output folder was not reported."

        analysis_dir = os.path.join(run_root, "analysis")
        print(f"[Power-law] Running analysis -> '{analysis_dir}'")
        self._call_on_ui(self.progress_text.set, "Running power-law analysis...")

        result = analyze_gui_powerlaw_runs(
            [run_root],
            output_dir=analysis_dir,
            t_min_on=config["powerlaw_t_min_on"],
            t_min_off=config["powerlaw_t_min_off"],
            frame_time=config["powerlaw_frame_time"],
        )
        if result.get("status") == "no_dwells":
            summary["powerlaw_output_dir"] = analysis_dir
            return (
                "\n\nPower-law analysis skipped: CPA produced no eligible "
                "on/off dwell rows."
            )
        paths = result.get("paths", {}) if isinstance(result, dict) else {}
        summary["powerlaw_output_dir"] = analysis_dir
        summary["powerlaw_paths"] = paths

        ccdf_path = paths.get("ccdf_model_fits_png") or paths.get("ccdf_model_fits_plot") or "not generated"
        return (
            "\n\nPower-law analysis complete."
            f"\nPower-law outputs saved under:\n{os.path.abspath(analysis_dir)}"
            f"\nCCDF plot:\n{os.path.abspath(ccdf_path) if ccdf_path != 'not generated' else ccdf_path}"
        )

    def _run_experimental_csv(self, csv_path: str, config: dict):
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV file not found:\n{csv_path}")

        out_dir = config["batch_out_dir"]
        print(f"[Experimental CSV] {csv_path} -> batch results in '{out_dir}'")

        summary = run_batch(
            input_path=csv_path,
            out_dir=out_dir,
            has_truth=config["has_truth"],
            has_time=config["has_time"],
            use_em=config["use_em"],
            plots_dir=None,
            show_plots=False,
            max_dots_per_file=None,
            no_header=False,
            experimental=True,
            show_bic_weight_in_plot=config["troubleshoot_bic_weight"],
            analyze_probability_density=config["analyze_probability_density"],
            progress_cb=self._progress_callback,
            stop_cb=self._stop_flag,
            plot_cb=self._plot_callback if config["show_plots"] else None,
        )
        powerlaw_text = self._run_powerlaw_if_requested(summary, config)
        summary_text = self._format_batch_summary(summary)

        if self._stop_requested or summary.get("stopped", False):
            self._show_info(
                "Experimental CSV analysis stopped",
                f"Stopped batch analysis of experimental CSV:\n{csv_path}\n\n"
                f"{summary_text}\n\n"
                f"{powerlaw_text}\n\n"
                f"Partial results saved under:\n{os.path.abspath(out_dir)}",
            )
        else:
            title = "Experimental CSV analysis complete"
            if summary.get("failed", 0):
                title = "Experimental CSV analysis completed with errors"
            self._show_info(
                title,
                f"Finished batch analysis of experimental CSV:\n{csv_path}\n\n"
                f"{summary_text}\n\n"
                f"{powerlaw_text}\n\n"
                f"Results saved under:\n{os.path.abspath(out_dir)}",
            )

    def _run_experimental_tiff(self, tif_path: str, config: dict):
        if not os.path.isfile(tif_path):
            raise FileNotFoundError(f"TIFF file not found:\n{tif_path}")

        base = os.path.splitext(os.path.basename(tif_path))[0]
        tif_csv_dir = config["tif_csv_dir"]
        out_dir = config["batch_out_dir"]

        print(f"[Experimental TIFF] Processing '{base}' into CSV in '{tif_csv_dir}' ...")
        csv_path = process_tiff(
            tif_path=tif_path,
            out_dir=tif_csv_dir,
            include_time=config["has_time"],
            drift_correct=config["track_tiff_drift"],
        )
        print(f"[Experimental TIFF] Created CSV: {csv_path}")

        print(f"[Experimental TIFF] Running batch analysis -> '{out_dir}'")
        summary = run_batch(
            input_path=csv_path,
            out_dir=out_dir,
            has_truth=config["has_truth"],
            has_time=config["has_time"],
            use_em=config["use_em"],
            plots_dir=None,
            show_plots=False,
            max_dots_per_file=None,
            no_header=False,
            experimental=True,
            analyze_probability_density=config["analyze_probability_density"],
            progress_cb=self._progress_callback,
            stop_cb=self._stop_flag,
            plot_cb=self._plot_callback if config["show_plots"] else None,
        )
        powerlaw_text = self._run_powerlaw_if_requested(summary, config)
        summary_text = self._format_batch_summary(summary)

        if self._stop_requested or summary.get("stopped", False):
            self._show_info(
                "Experimental TIFF analysis stopped",
                f"Stopped batch analysis of experimental TIFF:\n{csv_path}\n\n"
                f"{summary_text}\n\n"
                f"{powerlaw_text}\n\n"
                f"Partial results saved under:\n{os.path.abspath(out_dir)}",
            )
        else:
            title = "Experimental TIFF analysis complete"
            if summary.get("failed", 0):
                title = "Experimental TIFF analysis completed with errors"
            self._show_info(
                title,
                f"Finished experimental analysis from TIFF:\n{tif_path}\n\n"
                f"CSV written to:\n{os.path.abspath(csv_path)}\n\n"
                f"{summary_text}\n\n"
                f"{powerlaw_text}\n\n"
                f"Batch results saved under:\n{os.path.abspath(out_dir)}",
            )


if __name__ == "__main__":
    app = MainApp()
    app.mainloop()
