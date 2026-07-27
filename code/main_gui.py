from __future__ import annotations

import importlib.util
import os


os.environ.setdefault("MPLBACKEND", "Agg")
try:
    import matplotlib
    matplotlib.use("Agg", force=True)
except Exception:
    pass


THIS_DIR = os.path.dirname(os.path.abspath(__file__))

from batch_analyze_qdots import run_batch
from tif_dot_detection import process_one


def _load_main_gui_base():
    path = os.path.join(THIS_DIR, "main_gui_base.py")
    spec = importlib.util.spec_from_file_location("_base_main_gui", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load old GUI from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_BASE_MAIN = _load_main_gui_base()


class MainApp(_BASE_MAIN.MainApp):
    def _build_widgets(self):
        super()._build_widgets()
        self.analyze_probability_density = _BASE_MAIN.tk.BooleanVar(value=False)
        opt_frame = self.chk_show_plots.master
        opt_frame.columnconfigure(2, weight=1)
        self.chk_probability_density = _BASE_MAIN.ttk.Checkbutton(
            opt_frame,
            text="Analyze probability density",
            variable=self.analyze_probability_density,
        )
        self.chk_probability_density.grid(row=1, column=2, sticky="w", pady=2)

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
            "troubleshoot_bic_weight": bool(getattr(self, "troubleshoot_bic_weight", False).get())
            if hasattr(getattr(self, "troubleshoot_bic_weight", None), "get") else False,
        }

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
        summary_text = self._format_batch_summary(summary)

        if self._stop_requested or summary.get("stopped", False):
            self._show_info(
                "Experimental CSV analysis stopped",
                f"Stopped batch analysis of experimental CSV:\n{csv_path}\n\n"
                f"{summary_text}\n\n"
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
                f"Results saved under:\n{os.path.abspath(out_dir)}",
            )

    def _run_experimental_tiff(self, tif_path: str, config: dict):
        if not os.path.isfile(tif_path):
            raise FileNotFoundError(f"TIFF file not found:\n{tif_path}")

        base = os.path.splitext(os.path.basename(tif_path))[0]
        input_dir = os.path.dirname(tif_path) or "."
        tif_csv_dir = config["tif_csv_dir"]
        out_dir = config["batch_out_dir"]

        print(f"[Experimental TIFF] Processing '{base}' into CSV in '{tif_csv_dir}' ...")
        csv_path = process_one(
            name=base,
            input_dir=input_dir,
            out_dir=tif_csv_dir,
            with_header=True,
            include_time=config["has_time"],
            track_drift=config["track_tiff_drift"],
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
        summary_text = self._format_batch_summary(summary)

        if self._stop_requested or summary.get("stopped", False):
            self._show_info(
                "Experimental TIFF analysis stopped",
                f"Stopped batch analysis of experimental TIFF:\n{csv_path}\n\n"
                f"{summary_text}\n\n"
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
                f"Batch results saved under:\n{os.path.abspath(out_dir)}",
            )


if __name__ == "__main__":
    app = MainApp()
    app.mainloop()
