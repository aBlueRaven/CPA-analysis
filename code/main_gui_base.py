from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
try:
    import matplotlib
    matplotlib.use("Agg", force=True)
except Exception:
    pass

import threading
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk

from tif_dot_detection import process_one
from analyze_qdots import analyze_qdots
from batch_analyze_qdots import run_batch
from paths import (
    TIF_CSV_DIR,
    BATCH_RESULTS_DIR,
    SIM_RESULTS_DIR,
)

class MainApp(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("Changepoint Analysis – Quantum Dots")
        self.geometry("900x660")
        self.minsize(820, 600)
        self.configure(bg="#f5f7fb")

        # -------- State variables --------
        # Modes: simulated (dot-based), exp_csv (batch from CSV), exp_tiff (TIFF→CSV→batch)
        self.mode = tk.StringVar(value="simulated")
        self.selected_path = tk.StringVar(value="(no file selected)")
        # Benchmark options (used only in simulated/theoretical mode)
        self.run_benchmarks = tk.BooleanVar(value=False)
        self.cp_tolerance = tk.IntVar(value=0)  
        self.save_benchmarks = tk.BooleanVar(value=False)
        # Analysis options
        self.has_truth = tk.BooleanVar(value=True)
        self.has_time = tk.BooleanVar(value=True)
        self.use_em = tk.BooleanVar(value=True)
        self.show_plots = tk.BooleanVar(value=False)
            # Experimental noise model (used only in experimental modes)
        self.noise_scale = tk.DoubleVar(value=1.0)   # multiplicative σ factor
        self.sigma_floor = tk.DoubleVar(value=0.0)   # additive noise floor (intensity units)
        self.track_tiff_drift = tk.BooleanVar(value=False)

        # Experimental paths
        # tif → CSV folder
        self.tif_csv_dir = tk.StringVar(value=TIF_CSV_DIR)
        # batch results folder (levels/change_points/summary + PDFs)
        self.batch_out_dir = tk.StringVar(value=BATCH_RESULTS_DIR)

        # Progress bar state (used in experimental batch modes)
        self.progress_var = tk.IntVar(value=0)
        self.progress_text = tk.StringVar(value="No analysis running")
        self._last_progress = 0

        # Stop flag for cooperative cancellation
        self._stop_requested = False
        self._closing = False
        self._destroyed = False
        self._worker_thread = None
        self._configure_style()
        self._build_widgets()
        self.protocol("WM_DELETE_WINDOW", self._quit_app)

    def _configure_style(self):
        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass

        self.style.configure(".", font=("Segoe UI", 10))
        self.style.configure("App.TFrame", background="#f5f7fb")
        self.style.configure("CardInner.TFrame", background="#ffffff")
        self.style.configure("Card.TLabelframe", background="#ffffff", borderwidth=1, relief="solid")
        self.style.configure("Card.TLabelframe.Label", background="#f5f7fb", foreground="#1f2937", font=("Segoe UI", 10, "bold"))
        self.style.configure("Title.TLabel", background="#f5f7fb", foreground="#111827", font=("Segoe UI", 18, "bold"))
        self.style.configure("Subtitle.TLabel", background="#f5f7fb", foreground="#6b7280", font=("Segoe UI", 10))
        self.style.configure("Body.TLabel", background="#ffffff", foreground="#374151")
        self.style.configure("Hint.TLabel", background="#ffffff", foreground="#6b7280", font=("Segoe UI", 9))
        self.style.configure("TCheckbutton", background="#ffffff", foreground="#374151")
        self.style.configure("TRadiobutton", background="#ffffff", foreground="#374151")
        self.style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 7))
        self.style.configure("Danger.TButton", foreground="#991b1b", font=("Segoe UI", 10, "bold"), padding=(12, 7))
        self.style.configure("TButton", padding=(12, 7))
        self.style.configure("Horizontal.TProgressbar", troughcolor="#e5e7eb", background="#2563eb")

    # ---------------- UI layout ----------------

    def _build_widgets(self):
        main = ttk.Frame(self, padding=(18, 16), style="App.TFrame")
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)

        ttk.Label(main, text="Changepoint Analysis", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            main,
            text="Analyze blinking nanodot traces from simulated CSVs, experimental CSVs, or TIFF stacks.",
            style="Subtitle.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 12))

        mode_frame = ttk.LabelFrame(main, text="Data Source", padding=12, style="Card.TLabelframe")
        mode_frame.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        mode_frame.columnconfigure((0, 1, 2), weight=1)

        ttk.Radiobutton(
            mode_frame, text="Simulated CSV", variable=self.mode, value="simulated",
            command=self._on_mode_change
        ).grid(row=0, column=0, sticky="w", padx=(0, 16))
        ttk.Radiobutton(
            mode_frame, text="Experimental CSV", variable=self.mode, value="exp_csv",
            command=self._on_mode_change
        ).grid(row=0, column=1, sticky="w", padx=(0, 16))
        ttk.Radiobutton(
            mode_frame, text="Experimental TIFF", variable=self.mode, value="exp_tiff",
            command=self._on_mode_change
        ).grid(row=0, column=2, sticky="w")

        file_frame = ttk.LabelFrame(main, text="Input", padding=12, style="Card.TLabelframe")
        file_frame.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        file_frame.columnconfigure(1, weight=1)

        self.browse_button = ttk.Button(file_frame, text="Select CSV", command=self._browse_file)
        self.browse_button.grid(row=0, column=0, padx=(0, 10), sticky="w")
        self.path_label = ttk.Label(file_frame, textvariable=self.selected_path, style="Body.TLabel", anchor="w")
        self.path_label.grid(row=0, column=1, sticky="ew")

        opt_frame = ttk.LabelFrame(main, text="Analysis Options", padding=12, style="Card.TLabelframe")
        opt_frame.grid(row=4, column=0, sticky="ew", pady=(0, 10))
        opt_frame.columnconfigure((0, 1), weight=1)

        self.chk_has_truth = ttk.Checkbutton(opt_frame, text="CSV has truth columns", variable=self.has_truth)
        self.chk_has_truth.grid(row=0, column=0, sticky="w", pady=2)

        self.chk_has_time = ttk.Checkbutton(opt_frame, text="First column is time", variable=self.has_time)
        self.chk_has_time.grid(row=0, column=1, sticky="w", pady=2)

        self.chk_use_em = ttk.Checkbutton(
            opt_frame,
            text="Use EM state estimation (required)",
            variable=self.use_em,
            state="disabled",
        )
        self.chk_use_em.grid(row=1, column=0, sticky="w", pady=2)

        self.chk_show_plots = ttk.Checkbutton(opt_frame, text="Show plots interactively", variable=self.show_plots)
        self.chk_show_plots.grid(row=1, column=1, sticky="w", pady=2)

        self.chk_benchmark = ttk.Checkbutton(
            opt_frame, text="Run benchmarks against truth columns", variable=self.run_benchmarks
        )
        self.chk_benchmark.grid(row=2, column=0, sticky="w", pady=2)

        self.chk_save_bench = ttk.Checkbutton(opt_frame, text="Save benchmark CSVs", variable=self.save_benchmarks)
        self.chk_save_bench.grid(row=2, column=1, sticky="w", pady=2)

        self.cp_frame = ttk.Frame(opt_frame, style="CardInner.TFrame")
        self.cp_frame.grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.lbl_cp_tol = ttk.Label(self.cp_frame, text="CP tolerance (frames):", style="Body.TLabel")
        self.lbl_cp_tol.grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.spn_cp_tol = tk.Spinbox(self.cp_frame, from_=0, to=100, width=6, textvariable=self.cp_tolerance)
        self.spn_cp_tol.grid(row=0, column=1, sticky="w")

        self.dirs_frame = ttk.LabelFrame(main, text="Experimental Output", padding=12, style="Card.TLabelframe")
        self.dirs_frame.grid(row=5, column=0, sticky="ew", pady=(0, 10))
        self.dirs_frame.columnconfigure(1, weight=1)

        ttk.Label(self.dirs_frame, text="TIFF to CSV folder", style="Body.TLabel").grid(row=0, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Entry(self.dirs_frame, textvariable=self.tif_csv_dir).grid(row=0, column=1, sticky="ew", pady=3)
        ttk.Label(self.dirs_frame, text="Batch results folder", style="Body.TLabel").grid(row=1, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Entry(self.dirs_frame, textvariable=self.batch_out_dir).grid(row=1, column=1, sticky="ew", pady=3)

        self.noise_frame = ttk.LabelFrame(main, text="Experimental Noise Model", padding=12, style="Card.TLabelframe")
        self.noise_frame.grid(row=6, column=0, sticky="ew", pady=(0, 10))
        self.noise_frame.columnconfigure(1, weight=1)

        ttk.Label(self.noise_frame, text="Noise scale", style="Body.TLabel").grid(row=0, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Entry(self.noise_frame, textvariable=self.noise_scale, width=12).grid(row=0, column=1, sticky="w", pady=3)
        ttk.Label(self.noise_frame, text="Sigma floor", style="Body.TLabel").grid(row=1, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Entry(self.noise_frame, textvariable=self.sigma_floor, width=12).grid(row=1, column=1, sticky="w", pady=3)
        ttk.Label(
            self.noise_frame,
            text="Used only for experimental modes; simulated runs keep the original model.",
            style="Hint.TLabel",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self.chk_track_drift = ttk.Checkbutton(
            self.noise_frame,
            text="Track TIFF drift before extracting traces",
            variable=self.track_tiff_drift,
        )
        self.chk_track_drift.grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))

        action_frame = ttk.Frame(main, style="App.TFrame")
        action_frame.grid(row=7, column=0, sticky="ew", pady=(2, 10))
        self.run_button = ttk.Button(action_frame, text="Run Analysis", command=self._run_analysis, style="Accent.TButton")
        self.run_button.grid(row=0, column=0, padx=(0, 8))
        self.stop_button = ttk.Button(action_frame, text="Stop", command=self._request_stop, style="Danger.TButton")
        self.stop_button.grid(row=0, column=1, padx=(0, 8))
        ttk.Button(action_frame, text="Quit", command=self._quit_app).grid(row=0, column=2)

        prog_frame = ttk.LabelFrame(main, text="Batch Progress", padding=12, style="Card.TLabelframe")
        prog_frame.grid(row=8, column=0, sticky="ew")
        prog_frame.columnconfigure(0, weight=1)

        self.progress_bar = ttk.Progressbar(
            prog_frame,
            orient="horizontal",
            mode="determinate",
            maximum=1,
            variable=self.progress_var,
        )
        self.progress_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.progress_label = ttk.Label(prog_frame, textvariable=self.progress_text, style="Body.TLabel", anchor="w")
        self.progress_label.grid(row=1, column=0, sticky="w")

        self._on_mode_change()

    # ---------------- Handlers ----------------

      
    def _on_mode_change(self):
        mode = self.mode.get()
        
        # Change file dialog button text based on mode
        if mode == "exp_tiff":
            self.browse_button.config(text="Select TIFF…")
        else:
            self.browse_button.config(text="Select CSV…")

        if mode == "simulated":
            # Show CSV structure + benchmark options
            if self.chk_has_truth is not None:
                self.chk_has_truth.grid()
            if self.chk_has_time is not None:
                self.chk_has_time.grid()
            if self.chk_benchmark is not None:
                self.chk_benchmark.grid()
            if self.lbl_cp_tol is not None:
                self.lbl_cp_tol.grid()
            if self.spn_cp_tol is not None:
                self.spn_cp_tol.grid()
            if self.chk_save_bench is not None:
                self.chk_save_bench.grid()
            if hasattr(self, "cp_frame"):
                self.cp_frame.grid()

            # Hide experimental-only options
            if self.dirs_frame is not None:
                self.dirs_frame.grid_remove()
            if hasattr(self, "noise_frame"):
                self.noise_frame.grid_remove()
            if hasattr(self, "chk_track_drift"):
                self.chk_track_drift.grid_remove()

        else:
            # Experimental modes (CSV or TIFF):
            # hide CSV structure + benchmark options
            if self.chk_has_truth is not None:
                self.chk_has_truth.grid_remove()
            if self.chk_has_time is not None:
                self.chk_has_time.grid_remove()
            if self.chk_benchmark is not None:
                self.chk_benchmark.grid_remove()
            if self.lbl_cp_tol is not None:
                self.lbl_cp_tol.grid_remove()
            if self.spn_cp_tol is not None:
                self.spn_cp_tol.grid_remove()
            if hasattr(self, "chk_save_bench") and self.chk_save_bench is not None:
                self.chk_save_bench.grid_remove()
            if hasattr(self, "cp_frame"):
                self.cp_frame.grid_remove()

            self.run_benchmarks.set(False)
            self.save_benchmarks.set(False)
            # Set sensible defaults for experimental data
            self.has_truth.set(False)
            self.has_time.set(True)

            # Show experimental output folder and noise model options
            if self.dirs_frame is not None:
                self.dirs_frame.grid()
            if hasattr(self, "noise_frame"):
                self.noise_frame.grid()
            if hasattr(self, "chk_track_drift"):
                if mode == "exp_tiff":
                    self.chk_track_drift.grid()
                else:
                    self.chk_track_drift.grid_remove()
    def _browse_file(self):
        mode = self.mode.get()
        if mode == "exp_tiff":
            path = filedialog.askopenfilename(
                title="Select TIFF stack",
                filetypes=[("TIFF files", "*.tif *.tiff"), ("All files", "*.*")]
            )
        else:
            path = filedialog.askopenfilename(
                title="Select CSV file",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
            )

        if path:
            self.selected_path.set(path)

    def _reset_progress(self):
        self.progress_bar["maximum"] = 1
        self.progress_var.set(0)
        self._last_progress = 0
        self.progress_text.set("No analysis running")
        self.update_idletasks()

    def _progress_callback(self, current: int, total: int):
        """
        Called from batch_analyze_qdots.run_batch once per dot (experimental modes).
        """
        if self._closing:
            return
        if threading.current_thread() is not threading.main_thread():
            self._last_progress = current
            try:
                self.after(0, self._set_progress, current, total)
            except tk.TclError:
                pass
            return

        self._set_progress(current, total)

    def _set_progress(self, current: int, total: int):
        if self._closing:
            return
        if total <= 0:
            return
        self.progress_bar["maximum"] = total
        self.progress_var.set(current)
        self._last_progress = current
        self.progress_text.set(f"Processed {current} / {total} dots")
        self.update_idletasks()

    def _run_analysis(self):
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._show_warning("Analysis already running", "Please stop or wait for the current analysis to finish.")
            return

        path = self.selected_path.get()
        if not path or path == "(no file selected)":
            messagebox.showwarning("No File Selected", "Please select a file first.")
            return
        
        mode = self.mode.get()
        config = self._get_analysis_config()
        if config is None:
            return

        # reset stop flag for each new run
        self._stop_requested = False

        self._reset_progress()
        self.progress_text.set("Starting analysis...")
        self.run_button.config(state="disabled")

        self._worker_thread = threading.Thread(
            target=self._analysis_worker,
            args=(mode, path, config),
            daemon=True,
        )
        self._worker_thread.start()

    def _analysis_worker(self, mode: str, path: str, config: dict):
        try:
            if mode == "simulated":
                # Simulated: use analyze_qdots directly (dot-by-dot / multi-dot, no batch progress)
                self._run_simulated(path, config)
            elif mode == "exp_csv":
                # Experimental CSV → batch
                self._run_experimental_csv(path, config)
            else:
                # Experimental TIFF → CSV → batch
                self._run_experimental_tiff(path, config)
        except Exception as exc:
            self._show_error("Error during analysis", str(exc))
            self._call_on_ui(self.progress_text.set, "Error during analysis")
        finally:
            self._call_on_ui(self._analysis_finished)

    def _analysis_finished(self):
        if self._closing:
            return
        self.run_button.config(state="normal")
        if not self._stop_requested and self.progress_text.get() == "Starting analysis...":
            self.progress_text.set("Analysis complete")

    # ---------------- Pipelines ----------------

   
    def _run_simulated(self, csv_path: str, config: dict):
        """
        Simulated / per-dot CSV.
        We call analyze_qdots as-is; results are shown interactively and
        NOT saved in the batch_results directory.
        """
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV file not found:\n{csv_path}")

        print(f"[Simulated] Analyzing CSV '{os.path.basename(csv_path)}' with analyze_qdots()")

        run_bench = config["run_benchmarks"]
        if run_bench and not config["has_truth"]:
            self._show_warning(
                "Benchmarks require truth columns",
                "You enabled 'Run benchmarks' but 'CSV has truth columns' is not checked.\n\n"
                "Benchmarks will be skipped for this run."
            )
            run_bench = False

        cp_tol = config["cp_tolerance"]
        save_bench = config["save_benchmarks"]
    
        result_bundle = analyze_qdots(
            csv_path=csv_path,
            has_truth=config["has_truth"],
            has_time=config["has_time"],
            use_em=config["use_em"],
            max_dots=None,
            force_obs_col=None,
            force_truth_col=None,
            save_dir=None,
            show_plots=False,
            run_benchmarks=run_bench,
            cp_tolerance=cp_tol,
            save_benchmarks=save_bench,
            save_plots=True,
            analyze_probability_density=config.get("analyze_probability_density", False),
            progress_cb=self._progress_callback,
            stop_cb=self._stop_flag,
            plot_cb=self._plot_callback if config["show_plots"] else None,
        )

          
        if run_bench and result_bundle is not None:
            results = result_bundle.get("results", [])
            for idx, res in enumerate(results, start=1):
                if not res:
                    continue

                cp_bench = res.get("cp_benchmark")
                state_bench = res.get("state_benchmark")

                if not cp_bench and not state_bench:
                    continue

                dot_name = res.get("name", f"Dot #{idx}")

                lines = []

                # ---- Benchmark #1: CPs ----
                if cp_bench:
                    lines.append("Benchmark #1 — Change Points")
                    lines.append(f"Dot: {dot_name}")
                    lines.append(f"CP tolerance: ±{cp_bench.get('tolerance', 0)} frame(s)")
                    lines.append("")
                    lines.append(f"# true CPs     : {len(cp_bench.get('true_cps', []))}")
                    lines.append(f"# detected CPs : {len(cp_bench.get('detected_cps', []))}")
                    lines.append(f"TP = {cp_bench.get('tp', 0)}")
                    lines.append(f"FP = {cp_bench.get('fp', 0)}")
                    lines.append(f"FN = {cp_bench.get('fn', 0)}")
                    lines.append("")
                    lines.append(f"precision = {cp_bench.get('precision', 0.0):.3f}")
                    lines.append(f"recall    = {cp_bench.get('recall', 0.0):.3f}")
                    lines.append(f"F1        = {cp_bench.get('f1', 0.0):.3f}")
                    lines.append("")

                # ---- Benchmark #2: state levels ----
                if state_bench:
                    lines.append("Benchmark #2 — State Intensities vs Truth")
                    n_truth = state_bench.get("n_truth", 0)
                    n_det = state_bench.get("n_detected_total", 0)
                    n_used = state_bench.get("n_used", 0)
                    too_few = state_bench.get("too_few_states", False)

                    lines.append(f"truth levels: {state_bench.get('truth_levels', [])}")
                    lines.append(f"detected states total: {n_det}")

                    if too_few:
                        lines.append(
                            "WARNING: fewer detected states than truth; "
                            "state-level benchmark not fully evaluated."
                        )
                    else:
                        lines.append(f"used detected states (for comparison): "
                                     f"{state_bench.get('detected_levels_used', [])}")
                        lines.append(f"per-level errors [%]: "
                                     f"{state_bench.get('level_errors_pct', [])}")
                        lines.append(f"mean abs error [%]: "
                                     f"{state_bench.get('mean_abs_error_pct', 0.0):.3f}")

                msg = "\n".join(lines)

                self._show_info(
                    title=f"Benchmark results – {dot_name}",
                    message=msg,
                )
        summary = (result_bundle or {}).get("summary", {})
        title = "Simulated analysis complete"
        if self._stop_requested or summary.get("stopped", False):
            title = "Simulated analysis stopped"
        if summary.get("failed", 0):
            title = "Simulated analysis completed with errors"

        if self._stop_requested or summary.get("stopped", False):
            lines = [f"Stopped simulated analysis of CSV:\n{csv_path}"]
        else:
            lines = [f"Finished analyzing simulated CSV:\n{csv_path}"]
        if summary:
            lines.extend([
                "",
                (
                    f"Succeeded: {summary.get('succeeded', 0)}; "
                    f"failed: {summary.get('failed', 0)}; "
                    f"processed: {summary.get('processed', 0)}; "
                    f"total: {summary.get('total_dots', 0)}."
                ),
            ])
            failures = summary.get("failures", [])
            if failures:
                lines.append("")
                lines.append("Failures:")
                for failure in failures[:5]:
                    lines.append(f"- {failure.get('dot', 'unknown')}: {failure.get('error', 'unknown error')}")
                if len(failures) > 5:
                    lines.append(f"- ... {len(failures) - 5} more failure(s)")

        self._show_info(title, "\n".join(lines))


    def _run_experimental_csv(self, csv_path: str, config: dict):
        """
        Experimental CSV → batch analysis.

        - Input: multi-dot CSV (experimental)
        - Output: data & PDFs saved to batch_results/
        - Progress bar updated via batch callback.
        """
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"CSV file not found:\n{csv_path}")

        out_dir = config["batch_out_dir"]
        print(f"[Experimental CSV] {csv_path} → batch results in '{out_dir}'")

        # We pass the GUI's progress callback into run_batch.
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
                noise_scale=config["noise_scale"],
                sigma_floor=config["sigma_floor"],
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
                f"Partial results saved under:\n{os.path.abspath(out_dir)}"
            )
        else:
            title = "Experimental CSV analysis complete"
            if summary.get("failed", 0):
                title = "Experimental CSV analysis completed with errors"
            self._show_info(
                title,
                f"Finished batch analysis of experimental CSV:\n{csv_path}\n\n"
                f"{summary_text}\n\n"
                f"Results saved under:\n{os.path.abspath(out_dir)}"
            )

    def _run_experimental_tiff(self, tif_path: str, config: dict):
        """
        Experimental TIFF → CSV → batch.

        - Step 1: run tif_dot_detection.process_one() → CSV in tif_csv/
        - Step 2: run_batch() on that CSV → data & PDFs in batch_results/
        - Progress bar updated via batch callback.
        """
        if not os.path.isfile(tif_path):
            raise FileNotFoundError(f"TIFF file not found:\n{tif_path}")

        base = os.path.splitext(os.path.basename(tif_path))[0]
        input_dir = os.path.dirname(tif_path) or "."
        tif_csv_dir = config["tif_csv_dir"]
        out_dir = config["batch_out_dir"]

        # 1) TIFF → CSV
        print(f"[Experimental TIFF] Processing '{base}' into CSV in '{tif_csv_dir}' …")
        csv_path = process_one(
            name=base,
            input_dir=input_dir,
            out_dir=tif_csv_dir,
            with_header=True,
            include_time=config["has_time"],
            track_drift=config["track_tiff_drift"],
        )
        print(f"[Experimental TIFF] Created CSV: {csv_path}")

        # 2) Batch analysis on that CSV
        print(f"[Experimental TIFF] Running batch analysis → '{out_dir}'")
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
                noise_scale=config["noise_scale"],
                sigma_floor=config["sigma_floor"],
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
                f"Partial results saved under:\n{os.path.abspath(out_dir)}"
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
            f"Batch results saved under:\n{os.path.abspath(out_dir)}"
        )

    # ---------------- Helpers ----------------

    def _log_info(self, msg: str):
        print(msg)

    def _get_analysis_config(self) -> dict | None:
        try:
            cp_tolerance = max(0, int(self.cp_tolerance.get()))
        except (TypeError, ValueError):
            self._show_warning("Invalid CP tolerance", "CP tolerance must be a non-negative integer.")
            return None

        try:
            noise_scale = max(0.0, float(self.noise_scale.get()))
            sigma_floor = max(0.0, float(self.sigma_floor.get()))
        except (TypeError, ValueError):
            self._show_warning("Invalid noise settings", "Noise scale and sigma floor must be numeric values.")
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
            "noise_scale": noise_scale,
            "sigma_floor": sigma_floor,
            "track_tiff_drift": bool(self.track_tiff_drift.get()),
        }

    def _format_batch_summary(self, summary: dict) -> str:
        lines = [
            f"Processed {summary.get('processed', 0)} / {summary.get('total_dots', 0)} dot(s).",
            (
                f"Saved: {summary.get('saved', 0)}; "
                f"skipped: {summary.get('skipped', 0)}; "
                f"failed: {summary.get('failed', 0)}."
            ),
        ]
        failures = summary.get("failures", [])
        if failures:
            lines.append("")
            lines.append("Failures:")
            for failure in failures[:5]:
                lines.append(f"- {failure.get('dot', 'unknown')}: {failure.get('error', 'unknown error')}")
            if len(failures) > 5:
                lines.append(f"- ... {len(failures) - 5} more failure(s)")
        return "\n".join(lines)

    def _request_stop(self):
        """Called when the STOP button is pressed."""
        self._stop_requested = True
        self.progress_text.set("Stop requested; finishing current dot…")
        self.update_idletasks()

    def _stop_flag(self) -> bool:
        """Predicate passed into analysis functions."""
        return bool(self._stop_requested)

    def _plot_callback(self, plot_path: str):
        if self._closing:
            return

        done = threading.Event()

        def open_and_wait_for_user():
            try:
                if not self._closing:
                    self._open_plot_file(plot_path)
                    should_continue = messagebox.askokcancel(
                        "Plot opened",
                        "The plot was opened in your default PDF viewer.\n\n"
                        "Click OK to continue with the next dot, or Cancel to stop the analysis.",
                    )
                    if not should_continue:
                        self._stop_requested = True
            finally:
                done.set()

        try:
            self.after(0, open_and_wait_for_user)
        except tk.TclError:
            return

        while not self._closing and not done.wait(0.1):
            pass

    def _open_plot_file(self, plot_path: str):
        if self._closing or not os.path.isfile(plot_path):
            return
        try:
            subprocess.Popen(
                ["xdg-open", plot_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self._show_warning("Could not open plot", str(exc))

    def _call_on_ui(self, func, *args, **kwargs):
        if self._closing:
            return
        def call_if_open():
            if not self._closing:
                func(*args, **kwargs)
        try:
            self.after(0, call_if_open)
        except tk.TclError:
            pass

    def _show_info(self, title: str, message: str):
        self._call_on_ui(messagebox.showinfo, title, message)

    def _show_warning(self, title: str, message: str):
        self._call_on_ui(messagebox.showwarning, title, message)

    def _show_error(self, title: str, message: str):
        self._call_on_ui(messagebox.showerror, title, message)

    def _quit_app(self):
        if self._destroyed:
            return

        self._closing = True
        self._stop_requested = True

        try:
            self.run_button.config(state="disabled")
            self.stop_button.config(state="disabled")
            self.progress_text.set("Closing; waiting for current analysis step to finish...")
            self.update_idletasks()
        except tk.TclError:
            pass

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self.after(100, self._quit_when_worker_stops)
            return

        self._finish_quit()

    def _quit_when_worker_stops(self):
        if self._destroyed:
            return

        if self._worker_thread is not None and self._worker_thread.is_alive():
            try:
                self.after(100, self._quit_when_worker_stops)
            except tk.TclError:
                pass
            return

        self._finish_quit()

    def _finish_quit(self):
        if self._destroyed:
            return

        self._destroyed = True
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass
        self._release_tk_variables()
        try:
            self.quit()
        except tk.TclError:
            pass
        try:
            self.destroy()
        except tk.TclError:
            pass

    def _release_tk_variables(self):
        for name, value in list(vars(self).items()):
            if isinstance(value, tk.Variable):
                try:
                    setattr(self, name, None)
                except Exception:
                    pass

if __name__ == "__main__":
    app = MainApp()
    app.mainloop()
