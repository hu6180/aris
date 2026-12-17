"""
code/plot.py
============
Publication-quality plotting for the GA-FDQN satellite spectrum-beam game.

All figures follow CVPR 2026 style:
  - double-column width  (3.37 in / 7.0 in)
  - Times / Times New Roman font
  - 300 dpi PNG output
  - tight_layout, no gratuitous colour

Class
-----
Plotter
    Reads experiment results from ``stage_outputs/`` (JSON + CSV) and
    produces five figure families.

Functions
---------
plot_convergence()      E1 / E2  satisfaction vs. iteration (3x3 & 5x5)
plot_beta_sensitivity() E6 / E7  U_mean vs. beta with beta_H, beta_ms lines
plot_overhead()         E5       communication-overhead bar chart
plot_ablation()         E8–E11   ablation comparison bars
plot_boxplot()          E12      multi-seed box plots (3x3 & 5x5)

Input format
------------
Each ``run_experiment()`` call in ``run.py`` writes:
  - ``stage_outputs/{exp_id}_results.json``   (metrics + sat_series)
  - ``stage_outputs/{exp_id}_convergence.csv`` (per-method curves)

Multi-seed E12 writes ``{exp_id}_results.json`` with per-method
``{"mean", "std", "values"}`` entries.

Dependencies: matplotlib, seaborn, numpy.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

try:
    import seaborn as sns
    _HAS_SEABORN = True
except ImportError:
    _HAS_SEABORN = False


# ===================================================================
# CVPR style constants
# ===================================================================
_CVPR_SINGLE_COL: float = 3.37   # inches
_CVPR_DOUBLE_COL: float = 7.00   # inches
_CVPR_DPI: int = 300
_FONT_FAMILY: str = "serif"
_FONT_SERIF: List[str] = ["Times New Roman", "Times", "DejaVu Serif"]
_FONTSIZE_BASE: int = 8
_FONTSIZE_TITLE: int = 9
_FONTSIZE_LABEL: int = 8
_FONTSIZE_TICK: int = 7
_FONTSIZE_LEGEND: int = 7

# Colour palette — colour-blind friendly (Wong 2011, adapted)
_COLORS = {
    "ga_fdqn":    "#E69F00",   # orange (ours)
    "greedy_sa":  "#0072B2",   # blue   (centralised reference)
    "dcasla":     "#009E73",   # green  (DCASLA baseline)
    "vanilla_dqn":"#56B4E9",   # sky-blue
    "beam_only":  "#D55E00",   # vermillion
}
_LABELS = {
    "ga_fdqn":     "GA-FDQN (ours)",
    "greedy_sa":   "Centralised DP/SA",
    "dcasla":      "DCASLA (Li'24)",
    "vanilla_dqn": "Vanilla DQN",
    "beam_only":   "Beam-only",
}
_ABLATION_COLORS = [
    "#E69F00",  # GA-FDQN full
    "#CC79A7",  # no-GAT
    "#56B4E9",  # no-decomp
    "#009E73",  # no-phi
    "#D55E00",  # spectrum-only
]
_ABLATION_LABELS = [
    "GA-FDQN (full)",
    "w/o GAT (MLP)",
    "w/o Q-decomp",
    "w/o pot. shaping",
    "Spectrum only",
]


# ===================================================================
# Plotter class
# ===================================================================
class Plotter:
    """Reads stage-5 result files and draws CVPR-style figures.

    Parameters
    ----------
    results_dir : str or Path
        Directory containing JSON / CSV experiment outputs.
        Default ``"stage_outputs"``.
    output_dir : str or Path
        Where to save generated PNGs.  Default ``"figures"``.
    """

    def __init__(
        self,
        results_dir: str | Path = "stage_outputs",
        output_dir: str | Path = "figures",
    ) -> None:
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._apply_cvpr_style()

    # ------------------------------------------------------------------ #
    # Style
    # ------------------------------------------------------------------ #
    @staticmethod
    def _apply_cvpr_style() -> None:
        """Apply CVPR 2026 global rcParams."""
        mpl.rcParams.update({
            "font.family":      _FONT_FAMILY,
            "font.serif":       _FONT_SERIF,
            "font.size":        _FONTSIZE_BASE,
            "axes.titlesize":   _FONTSIZE_TITLE,
            "axes.labelsize":   _FONTSIZE_LABEL,
            "xtick.labelsize":  _FONTSIZE_TICK,
            "ytick.labelsize":  _FONTSIZE_TICK,
            "legend.fontsize":  _FONTSIZE_LEGEND,
            "figure.dpi":       _CVPR_DPI,
            "savefig.dpi":      _CVPR_DPI,
            "savefig.bbox":     "tight",
            "savefig.pad_inches": 0.02,
            "axes.linewidth":   0.6,
            "axes.grid":        False,
            "lines.linewidth":  1.2,
            "lines.markersize": 3.0,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "0.7",
            "mathtext.fontset": "stix",
        })
        if _HAS_SEABORN:
            sns.set_style("whitegrid", {"grid.linestyle": ":", "grid.alpha": 0.4})

    # ------------------------------------------------------------------ #
    # I/O helpers
    # ------------------------------------------------------------------ #
    def _load_json(self, exp_id: str) -> Optional[Dict[str, Any]]:
        """Load ``{exp_id}_results.json`` and return the dict, or None."""
        candidates = [
            self.results_dir / f"{exp_id}_results.json",
            self.results_dir / f"stage5_{exp_id}_results.json",
        ]
        for p in candidates:
            if p.exists():
                with open(p, "r", encoding="utf-8") as fh:
                    return json.load(fh)
        return None

    def _load_csv(self, exp_id: str) -> Optional[Tuple[List[str], np.ndarray]]:
        """Load ``{exp_id}_convergence.csv`` → (method_names, 2-D array)."""
        candidates = [
            self.results_dir / f"{exp_id}_convergence.csv",
            self.results_dir / f"stage5_{exp_id}_convergence.csv",
        ]
        for p in candidates:
            if p.exists():
                data = np.genfromtxt(str(p), delimiter=",", skip_header=1,
                                     filling_values=np.nan)
                # first row of header gives names
                with open(p, "r", encoding="utf-8") as fh:
                    header = fh.readline().strip().split(",")
                method_names = header[1:]  # skip 'step'
                return method_names, data
        return None

    def _savefig(self, fig: mpl.figure.Figure, name: str) -> str:
        path = self.output_dir / f"{name}.png"
        fig.savefig(str(path), dpi=_CVPR_DPI, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    # ------------------------------------------------------------------ #
    # 1. Convergence curves (E1 / E2)
    # ------------------------------------------------------------------ #
    def plot_convergence(
        self,
        exp_id: str = "E1",
        grid_label: str = "3x3",
    ) -> str:
        """Plot mean-satisfaction vs. iteration for all methods.

        Parameters
        ----------
        exp_id : str
            Experiment ID.  ``"E1"`` → 3×3, ``"E2"`` → 5×5.
        grid_label : str
            Label shown in the title (``"3x3"`` or ``"5x5"``).

        Returns
        -------
        saved_path : str
        """
        data = self._load_json(exp_id)
        methods_data = data.get("methods", {}) if data else {}

        fig, ax = plt.subplots(figsize=(_CVPR_DOUBLE_COL, 2.2))

        plotted = False
        for mname in ["ga_fdqn", "greedy_sa", "dcasla", "vanilla_dqn", "beam_only"]:
            mdata = methods_data.get(mname)
            if mdata is None:
                continue
            series = mdata.get("sat_series")
            if series is None or len(series) == 0:
                continue
            x = np.arange(len(series))
            y = np.array(series, dtype=np.float64)
            # smooth with a sliding window for readability
            y_smooth = _smooth(y, window=20)
            ax.plot(x, y_smooth,
                    color=_COLORS.get(mname, "gray"),
                    label=_LABELS.get(mname, mname),
                    linewidth=1.1)
            plotted = True

        if not plotted:
            ax.text(0.5, 0.5, "No data available",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=10, color="gray")

        ax.set_xlabel("Iteration (slot)")
        ax.set_ylabel("Mean satisfaction $\\overline{U}(t)$")
        ax.set_title(f"Convergence — {grid_label} constellation")
        ax.legend(loc="lower right", ncol=2, frameon=True)
        ax.set_xlim(left=0)
        ax.set_ylim(0.0, 1.05)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))

        return self._savefig(fig, f"convergence_{grid_label}")

    # ------------------------------------------------------------------ #
    # 2. Beta sensitivity (E6 / E7)
    # ------------------------------------------------------------------ #
    def plot_beta_sensitivity(
        self,
        exp_id: str = "E6",
        grid_label: str = "3x3",
        beta_h: float = 0.4,
        beta_ms: float = 0.8,
    ) -> str:
        """Plot steady-state U_mean vs. beta with theoretical boundaries.

        Parameters
        ----------
        exp_id : str  ``"E6"`` (3×3) or ``"E7"`` (5×5).
        grid_label : str
        beta_h : float   Hopf-bifurcation boundary (dashed line).
        beta_ms : float  Multi-stability boundary (dashed line).

        Returns
        -------
        saved_path : str
        """
        data = self._load_json(exp_id)
        sweep = data.get("beta_sweep", []) if data else []

        fig, ax = plt.subplots(figsize=(_CVPR_DOUBLE_COL, 2.2))

        if sweep:
            betas = np.array([s["beta"] for s in sweep], dtype=np.float64)
            finals = np.array([s["final_sat"] for s in sweep], dtype=np.float64)
            ax.plot(betas, finals, "o-",
                    color=_COLORS["ga_fdqn"], markersize=3, linewidth=1.2,
                    label="$\\overline{U}_{\\infty}(\\beta)$")
            ax.fill_between(
                betas, finals * 0.95, finals * 1.05,
                alpha=0.15, color=_COLORS["ga_fdqn"],
            )
        else:
            ax.text(0.5, 0.5, "No beta-sweep data",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=10, color="gray")

        # Theoretical boundary lines
        xlim = ax.get_xlim()
        for b_val, lbl, ls in [
            (beta_h,  "$\\beta_H$ (Hopf)",       "--"),
            (beta_ms, "$\\beta_{ms}$ (multi-stable)", "-."),
        ]:
            if xlim[0] <= b_val <= xlim[1]:
                ax.axvline(b_val, linestyle=ls, color="gray", linewidth=0.8)
                ax.text(b_val + 0.02, ax.get_ylim()[1] * 0.92,
                        lbl, fontsize=_FONTSIZE_LEGEND, color="gray",
                        rotation=0)

        ax.set_xlabel("Altruistic coefficient $\\beta$")
        ax.set_ylabel("Steady-state $\\overline{U}_{\\infty}$")
        ax.set_title(f"$\\beta$-sensitivity — {grid_label} constellation")
        ax.legend(loc="best")
        ax.set_ylim(0.0, 1.05)

        return self._savefig(fig, f"beta_sensitivity_{grid_label}")

    # ------------------------------------------------------------------ #
    # 3. Communication-overhead bar chart (E5)
    # ------------------------------------------------------------------ #
    def plot_overhead(self, exp_id: str = "E1",
                      grid_label: str = "3x3") -> str:
        """Bar chart: per-slot per-satellite communication overhead (KB).

        Reads the ``comm_overhead`` dict from ``{exp_id}_results.json``.

        Returns
        -------
        saved_path : str
        """
        data = self._load_json(exp_id)
        oh = data.get("methods", {}).get("comm_overhead", {}) if data else {}

        methods = ["ga_fdqn_kb_per_sat", "dcasla_kb_per_sat",
                    "vanilla_dqn_kb", "beam_only_kb"]
        display = ["GA-FDQN", "DCASLA", "Vanilla DQN", "Beam-only"]
        colors_bar = [_COLORS["ga_fdqn"], _COLORS["dcasla"],
                      _COLORS["vanilla_dqn"], _COLORS["beam_only"]]

        values = [oh.get(m, 0.0) for m in methods]

        fig, ax = plt.subplots(figsize=(_CVPR_SINGLE_COL * 1.4, 2.0))
        x_pos = np.arange(len(display))
        bars = ax.bar(x_pos, values, width=0.6, color=colors_bar,
                      edgecolor="black", linewidth=0.4)

        # Value labels
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{val:.3f}", ha="center", va="bottom",
                        fontsize=_FONTSIZE_LEGEND)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(display, rotation=15, ha="right")
        ax.set_ylabel("Comm. overhead (KB / slot / sat)")
        ax.set_title(f"Communication overhead — {grid_label}")
        ax.set_ylim(0, max(values) * 1.35 if max(values) > 0 else 1.0)

        return self._savefig(fig, f"comm_overhead_{grid_label}")

    # ------------------------------------------------------------------ #
    # 4. Ablation comparison (E8–E11)
    # ------------------------------------------------------------------ #
    def plot_ablation(self, exp_ids: Sequence[str] = ("E8", "E9", "E10", "E11"),
                      grid_label: str = "3x3") -> str:
        """Grouped bar chart comparing full GA-FDQN with ablation variants.

        Reads the ablation-specific results from each ``{exp_id}_results.json``.
        Each experiment file contains both the ``"ga_fdqn"`` full result and
        one ablation variant (``ga_fdqn_no_gat``, ``ga_fdqn_no_decomp``, etc.).

        Returns
        -------
        saved_path : str
        """
        ablation_keys = [
            "ga_fdqn_no_gat",
            "ga_fdqn_no_decomp",
            "ga_fdqn_no_phi",
            "ga_fdqn_spectrum_only",
        ]
        variant_labels = [
            "w/o GAT",
            "w/o Q-decomp",
            "w/o $\\Phi$-shaping",
            "Spectrum only",
        ]

        # Collect final_satisfaction values
        full_val: Optional[float] = None
        variant_vals: List[float] = []

        for eid, akey in zip(exp_ids, ablation_keys):
            data = self._load_json(eid)
            if data is None:
                variant_vals.append(0.0)
                continue
            methods = data.get("methods", {})
            if full_val is None and "ga_fdqn" in methods:
                full_val = methods["ga_fdqn"].get("final_sat", 0.0)
            v = methods.get(akey, {}).get("final_sat", 0.0)
            variant_vals.append(v)

        if full_val is None:
            full_val = 0.0

        all_labels = ["GA-FDQN\n(full)"] + variant_labels
        all_values = [full_val] + variant_vals
        all_colors = [_ABLATION_COLORS[0]] + _ABLATION_COLORS[1:]

        fig, ax = plt.subplots(figsize=(_CVPR_DOUBLE_COL, 2.2))
        x_pos = np.arange(len(all_labels))
        bars = ax.bar(x_pos, all_values, width=0.55,
                      color=all_colors, edgecolor="black", linewidth=0.4)

        for bar, val in zip(bars, all_values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.3f}", ha="center", va="bottom",
                    fontsize=_FONTSIZE_LEGEND)

        ax.set_xticks(x_pos)
        ax.set_xticklabels(all_labels, fontsize=_FONTSIZE_TICK)
        ax.set_ylabel("Final satisfaction $\\overline{U}_{\\infty}$")
        ax.set_title(f"Ablation study — {grid_label} constellation")
        ax.set_ylim(0.0, max(all_values) * 1.25 if max(all_values) > 0 else 1.0)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))

        return self._savefig(fig, f"ablation_{grid_label}")

    # ------------------------------------------------------------------ #
    # 5. Multi-seed box plot (E12)
    # ------------------------------------------------------------------ #
    def plot_boxplot(self, exp_id: str = "E12",
                     grid_label: str = "3x3") -> str:
        """Box plot of final satisfaction across random seeds.

        Reads ``{exp_id}_results.json`` which should contain
        ``{method: {values: [...], mean, std}}``.

        Returns
        -------
        saved_path : str
        """
        data = self._load_json(exp_id)
        if data is None:
            fig, ax = plt.subplots(figsize=(_CVPR_DOUBLE_COL, 2.2))
            ax.text(0.5, 0.5, "No multi-seed data",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=10, color="gray")
            return self._savefig(fig, f"boxplot_{grid_label}")

        method_keys = ["ga_fdqn", "greedy_sa", "dcasla", "vanilla_dqn", "beam_only"]
        labels: List[str] = []
        box_data: List[List[float]] = []
        box_colors: List[str] = []

        for mk in method_keys:
            if mk in data and isinstance(data[mk], dict):
                vals = data[mk].get("values", [])
                if vals and len(vals) > 0:
                    labels.append(_LABELS.get(mk, mk))
                    box_data.append(vals)
                    box_colors.append(_COLORS.get(mk, "gray"))

        fig, ax = plt.subplots(figsize=(_CVPR_DOUBLE_COL, 2.2))

        if box_data:
            bp = ax.boxplot(box_data, patch_artist=True, widths=0.5,
                            showmeans=True,
                            meanprops=dict(marker="D", markerfacecolor="red",
                                           markersize=4))
            for patch, color in zip(bp["boxes"], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax.set_xticklabels(labels, rotation=15, ha="right",
                               fontsize=_FONTSIZE_LEGEND)

            # Overlay individual points
            for i, vals in enumerate(box_data):
                xs = np.random.normal(i + 1, 0.04, size=len(vals))
                ax.scatter(xs, vals, s=8, color="black", zorder=5, alpha=0.6)
        else:
            ax.text(0.5, 0.5, "No per-seed data found",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=10, color="gray")

        ax.set_ylabel("Final satisfaction $\\overline{U}_{\\infty}$")
        ax.set_title(f"Multi-seed statistics — {grid_label} constellation")
        ax.set_ylim(0.0, 1.05)

        return self._savefig(fig, f"boxplot_{grid_label}")

    # ------------------------------------------------------------------ #
    # Convenience: generate all figures at once
    # ------------------------------------------------------------------ #
    def generate_all(self) -> List[str]:
        """Run all five plot families and return saved paths."""
        paths: List[str] = []

        # E1 → 3×3 convergence
        paths.append(self.plot_convergence("E1", "3x3"))
        # E2 → 5×5 convergence
        paths.append(self.plot_convergence("E2", "5x5"))
        # E6 → 3×3 beta sensitivity
        paths.append(self.plot_beta_sensitivity("E6", "3x3"))
        # E7 → 5×5 beta sensitivity
        paths.append(self.plot_beta_sensitivity("E7", "5x5"))
        # E5 (or E1) → communication overhead
        paths.append(self.plot_overhead("E1", "3x3"))
        # E8–E11 → ablation
        paths.append(self.plot_ablation())
        # E12 → box plot (3×3)
        paths.append(self.plot_boxplot("E12", "3x3"))

        return paths


# ===================================================================
# Utility
# ===================================================================
def _smooth(arr: np.ndarray, window: int = 20) -> np.ndarray:
    """Simple moving-average smoother (edge-padded)."""
    if window <= 1 or len(arr) <= window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="same")


# ===================================================================
# CLI entry
# ===================================================================
def main() -> None:
    """Generate all figures from the default ``stage_outputs/`` directory."""
    import argparse
    parser = argparse.ArgumentParser(
        description="Generate CVPR-style figures from stage-5 results.")
    parser.add_argument("--results", default="stage_outputs",
                        help="Directory with JSON/CSV experiment results")
    parser.add_argument("--output", default="figures",
                        help="Where to save PNGs")
    parser.add_argument("--exp", default="all",
                        help="Single experiment to plot, or 'all'")
    args = parser.parse_args()

    plotter = Plotter(results_dir=args.results, output_dir=args.output)

    if args.exp == "all":
        paths = plotter.generate_all()
        print(f"[plot.py] Generated {len(paths)} figures:")
        for p in paths:
            print(f"  {p}")
    else:
        exp = args.exp.upper()
        if exp in ("E1", "E2"):
            grid = "3x3" if exp == "E1" else "5x5"
            plotter.plot_convergence(exp, grid)
        elif exp in ("E6", "E7"):
            grid = "3x3" if exp == "E6" else "5x5"
            plotter.plot_beta_sensitivity(exp, grid)
        elif exp == "E5":
            plotter.plot_overhead("E1", "3x3")
        elif exp in ("E8", "E9", "E10", "E11"):
            plotter.plot_ablation()
        elif exp == "E12":
            plotter.plot_boxplot("E12", "3x3")
        else:
            print(f"Unknown experiment: {exp}")
            return
        print(f"[plot.py] Done — output in {args.output}/")


if __name__ == "__main__":
    main()
