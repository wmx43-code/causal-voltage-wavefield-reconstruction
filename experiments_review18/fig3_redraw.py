"""Review-18 follow-up: regenerate Fig. 3 with panel (d) under the observed noise radius.

Panels (a)-(c) are copied verbatim from Causal_Voltage_Wavefield_Reconstruction/build_tpwrs_assets.py.
Panel (d) now plots the first disjoint delay under the observed pre-event envelope (1*max|q|)
and, for reference, the conservative radius used before (max(4*max|q|, 6*RMS)).
Delays come from fig3d_radius_delays.csv (paper-radius column verified against r6c).
Writes only Causal_Voltage_Wavefield_Reconstruction/figures/fig3_valleys_identifiability.png.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.append("F:/claude1/tmp/review4/runtime")
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
V8 = OUT.parent
R6 = V8 / "r6_未知源址与实时波场"
R6C = V8 / "r6c_源址相容性与波场投影"
FIG_DIR = V8 / "Causal_Voltage_Wavefield_Reconstruction" / "figures"


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["MPLCONFIGDIR"] = tmp
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        plt.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.7,
            "axes.linewidth": 0.8,
            "mathtext.fontset": "stix",
        })

        df_hist = pd.read_csv(R6C / "historical.csv")
        df_pmu62 = pd.read_csv(R6C / "additional_pmu_62.csv")
        df_ind67 = pd.read_csv(R6 / "indistinguishable_67.csv")
        df_rad = pd.read_csv(OUT / "fig3d_radius_delays.csv")
        df_sc = pd.read_csv(R6C / "blind_scores.csv")

        fig, axs = plt.subplots(2, 2, figsize=(11.6, 6.4), layout="constrained")

        # ---- (a) unchanged ----
        ax = axs[0, 0]
        h64 = df_hist[(df_hist["grid"] == "IEEE118") & (df_hist["case"] == "p0064") & (df_hist["bus"] == 67)]
        h64_n = h64.loc[h64["truth"].idxmin()]
        cases_meta = [
            ("WECC Bus 2605\n(parallel twin)", -0.92219, -0.24038, -0.99835, -0.07182, -0.65750, -1.02214, -0.25478, "vidyn"),
            ("WECC Bus 8005\n(deep sag)", -0.68239, -0.09650, -0.67410, -0.02500, -0.48355, -0.75581, -0.10974, "vidyn"),
            ("WECC Bus 6304\n(line trip)", -0.19163, -0.18923, -0.21350, 0.06832, -0.18923, -0.21350, 0.06832, "vidyn"),
            ("IEEE 39 Bus 37\n(intact clear)", -0.35372, -0.43429, -1.01400, 0.89071, -0.44609, -1.01400, 0.80161, "vidyn"),
            ("IEEE 118 Bus 67\n(gen-shielded)", float(h64_n["truth"]), np.nan, np.nan, np.nan, float(h64_n["point"]), float(h64_n["lo"]), float(h64_n["hi"]), "ac"),
        ]
        yp = np.arange(len(cases_meta))
        for i, (lbl, tr, p4, l4, h4, pn, ln, hn, tag) in enumerate(cases_meta):
            if np.isfinite(p4):
                ax.plot([l4, h4], [i - 0.16, i - 0.16], color="#999999", lw=2.2, alpha=0.8)
                ax.scatter([p4], [i - 0.16], color="#777777", marker="s", s=34, zorder=4)
            col_new = "#0072B2" if tag == "vidyn" else "#009E73"
            ax.plot([ln, hn], [i + 0.16, i + 0.16], color=col_new, lw=2.6)
            ax.scatter([pn], [i + 0.16], color=col_new, marker="o", s=38, zorder=5)
            ax.scatter([tr], [i], color="#D55E00", marker="*", s=85, zorder=6)
        ax.axvline(-0.1, color="#CC79A7", ls="--", lw=1.1)
        ax.set_yticks(yp)
        ax.set_yticklabels([c[0] for c in cases_meta], fontsize=7.8)
        ax.invert_yaxis()
        ax.set_xlim(-1.08, 0.92)
        ax.set_xlabel("Nadir Voltage Change (pu)")
        ax.set_title("(a) Hard Counterexamples: Nadir Point & Conditional Interval")
        ax.grid(axis="x", alpha=0.25, ls=":")
        leg_a = [
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#D55E00", ms=9, label="Truth"),
            Line2D([0], [0], marker="s", color="#777777", lw=2, ms=5, label="V-Inv base"),
            Line2D([0], [0], marker="o", color="#0072B2", lw=2.4, ms=5, label="VI-Dyn"),
            Line2D([0], [0], marker="o", color="#009E73", lw=2.4, ms=5, label="AC-Compat (Bus 67)"),
            Line2D([0], [0], color="#CC79A7", ls="--", lw=1.1, label="-0.1 pu"),
        ]
        ax.legend(handles=leg_a, loc="lower right", fontsize=7.2, ncol=2, frameon=True, framealpha=0.92)

        # ---- (b) unchanged ----
        ax = axs[0, 1]
        t64 = h64["t"].to_numpy() * 0.02
        ax.fill_between(t64, h64["lo"], h64["hi"], color="#009E73", alpha=0.18, label="AC-Compat interval (existing PMUs)")
        ax.plot(t64, h64["truth"], color="black", lw=1.9, label="Target truth (Bus 67)")
        ax.plot(t64, h64["point"], color="#009E73", lw=1.4, ls="--", label="AC-Compat point (existing PMUs)")
        pmu_g = df_pmu62[df_pmu62["case"] == "p0064"].groupby("t").agg(
            pt=("point", "median"), lo=("lo", "median"), hi=("hi", "median")
        ).reset_index()
        t_p = pmu_g["t"].to_numpy() * 0.02
        ax.errorbar(
            t_p, pmu_g["pt"],
            yerr=[pmu_g["pt"] - pmu_g["lo"], pmu_g["hi"] - pmu_g["pt"]],
            fmt="o", color="#D55E00", ms=4.5, lw=1.6, capsize=3, zorder=6,
            label="+1 PMU at Bus 62 (med. err 0.00007 pu)",
        )
        ax.set_xlim(0.0, 1.2)
        ax.set_ylim(-1.08, 0.15)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Bus 67 Voltage Change (pu)")
        ax.set_title("(b) IEEE 118 Bus 67: Generator-Shielded Valley vs. +1 PMU")
        ax.grid(alpha=0.25, ls=":")
        ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.92)

        # ---- (c) unchanged ----
        ax = axs[1, 0]
        zf = np.hypot(df_ind67["rf"], df_ind67["xf"])
        dv67 = df_ind67["delta_v"].to_numpy()
        max_rat = [max(float(x) for x in str(s).split()) for s in df_ind67["apparent_power_over_rating"]]
        within_rat = np.array(max_rat) <= 1.0
        ax.plot(zf, dv67, "-", color="#444444", lw=1.5, zorder=3)
        ax.scatter(zf[~within_rat], dv67[~within_rat], color="#D55E00", s=52, marker="^", zorder=5,
                   label="Zero PMU diff. (exceeds gen. rating)")
        ax.scatter(zf[within_rat], dv67[within_rat], color="#0072B2", s=58, marker="o", zorder=5,
                   label="Zero PMU diff. & within nameplate rating")
        for x_, y_, wr in zip(zf, dv67, within_rat):
            if x_ > 2.0:
                dx_pt, dy_pt = -26, -15
            elif x_ > 1.0:
                dx_pt, dy_pt = -14, 7
            else:
                dx_pt, dy_pt = 6, (-5 if y_ > -0.5 else 4)
            ax.annotate(f"{y_:.3f}", (x_, y_), textcoords="offset points", xytext=(dx_pt, dy_pt), fontsize=7.4)
        ax.set_xscale("log")
        ax.set_ylim(-1.08, 0.06)
        ax.set_xlabel(r"Fault Impedance $|Z_f|$ at Bus 67 (pu, log scale)")
        ax.set_ylabel(r"True Bus 67 Drop $\Delta|V_{67}|$ (pu)")
        ax.set_title(r"(c) Zero-Difference AC-KCL Family ($\max|\Delta V_{\mathrm{obs}}|=\max|\Delta I_{\mathrm{m}}|=0$)")
        ax.grid(alpha=0.25, ls=":")
        ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

        # ---- (d) redrawn: observed radius (primary) vs conservative radius (reference) ----
        ax = axs[1, 1]
        n = len(df_rad)
        curves = [
            ("max1", "#0072B2", "-", r"Observed envelope $\max|q|$"),
            ("paper", "#888888", "--", r"Conservative $\max(4\max|q|,6\,\mathrm{RMS})$"),
        ]
        stats = {}
        for key, col, ls, lab in curves:
            d = np.sort(pd.to_numeric(df_rad[f"delay_{key}_ms"], errors="coerce").dropna().to_numpy())
            ov = int(df_rad[f"overlap_{key}"].sum())
            stats[key] = (d, ov)
            ax.step(np.r_[0.0, d], np.r_[0.0, np.arange(1, len(d) + 1) / n] * 100.0, where="post",
                    color=col, ls=ls, lw=2.0, label=f"{lab}: {ov}/{n} overlap")
        delay_ac = pd.to_numeric(df_sc.set_index("case").loc[df_rad["case"], "r6_delay"], errors="coerce")
        timely = int((delay_ac <= 100).sum())
        ax.scatter([100.0], [timely / n * 100.0], color="#009E73", marker="D", s=40, zorder=6,
                   label=f"AC-Compat timely release: {timely}/{n}")
        ax.axvline(100.0, color="#D55E00", ls=":", lw=1.4, label="100 ms timely release horizon")
        ax.axvspan(0, 100.0, color="#D55E00", alpha=0.08)
        d1, ov1 = stats["max1"]
        ax.annotate(
            f"Observed radius:\n{n - ov1}/{n} separable by 100 ms\n(median disjoint: {np.median(d1):.0f} ms)",
            xy=(100.0, (1.0 - ov1 / n) * 100.0), xytext=(330.0, 52.0),
            arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0), fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"),
        )
        dp, _ = stats["paper"]
        ax.set_xlim(0, min(1200, float(np.percentile(dp, 96)) + 80))
        ax.set_ylim(0, 102)
        ax.set_xlabel("First Bounded-Noise Disjoint Delay After Release (ms)")
        ax.set_ylabel("Distinguishable Pulse/Held Pairs (%)")
        ax.set_title("(d) Causal 100 ms Load-Release Limit vs. Noise Radius")
        ax.grid(alpha=0.25, ls=":")
        ax.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.92)

        fig.savefig(FIG_DIR / "fig3_valleys_identifiability.png", dpi=300)
        plt.close(fig)
        print("timely", timely, "/", n, "| overlap max1", ov1, "| median max1", np.median(d1), "| median paper", np.median(dp))


if __name__ == "__main__":
    main()
