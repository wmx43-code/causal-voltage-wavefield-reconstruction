"""Layout-only redraw of Fig. 1, Fig. 3 and Fig. 4 (same data and plotting code as the paper scripts).

Fig. 1: panels relabeled in reading order (a)-(g), time units on tick labels, 3-D tick overlap removed.
Fig. 3: panel (c) value labels moved off the markers and away from each other;
        panel (a) bus-8005 label reads "deep valley" instead of "deep sag".
Fig. 4: adds the 18-ms fallback cutoff line.
Writes PNGs into argv[1] (default: the paper figures directory). Run from the archive layout, like fig3_redraw.py.
"""
from __future__ import annotations
import os, sys, tempfile
from pathlib import Path
sys.path.append("F:/claude1/tmp/review4/runtime")
import numpy as np
import pandas as pd

SUP = Path(__file__).resolve().parent          # this directory (holds fig3_redraw.py, fig3d_radius_delays.csv)
V8 = SUP.parent                                # archive root with r5/, r6_*/, r6c_*/
R5 = V8 / "r5"
R6 = V8 / "r6_未知源址与实时波场"
R6C = V8 / "r6c_源址相容性与波场投影"
# Usage: python fig_layout_redraw.py [OUT_DIR] [1] [3] [4]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else V8 / "Causal_Voltage_Wavefield_Reconstruction" / "figures"
which = sys.argv[2:] or ["1", "3", "4"]


def setup(plt, legend_fs=7.8, stix=False):
    rc = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9.0,
          "axes.titlesize": 9.5, "axes.labelsize": 9.0, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
          "legend.fontsize": legend_fs, "axes.linewidth": 0.8}
    if stix:
        rc["mathtext.fontset"] = "stix"
    plt.rcParams.update(rc)


def fig1(plt):
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
    from matplotlib.ticker import FuncFormatter
    from io import BytesIO
    from PIL import Image
    setup(plt)
    sys.path.insert(0, str(R5)); sys.path.insert(0, str(R5 / "core")); sys.path.insert(0, str(V8))
    from build_banks_r5 import load_public
    from runtime_r5 import CachedNetwork

    case = "p0277"
    with np.load(R6C / "cohort" / "truth" / f"{case}.npz") as z:
        y_true = z["v"]
    with np.load(R6C / "committed" / f"{case}.npz") as z:
        y_pub = z["point"]; full_flag = z["full"]; y_lo = z["lo"]; y_hi = z["hi"]
    with np.load(R6C / "cohort" / "packets" / f"{case}.npz") as z:
        pu, pc, u_s, c_s = z["pu"], z["pc"], z["u"], z["c"]
    p_wecc = load_public("WECC")
    net_w = CachedNetwork(p_wecc)
    bus_ids = p_wecc["bus_id"]; obs_idx = p_wecc["obs"]
    hidden_idx = np.setdiff1d(np.arange(len(bus_ids)), obs_idx)
    pre_probe = net_w.probes_at(pu.mean(0), pc.mean(0))
    pre_ref = net_w.fields(pre_probe, np.array([0]))[0]
    y_vi = np.empty_like(y_true)
    for t in range(len(y_true)):
        pr = net_w.probes_at(u_s[t], c_s[t])
        y_vi[t] = net_w.fields(pr, np.array([0]))[0] - pre_ref
    t_min, jh = np.unravel_index(np.argmin(y_true[:, hidden_idx]), (len(y_true), len(hidden_idx)))
    j_deep = int(hidden_idx[jh])
    tt = np.arange(len(y_true)) * 0.02
    print("fig1 check: bus", int(bus_ids[j_deep]), "t", int(t_min),
          "truth %.3f pub %.3f vi %.3f" % (y_true[t_min, j_deep], y_pub[t_min, j_deep], y_vi[t_min, j_deep]),
          "rmse pub %.2f vi %.2f mpu" % (1e3 * np.sqrt(np.mean((y_pub[:, hidden_idx] - y_true[:, hidden_idx]) ** 2)),
                                         1e3 * np.sqrt(np.mean((y_vi[:, hidden_idx] - y_true[:, hidden_idx]) ** 2))),
          "fallbacks", int((~full_flag).sum()), "/", len(full_flag))

    fields = (y_true, y_pub)
    lower = min(float(a.min()) for a in fields); upper = max(float(a.max()) for a in fields)
    voltage_norm = SymLogNorm(linthresh=.001, vmin=lower, vmax=upper)
    neutral = float(voltage_norm(0))
    voltage_cmap = LinearSegmentedColormap.from_list(
        "voltage", [(0, "#143e69"), (.52 * neutral, "#498dbf"), (neutral, "#fafafa"),
                    (neutral + .55 * (1 - neutral), "#e8a184"), (1, "#ae3e2b")], N=512)
    error = y_pub - y_true
    limit = float(np.abs(error).max())
    error_norm = SymLogNorm(linthresh=.001, vmin=-limit, vmax=limit)
    error_cmap = LinearSegmentedColormap.from_list(
        "residual", ["#283e91", "#68a6cf", "#fcfcfc", "#e98950", "#8e1724"], N=513)

    fig = plt.figure(figsize=(7.14, 2.88))
    xx, yy = np.meshgrid(tt, np.arange(1, len(bus_ids) + 1), indexing="ij")
    for col, (field, title) in enumerate(zip(fields, ["(a) Simulation", "(b) Published"])):
        surface, ax = plt.subplots(figsize=(4, 3), subplot_kw={"projection": "3d"})
        ax.set_proj_type("ortho"); ax.view_init(elev=21, azim=135)
        ax.set_box_aspect((2.6, 1.6, .87), zoom=1.05)
        ax.plot_surface(xx, yy, field, rstride=1, cstride=1, cmap=voltage_cmap, norm=voltage_norm,
                        linewidth=0, antialiased=False, shade=False)
        # bus tick "1" dropped: it collided with the -0.8 z tick at the corner
        ax.set(xlim=(0, tt[-1]), ylim=(1, len(bus_ids)), zlim=(lower, upper),
               xticks=[0, 1, 2], yticks=[122, 243], zticks=[-.8, -.4, 0])
        ax.tick_params(labelsize=7, pad=-2.5)
        ax.set_xlabel("Time (s)", labelpad=-2, fontsize=7)
        ax.set_ylabel("Bus index", labelpad=-3, fontsize=7)
        ax.set_zlabel("pu", labelpad=-4, fontsize=7)
        with BytesIO() as buffer:
            surface.savefig(buffer, format="png", transparent=True, dpi=550)
            buffer.seek(0)
            img = Image.open(buffer).convert("RGBA")
            cropped = img.crop(img.getchannel("A").getbbox())
        plt.close(surface)
        panel = fig.add_axes([.008 + col * .328, .50, .319, .427])
        panel.imshow(cropped); panel.set_axis_off()
        fig.text(.170 + col * .328, .951, title, ha="center", fontsize=9)

    extent = [tt[0] - .01, tt[-1] + .01, .5, len(bus_ids) + .5]
    xstarts = [.074, .382, .69]
    maps = []
    for k, (field, title) in enumerate(zip((*fields, error),
            ["(e) Simulation, bus\u2013time map", "(f) Published, bus\u2013time map", "(g) Signed error"])):
        ax = fig.add_axes([xstarts[k], .155, .28, .221])
        im = ax.imshow(field.T, origin="lower", aspect="auto", extent=extent, interpolation="nearest",
                       cmap=error_cmap if k == 2 else voltage_cmap, norm=error_norm if k == 2 else voltage_norm)
        ax.set_title(title, fontsize=8, pad=2)
        ax.set(xticks=[0, 1, 2], yticks=[1, 122, 243])
        ax.set_xticklabels(["0", "1", "2 s"])
        ax.set_yticklabels([str(int(bus_ids[i])) for i in (0, 121, 242)] if k == 0 else [])
        if k == 0:
            ax.set_ylabel("Bus ID", fontsize=7, labelpad=0)
        ax.tick_params(labelsize=7, pad=1, length=2)
        maps.append(im)
        if k == 2:
            for label, bus, yfrac, xfrac in [("8005", 8005, .79, .28), ("1004 / 1034", 1004, .22, .32)]:
                j = int(np.flatnonzero(bus_ids == bus)[0])
                peak = int(np.argmax(np.abs(error[:, j])))
                ax.plot(tt[peak], j + 1, marker="o", ms=3.6, mfc="none", mec="#242424", mew=.6, clip_on=False)
                ax.annotate(label, xy=(tt[peak], j + 1), xytext=(xfrac, yfrac), textcoords="axes fraction",
                            ha="left", va="center", fontsize=7, color="#242424",
                            bbox=dict(facecolor="white", alpha=.84, edgecolor="none", pad=.25),
                            arrowprops=dict(arrowstyle="-", lw=.7, color="#242424"))
    for im, bounds, title, ticks in [
            (maps[0], [.095, .040, .51, .021], "Voltage change (pu)", [-.5, -.05, -.005, 0, .005, .05]),
            (maps[2], [.711, .040, .24, .021], "Published $-$ simulation (pu)", [-.1, -.001, 0, .001, .1])]:
        cbax = fig.add_axes(bounds)
        cb = fig.colorbar(im, cax=cbax, orientation="horizontal", ticks=ticks)
        cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        cb.ax.tick_params(labelsize=6.6, pad=.3, length=2)
        cbax.set_title(title, fontsize=7, pad=1)

    for k, (title, window, ticks, tl) in enumerate([
            ("(c) Bus 8005, full record", (0, tt[-1]), [0, 1, 2], ["0", "1", "2 s"]),
            ("(d) Bus 8005, fault detail", (.08, .22), [.08, .14, .20], ["0.08", "0.14", "0.20 s"])]):
        ax = fig.add_axes([.727, .782 - k * .265, .244, .121])
        ax.fill_between(tt, y_lo[:, j_deep], y_hi[:, j_deep], where=full_flag, color="#c6def0",
                        label="Conditional interval")
        ax.plot(tt, y_true[:, j_deep], color="#202020", lw=1.25, label="Simulation")
        ax.plot(tt, y_pub[:, j_deep], color="#126491", lw=1.25, ls="--", label="Published")
        ax.plot(tt, y_vi[:, j_deep], color="#ad5b11", lw=1.1, ls=":", label="Static V+I")
        ax.set(xlim=window, xticks=ticks, ylim=(-.89, .065), yticks=[-.8, 0])
        ax.set_xticklabels(tl)
        ax.set_title(title, fontsize=8, pad=2.5)
        ax.tick_params(labelsize=7, pad=1, length=2)
        ax.set_ylabel("pu", fontsize=7, labelpad=1)
        if k == 0:
            ax.axvspan(.08, .22, color="gray", alpha=.12)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.50, .451), ncol=4, frameon=False, fontsize=7,
               columnspacing=1.3, handlelength=1.6, handletextpad=.4)
    fig.savefig(OUT / "fig1_wavefield.png", dpi=420)
    plt.close(fig)


def fig3(plt):
    """Run the review-18 Fig. 3 script with only panel (c) label offsets changed."""
    src = (SUP / "fig3_redraw.py").read_text(encoding="utf-8")
    old = """        for x_, y_, wr in zip(zf, dv67, within_rat):
            if x_ > 2.0:
                dx_pt, dy_pt = -26, -15
            elif x_ > 1.0:
                dx_pt, dy_pt = -14, 7
            else:
                dx_pt, dy_pt = 6, (-5 if y_ > -0.5 else 4)
            ax.annotate(f"{y_:.3f}", (x_, y_), textcoords="offset points", xytext=(dx_pt, dy_pt), fontsize=7.4)"""
    new = """        for x_, y_, wr in zip(zf, dv67, within_rat):
            if x_ > 0.4:   # three close points: label centered below each marker
                ax.annotate(f"{y_:.3f}", (x_, y_), textcoords="offset points", xytext=(0, -9),
                            ha="center", va="top", fontsize=7.4)
            else:          # isolated points: label to the right, clear of the marker
                ax.annotate(f"{y_:.3f}", (x_, y_), textcoords="offset points", xytext=(8, -5),
                            ha="left", va="top", fontsize=7.4)"""
    assert src.count(old) == 1
    src = src.replace(old, new)
    assert src.count('(deep sag)') == 1      # panel (a) label: avoid power-quality wording
    src = src.replace('(deep sag)', '(deep valley)')
    old_out = 'FIG_DIR = V8 / "Causal_Voltage_Wavefield_Reconstruction" / "figures"'
    assert src.count(old_out) == 1
    src = src.replace(old_out, f'FIG_DIR = Path(r"{OUT}")')
    src = src.replace('OUT = Path(__file__).resolve().parent', f'OUT = Path(r"{SUP}")')
    ns = {"__name__": "fig3_fix"}
    exec(compile(src, "fig3_redraw_fixed", "exec"), ns)
    ns["main"]()


def fig4(plt):
    setup(plt, legend_fs=7.7, stix=True)
    clk_r5 = pd.read_csv(R5 / "timing" / "WECC时钟_r5.csv")
    clk_r6c = pd.read_csv(R6C / "clock.csv")
    a = clk_r5["compute_ms"].to_numpy(float); b = (clk_r6c["end"] - clk_r6c["arrival"]).to_numpy(float)
    print("fig4 check: VI-Dyn", len(a), "max %.2f" % a.max(), "| AC-Compat", len(b), "max %.2f" % b.max(),
          "median %.2f" % np.median(b), ">17.3:", int((b > 17.3).sum()))

    def ccdf(ax, vals, label, color, ls="-", lw=1.7):
        s = np.sort(vals); c = 1.0 - np.arange(len(s)) / float(len(s))
        if len(s) > 1200:
            idx = np.unique(np.r_[np.linspace(0, len(s) - 300, 600, dtype=int), np.arange(len(s) - 300, len(s))])
            s, c = s[idx], c[idx]
        ax.plot(s, c, ls=ls, color=color, lw=lw, label=label)

    fig, ax = plt.subplots(figsize=(3.5, 2.45), layout="constrained")
    ccdf(ax, a, f"Estimator compute ({len(a):,} fr.)", "#009E73", "-", 1.8)
    ccdf(ax, b, f"Decision-layer arr.$\\to$commit ({len(b):,} fr.)", "#0072B2", "--", 1.8)
    ax.axvline(18.0, color="#D55E00", ls="-.", lw=1.1, label="18-ms fallback cutoff", zorder=1)
    ax.axvline(20.0, color="black", ls=":", lw=1.2, label="20-ms frame budget")
    ax.set_yscale("log"); ax.set_xlim(0, 22); ax.set_ylim(2e-8, 1.3)
    ax.set_xlabel("Latency (ms)", fontsize=8.5)
    ax.set_ylabel(r"$P(\mathrm{latency} > x)$", fontsize=8.5)
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="lower left", fontsize=6.6, frameon=True, framealpha=0.93)
    fig.savefig(OUT / "fig4_clock.png", dpi=400)
    plt.close(fig)


with tempfile.TemporaryDirectory() as tmp:
    os.environ["MPLCONFIGDIR"] = tmp
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for w in which:
        {"1": fig1, "3": fig3, "4": fig4}[w](plt)
        plt.rcdefaults()
print("done")
