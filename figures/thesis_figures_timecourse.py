r"""
Abbildungen für die Masterarbeit - Zeitverlauf-Experiment
=========================================================

Voraussetzung: Die Ergebnis-CSVs enthalten die Spalte
'integrated_intensity_bgsub_meanbg' (Hintergrund = Mittelwert aller
Nicht-Zell-Pixel pro Bild). Diese Spalte schreibt
segmentation/cellpose_gfp_analysis.py automatisch.

Autofluoreszenz-Korrektur: Von jeder Zelle wird das mittlere Signal pro Zelle
des WT ZUM SELBEN ZEITPUNKT abgezogen.

Erzeugte Abbildungen (PNG 300 dpi + PDF, ohne Titel, englische Beschriftung,
Zahlen in wissenschaftlicher Schreibweise):
  fig1_t0_mean_per_strain             Mittelwert t0: A5GFP K1, K2, K6, A5GFP (pooled), pTX-gfp
  fig2_t0_ridgeplot(_asinh)           Verteilungen t0 (linear und arcsinh-skaliert)
  fig2b_t0_cv                         Variationskoeffizient (CV) der Verteilungen aus Abb. 2
  fig4_timecourse_A5GFP               Zeitverlauf A5GFP K1, K2, K6, A5GFP (pooled)
  fig4b_timecourse_A5GFP_and_pTX      wie 4, zusätzlich pTX-gfp (mit G418)
  fig5_timecourse_pTX_with_G418       Zeitverlauf pTX-gfp (with G418)
  fig6_timecourse_pTX_without_G418    Zeitverlauf pTX-gfp (without G418), t0 = with G418
  fig6b_pTX_G418_comparison           5 und 6 in einer Abbildung (Zusatz)
  fig7_heatmap_change_vs_t0           % Änderung vs. t0 + Spalte Mittel ± SD je Stamm
  fig8_timecourse_pTX_without_G418_readded
                                      wie 6, letzter Zeitpunkt = nach erneuter G418-Zugabe
  fig8c_timecourse_pTX_without_vs_readded_G418
                                      wie 6, letzte Woche ohne G418 und nach erneuter
                                      G418-Zugabe direkt nebeneinander
  fig8d_ridgeplot_pTX_without_vs_readded_G418(_asinh)
                                      Verteilungen zu Abb. 8c als Ridgeplot (mit CV)
  fig8b_pTX_before_vs_after_G418_readdition
                                      letzte Woche ohne G418 vs. nach erneuter Zugabe
Dazu CSV-Tabellen mit allen Zahlen.

Nutzung:
    py thesis_figures_timecourse.py --results_dir "<path>\ergebnisse"
Optionen:
    --vertical_ridges       Ridgeplots senkrecht statt waagerecht
    --ridge_whisker p95     Striche im Ridgeplot = mittlere 95 % der Zellen
                            (2,5.-97,5. Perzentil) statt Mittelwert ± 1 SD
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import blended_transform_factory
from scipy.stats import gaussian_kde

# ---------------------------------------------------------------------------
# Konfiguration: Zuordnung Ordner-/Strain-Name -> Rolle und Beschriftung
# (reguläre Ausdrücke, Groß-/Kleinschreibung egal)
# ---------------------------------------------------------------------------
STRAIN_PATTERNS = {
    "K1": r"^act5[-_ ]?gfp[-_ ]?k1$",
    "K2": r"^act5[-_ ]?gfp[-_ ]?k2$",
    "K6": r"^act5[-_ ]?gfp[-_ ]?k6$",
    "PTX": r"^ptx[-_ ]?gfp$",
    "PTX_NOG418": r"^ptx[-_ ]?gfp[-_ ]?(ohne|without|no|wo|minus)[-_ ]?g418$",
    "PTX_READD": r"^ptx[-_ ]?gfp[-_ ]?(ohne|without|no|wo)[-_ ]?g418[-_ ]?"
                 r"(wieder|re)[-_ ]?(mit|with)?[-_ ]?g418$",
    "WT": r"^(wt|wildtyp|wildtype|wild[-_ ]type|ax2|ax3|ax4)$",
}
GFP = r"$\mathit{gfp}$"
LABEL = {
    "K1": "A5GFP K1",
    "K2": "A5GFP K2",
    "K6": "A5GFP K6",
    "POOL": "A5GFP (pooled)",
    "PTX": f"pTX-{GFP}",
    "PTX_WITH": f"pTX-{GFP}(with G418)",
    "PTX_WITHOUT": f"pTX-{GFP}(without G418)",
}
READD_TEXT = "after G418\nre-addition"
Y_LABEL = "Mean integrated GFP intensity\nper cell (WT-corrected) [a.u.]"          # Balkendiagramme
RIDGE_LABEL = "Integrated GFP intensity per cell (WT-corrected) [a.u.]"              # Ridgeplots

# Farben: Stämme (kategorisch, feste Reihenfolge, CVD-geprüft)
COLOR = {"K1": "#257de0", "K2": "#f47230", "K6": "#00b894", "PTX": "#f2a600",
         "POOL": "#6b6b6b", "PTX_WITH": "#f2a600", "PTX_WITHOUT": "#a3376f"}
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
ACT5 = ["K1", "K2", "K6"]

plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular",
    "pdf.fonttype": 42, "svg.fonttype": "none",
})


# ---------------------------------------------------------------------------
# Daten laden
# ---------------------------------------------------------------------------
def fix_day_strain(df):
    """Datum aus dem Strain-Namen lösen, falls Ordner mit '-' statt '_' benannt war."""
    pat = re.compile(r"^(\d{8})[_\-\s]+(.+)$")
    mapping = {}
    for s in df["strain"].dropna().unique():
        m = pat.match(str(s))
        mapping[s] = (m.group(1), m.group(2)) if m else (None, str(s))
    if "day" not in df.columns:
        df["day"] = np.nan
    from_name = df["strain"].map(lambda s: mapping.get(s, (None, s))[0])
    day = df["day"].where(df["day"].notna(), from_name)
    df["day"] = day.astype(str).str.replace(r"\.0$", "", regex=True)
    df["strain"] = df["strain"].map(lambda s: mapping.get(s, (None, s))[1])
    return df


def load(results_dir, value_col):
    files = sorted(Path(results_dir).glob("*_results.csv"))
    if not files:
        raise FileNotFoundError(f"Keine '*_results.csv' in {results_dir}.")
    df = fix_day_strain(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    if value_col not in df.columns:
        raise ValueError(
            f"Spalte '{value_col}' fehlt. Die Bilder mit der aktuellen segmentation/cellpose_gfp_analysis.py auswerten "
            f"(oder --value_col integrated_intensity_bgsub für die 5%-Perzentil-Methode).")

    def role_of(s):
        name = str(s).strip().lower()
        for role, pat in STRAIN_PATTERNS.items():
            if re.match(pat, name, flags=re.I):
                return role
        return None

    df["role"] = df["strain"].map(role_of)
    print("Gefundene Strains -> Rolle:")
    for s in sorted(df["strain"].unique()):
        print(f"  {s:<25} -> {role_of(s) or '(ignoriert)'}")
    df = df[df["role"].notna()].copy()
    missing = [r for r in ["K1", "K2", "K6", "PTX", "WT"] if r not in set(df["role"])]
    if missing:
        raise ValueError(f"Keine Daten für {missing}. STRAIN_PATTERNS oben im Skript anpassen.")

    # Zeitpunkte: t0 = erster Messtag, danach Wochen anhand des Datums
    dates = pd.to_datetime(df["day"], format="%Y%m%d", errors="coerce")
    if dates.isna().any():
        bad = sorted(df.loc[dates.isna(), "day"].unique())
        raise ValueError(f"Datum nicht lesbar: {bad} (erwartet JJJJMMTT).")
    t0 = dates.min()
    df["week"] = ((dates - t0).dt.days / 7).round().astype(int)
    df["tp"] = df["week"].map(lambda w: "t0" if w == 0 else f"week {w}")
    print("\nZeitpunkte:")
    for d, g in df.groupby("day"):
        print(f"  {d} -> {g['tp'].iloc[0]}")
    return df


def wt_correct(df, value_col):
    wt = df[df["role"] == "WT"].groupby("week")[value_col].mean()
    if wt.empty:
        raise ValueError("Keine WT-Daten.")
    fallback = wt.mean()
    corr_by_week = {}
    for w in sorted(df["week"].unique()):
        if w in wt.index:
            corr_by_week[w] = wt[w]
        else:
            corr_by_week[w] = fallback
            print(f"WARNUNG: Kein WT bei week {w}; verwende WT-Mittel über alle Zeitpunkte "
                  f"({fallback:.4g}).")
    df["wt_mean"] = df["week"].map(corr_by_week)
    df["signal"] = df[value_col] - df["wt_mean"]
    return df


def summarize(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, 0
    sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return v.mean(), sem, len(v)


def subset(df, role, week=None):
    d = df[df["role"].isin(ACT5)] if role == "POOL" else df[df["role"] == role]
    return d if week is None else d[d["week"] == week]


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Formatierung
# ---------------------------------------------------------------------------
def sci(v, digits=None):
    """Zahl als a×10^b (mathtext). digits=None: Mantisse ohne überflüssige Nullen."""
    if v is None or not np.isfinite(v):
        return "n/a"
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    d = 2 if digits is None else digits
    if abs(round(m, d)) >= 10:
        e += 1
        m = v / 10 ** e
    ms = f"{m:.{d}f}"
    if digits is None:
        ms = ms.rstrip("0").rstrip(".")
    return rf"${ms}\times10^{{{e}}}$"


def cv_label(rv):
    """CV der Einzelzellwerte (SD / Mittelwert) als Text für die Ridgeplots."""
    rv = np.asarray(rv, float)
    m = rv.mean()
    return f"CV = {rv.std(ddof=1) / m:.2f}" if m > 0 else "CV = n/a"


def n_text(n):
    return f"n = {sci(n, 2)}"


SCI_FMT = FuncFormatter(lambda v, p: sci(v))


def save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {name}.png/.pdf")


def style_axes(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, linewidth=0.8, zorder=1)
    ax.yaxis.set_major_formatter(SCI_FMT)


def tp_label(w):
    return "t0" if w == 0 else f"week {w}"


def shades(hex_color, k):
    """Farbverlauf eines Stammes: hell (früh) -> Grundfarbe -> dunkel (spät)."""
    base = np.array(to_rgb(hex_color))
    light = base + (1 - base) * 0.62
    dark = base * 0.6
    if k == 1:
        return [tuple(base)]
    out = []
    for t in np.linspace(0, 1, k):
        c = light + (base - light) * (t / 0.5) if t <= 0.5 else base + (dark - base) * ((t - 0.5) / 0.5)
        out.append(tuple(np.clip(c, 0, 1)))
    return out


def plain(s):
    """Mathtext für CSV entfernen."""
    return re.sub(r"\$\\mathit\{(.*?)\}\$", r"\1", s)


# ---------------------------------------------------------------------------
# Abb. 1 / 3a: Mittelwert t0
# ---------------------------------------------------------------------------
def fig_mean_bars(df, roles, out_dir, name, rows):
    fig, ax = plt.subplots(figsize=(1.3 * len(roles) + 2.2, 4.3))
    labels = []
    for i, r in enumerate(roles):
        m, sem, n = summarize(subset(df, r, 0)["signal"])
        rows.append({"figure": name, "strain": plain(LABEL[r]), "timepoint": "t0", "mean": m,
                     "sem": sem, "n_cells": n})
        ax.bar(i, m, width=0.62, color=COLOR[r], edgecolor="white", linewidth=1, zorder=2)
        ax.errorbar(i, m, yerr=sem, color=INK, capsize=4, linewidth=1.1, zorder=3)
        labels.append(f"{LABEL[r]}\n{n_text(n)}")
    ax.set_xticks(range(len(roles)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(Y_LABEL)
    style_axes(ax)
    save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# Abb. 2 / 3b: Ridgeplots t0
# ---------------------------------------------------------------------------
def _nice_ticks(lo, hi):
    t = [0.0]
    for e in range(0, 9):
        for m in (1, 2, 5):
            v = m * 10 ** e
            t += [v, -v]
    return sorted(x for x in t if lo <= x <= hi)


def fig_ridges(df, roles, out_dir, name, vertical=False, rows=None, scale="linear",
               asinh_c=None, whisker="sd", groups=None, top_label=None, footnote=None):
    """
    scale='linear' oder 'asinh' (wie log, aber für Werte <= 0 definiert; Achse in
    Originalwerten). whisker='sd': Punkt = Mittelwert, Strich = ±1 SD;
    whisker='p95': Strich = 2,5.-97,5. Perzentil (mittlere 95 % der Zellen).
    """
    # groups: [(schlüssel, beschriftung, werte, farbe)]; ohne Angabe = Stämme bei t0
    if groups is None:
        groups = [(r, LABEL[r], subset(df, r, 0)["signal"].dropna().values, COLOR[r])
                  for r in roles]
    lab_of = {g[0]: g[1] for g in groups}
    col_of = {g[0]: g[3] for g in groups}
    raw = {g[0]: np.asarray(g[2], float) for g in groups}
    raw = {r: v[np.isfinite(v)] for r, v in raw.items()}
    raw = {r: v for r, v in raw.items() if len(v) >= 2}
    roles = [g[0] for g in groups]
    c = asinh_c
    fwd = (lambda v: np.arcsinh(np.asarray(v, float) / c)) if scale == "asinh" \
        else (lambda v: np.asarray(v, float))
    data = {r: fwd(v) for r, v in raw.items()}
    allv = np.concatenate(list(data.values()))
    lo, hi = np.percentile(allv, [0.5, 99.5])
    pad = (hi - lo) * 0.05
    hi = hi + pad
    # untere Grenze so weit, dass jede Verteilung ausgelaufen ist (< 1 % ihres Maximums)
    kdes = {r: gaussian_kde(v) for r, v in data.items()}
    # KDE läuft um ca. 4 Bandbreiten über den kleinsten Wert hinaus
    wide_lo = min(v.min() - 4 * kdes[r].factor * v.std(ddof=1) for r, v in data.items())
    wide = np.linspace(wide_lo, hi, 4000)
    lo_lim = lo - pad
    for k in kdes.values():
        dd = k(wide)
        lo_lim = min(lo_lim, wide[int(np.argmax(dd > dd.max() * 0.01))])
    lo_lim -= 0.02 * (hi - lo_lim)
    grid = np.linspace(lo_lim, hi, 600)
    order = [r for r in roles if r in data]

    def apply_signal_axis(axis):
        if scale == "asinh":
            lo_o, hi_o = c * np.sinh(grid[0]), c * np.sinh(grid[-1])
            min_gap = (grid[-1] - grid[0]) / 11
            keep = [0.0] if lo_o <= 0 <= hi_o else []
            tv = _nice_ticks(lo_o, hi_o)
            for side in (sorted(v for v in tv if v > 0),
                         sorted((v for v in tv if v < 0), reverse=True)):
                last = 0.0
                for v in side:
                    tpos = np.arcsinh(v / c)
                    if abs(tpos - last) >= min_gap:
                        keep.append(v)
                        last = tpos
            keep = sorted(v for v in keep if v >= 0)
            pos = [np.arcsinh(v / c) for v in keep]
        else:
            keep = [t for t in MaxNLocator(6).tick_values(0, grid[-1]) if 0 <= t <= grid[-1]]
            pos = keep
        inside = [(p_, v) for p_, v in zip(pos, keep) if grid[0] <= p_ <= grid[-1]]
        pos, keep = [p_ for p_, _ in inside], [v for _, v in inside]
        axis.set_ticks(pos)
        texts = axis.set_ticklabels([sci(v) for v in keep])
        for t, v in zip(texts, keep):
            if v == 0:
                t.set_fontweight("bold")
                t.set_color(INK)

    def whisker_of(rv):
        mu = rv.mean()
        if whisker == "p95":
            a, b = np.percentile(rv, [2.5, 97.5])
        else:
            sd = rv.std(ddof=1)
            a, b = mu - sd, mu + sd
        tm, ta, tb = fwd(mu), fwd(a), fwd(b)
        return mu, a, b, tm, [[tm - ta], [tb - tm]]

    fig_w = 7.8
    if vertical:
        fig, ax = plt.subplots(figsize=(1.35 * len(order) + 2.2, 4.8))
    else:
        fig, ax = plt.subplots(figsize=(fig_w, 0.95 * len(order) + 1.3))
    step = 0.75
    labels, ypos = [], []
    for i, r in enumerate(order):
        v, rv = data[r], raw[r]
        dens = kdes[r](grid)
        mu, a, b, tm, err = whisker_of(rv)
        if vertical:
            base = i - 0.32
            x = base + dens / dens.max() * 0.72
            ax.fill_betweenx(grid, base, x, color=col_of[r], alpha=0.75, linewidth=0, zorder=2)
            ax.plot(x, grid, color=col_of[r], linewidth=1.2, zorder=3)
            ax.plot([base, base], [grid[0], grid[-1]], color=INK2, linewidth=0.6, zorder=2)
            ax.errorbar(base - 0.07, tm, yerr=err, fmt="o", color=INK, ms=4, capsize=3,
                        linewidth=1.1, zorder=4)
            ax.text(i, 1.01, cv_label(rv), transform=blended_transform_factory(ax.transData,
                    ax.transAxes), ha="center", va="bottom", fontsize=8.5, color=INK)
        else:
            y0 = (len(order) - 1 - i) * step
            y = y0 + dens / dens.max() * 0.95
            ax.fill_between(grid, y0, y, color=col_of[r], alpha=0.75, linewidth=0, zorder=2 + i)
            ax.plot(grid, y, color=col_of[r], linewidth=1.2, zorder=2 + i)
            ax.plot([grid[0], grid[-1]], [y0, y0], color=INK2, linewidth=0.6, zorder=2 + i)
            ax.errorbar(tm, y0 + 0.07, xerr=err, fmt="o", color=INK, ms=4, capsize=3,
                        linewidth=1.1, zorder=20)
            ypos.append(y0 + 0.3)
            ax.text(1.01, y0 + 0.3, cv_label(rv), transform=blended_transform_factory(
                    ax.transAxes, ax.transData), ha="left", va="center", fontsize=8.5, color=INK)
        labels.append(f"{lab_of[r]}\n{n_text(len(rv))}")
        if rows is not None:
            rows.append({"figure": name, "scale": scale, "strain": plain(lab_of[r]),
                         "mean": mu, "sd": rv.std(ddof=1), "median": np.median(rv),
                         "p2_5": np.percentile(rv, 2.5), "p97_5": np.percentile(rv, 97.5),
                         "n_cells": len(rv)})
    if vertical:
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_ylim(grid[0], grid[-1])
        ax.set_ylabel(RIDGE_LABEL)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK, linewidth=1.8, zorder=1)
        apply_signal_axis(ax.yaxis)
    else:
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axvline(0, color=INK, linewidth=1.8, zorder=1)
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(-0.1, (len(order) - 1) * step + 1.05)
        ax.set_xlabel(RIDGE_LABEL)
        apply_signal_axis(ax.xaxis)
    if top_label:
        ax.text(0.0, 1.02, top_label, transform=ax.transAxes, va="bottom", ha="left", fontsize=10)
    if footnote:
        fig.canvas.draw()
        lab = ax.xaxis.label if not vertical else None
        y_f = (ax.transAxes.inverted().transform((0, lab.get_window_extent().y0))[1] - 0.02
               if lab is not None else -0.15)
        ax.text(0.0, y_f, footnote, transform=ax.transAxes, va="top", ha="left", fontsize=8,
                color=INK2)
    save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# Abb. 4, 5, 6, 8: Balken über die Zeit
# ---------------------------------------------------------------------------
def bars_for(df, role, color_key, t0_from=None, replace=None):
    """
    Liste der Balken eines Stammes über alle Wochen.
    t0_from: Rolle, deren t0-Wert verwendet wird. replace: {woche: rolle} ersetzt
    die Messung dieser Woche (z.B. nach erneuter G418-Zugabe).
    """
    replace = replace or {}
    weeks = sorted(set(subset(df, role)["week"]) | ({0} if t0_from else set())
                   | set(replace))
    cols = shades(COLOR[color_key], len(weeks))
    out = []
    for w, col in zip(weeks, cols):
        src = replace.get(w) or (t0_from if (w == 0 and t0_from) else role)
        d = subset(df, src, w)
        m, sem, n = summarize(d["signal"])
        if n == 0:
            continue
        out.append({"week": w, "tick": tp_label(w), "src": src, "mean": m, "sem": sem, "n": n,
                    "color": col, "note": READD_TEXT if w in replace else None})
    return out


def ylim_for(*bar_lists, headroom=1.15):
    tops = [b["mean"] + (b["sem"] if np.isfinite(b["sem"]) else 0) for bl in bar_lists for b in bl]
    bots = [b["mean"] - (b["sem"] if np.isfinite(b["sem"]) else 0) for bl in bar_lists for b in bl]
    top = max(tops) * headroom if max(tops) > 0 else 0
    bot = min(0, min(bots) * 1.1)
    return bot, top


def draw_bars(clusters, out_dir, name, cluster_labels, ylim=None, footnote=None, rows=None,
              strain_label=None):
    """clusters: Liste von Balkenlisten (aus bars_for)."""
    single = len(clusters) == 1
    nmax = max(len(c) for c in clusters)
    if single:
        fig, ax = plt.subplots(figsize=(max(4.2, 0.95 * nmax + 1.8), 4.5))
    else:
        fig, ax = plt.subplots(figsize=(max(6, 0.42 * nmax * len(clusters) + 2.0), 5.2))
    width = 0.82 / nmax
    ticks, ticklabels, centers = [], [], []
    for ci, bars in enumerate(clusters):
        xs = []
        for j, b in enumerate(bars):
            x = j if single else ci - 0.41 + width * (j + 0.5)
            bw = 0.68 if single else width
            ax.bar(x, b["mean"], width=bw, color=b["color"], edgecolor="white", linewidth=1,
                   zorder=2)
            ax.errorbar(x, b["mean"], yerr=b["sem"], color=INK, capsize=3 if single else 2,
                        linewidth=1, zorder=3)
            if b["note"]:
                top = b["mean"] + (b["sem"] if np.isfinite(b["sem"]) else 0)
                ax.annotate(b["note"], (x, top), xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, color=INK)
            ticks.append(x)
            ticklabels.append(f"{b['tick']}\n{n_text(b['n'])}" if single
                              else f"{b['tick']}  ({n_text(b['n'])})")
            xs.append(x)
            if rows is not None:
                rows.append({"figure": name, "strain": plain(cluster_labels[ci]),
                             "timepoint": b["tick"], "data_from": b["src"], "mean": b["mean"],
                             "sem": b["sem"], "n_cells": b["n"]})
        centers.append(np.mean(xs) if xs else ci)
    ax.set_xticks(ticks)
    if single:
        ax.set_xticklabels(ticklabels, fontsize=8.5)
        ax.text(0.0, 1.02, strain_label or cluster_labels[0], transform=ax.transAxes,
                va="bottom", ha="left", fontsize=10)
    else:
        ax.set_xticklabels(ticklabels, rotation=45, ha="right", rotation_mode="anchor",
                           fontsize=8)
        # Stammname mittig unter den schrägen Beschriftungen seines Clusters
        fig.canvas.draw()
        inv = ax.transData.inverted()
        lbls = ax.get_xticklabels()
        centers, k = [], 0
        for bars in clusters:
            bb = [lbls[k + i].get_window_extent() for i in range(len(bars))]
            k += len(bars)
            # Mitte zwischen den unteren Textenden und der Mitte des gesamten Textblocks
            x_low = np.mean([b.x0 for b in bb])
            x_box = (min(b.x0 for b in bb) + max(b.x1 for b in bb)) / 2
            centers.append(inv.transform(((x_low + x_box) / 2, 0))[0])
        sec = ax.secondary_xaxis("bottom")
        sec.set_xticks(centers)
        sec.set_xticklabels(cluster_labels, fontsize=10)
        sec.tick_params(length=0)
        fig.canvas.draw()
        h = max(t.get_window_extent().height for t in ax.get_xticklabels())
        sec.spines["bottom"].set_position(("outward", h * 72 / fig.dpi + 6))
        sec.spines["bottom"].set_visible(False)
    if footnote:
        fig.canvas.draw()
        inv = ax.transAxes.inverted()
        boxes = [t.get_window_extent() for t in ax.get_xticklabels()]
        if not single:
            boxes += [t.get_window_extent() for t in sec.get_xticklabels()]
        ymin = min(inv.transform((0, b.y0))[1] for b in boxes) if boxes else -0.15
        ax.text(0.0, ymin - 0.03, footnote, transform=ax.transAxes, fontsize=8,
                color=INK2, va="top")
    ax.set_ylabel(Y_LABEL)
    if ylim:
        ax.set_ylim(*ylim)
    style_axes(ax)
    save(fig, out_dir, name)


def fig_g418_comparison(df, out_dir, name):
    weeks = sorted(df["week"].unique())
    fig, ax = plt.subplots(figsize=(1.0 + 0.9 * len(weeks) + 1.8, 4.3))
    w_ = 0.36
    for j, w in enumerate(weeks):
        for k, (role, key) in enumerate([("PTX", "PTX_WITH"), ("PTX_NOG418", "PTX_WITHOUT")]):
            if w == 0 and role == "PTX_NOG418":
                continue
            m, sem, n = summarize(subset(df, role, w)["signal"])
            if n == 0:
                continue
            x = j if w == 0 else j - w_ / 2 + k * w_
            ax.bar(x, m, width=w_, color=COLOR[key], edgecolor="white", linewidth=1, zorder=2)
            ax.errorbar(x, m, yerr=sem, color=INK, capsize=3, linewidth=1, zorder=3)
    ax.set_xticks(range(len(weeks)))
    ax.set_xticklabels([tp_label(w) for w in weeks])
    ax.legend(handles=[Patch(facecolor=COLOR["PTX_WITH"], label=LABEL["PTX_WITH"]),
                       Patch(facecolor=COLOR["PTX_WITHOUT"], label=LABEL["PTX_WITHOUT"])],
              frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_ylabel(Y_LABEL)
    style_axes(ax)
    save(fig, out_dir, name)


# ---------------------------------------------------------------------------
# Abb. 7: Heatmap
# ---------------------------------------------------------------------------
def fig_heatmap(df, out_dir, name):
    roles = ["K1", "K2", "K6", "POOL", "PTX"]
    weeks = [w for w in sorted(df["week"].unique()) if w > 0
             and any(len(subset(df, r, w)) for r in roles)]
    mat = np.full((len(roles), len(weeks)), np.nan)
    recs = []
    for i, r in enumerate(roles):
        m0 = summarize(subset(df, r, 0)["signal"])[0]
        if not np.isfinite(m0) or m0 <= 0:
            print(f"WARNUNG: {plain(LABEL[r])}: Mittelwert bei t0 <= 0 ({m0:.4g}) nach WT-Abzug; "
                  f"prozentuale Änderung nicht berechenbar (n/a).")
        for j, w in enumerate(weeks):
            m = summarize(subset(df, r, w)["signal"])[0]
            if np.isfinite(m0) and m0 > 0 and np.isfinite(m):
                mat[i, j] = (m / m0 - 1) * 100
            recs.append({"strain": plain(LABEL[r]), "timepoint": tp_label(w), "mean_t0": m0,
                         "mean": m, "change_vs_t0_pct": mat[i, j]})
    row_mean = np.array([np.nanmean(r) if np.isfinite(r).any() else np.nan for r in mat])
    row_sd = np.array([np.nanstd(r, ddof=1) if np.isfinite(r).sum() > 1 else np.nan for r in mat])
    for i, r in enumerate(roles):
        recs.append({"strain": plain(LABEL[r]), "timepoint": "mean over weeks",
                     "change_vs_t0_pct": row_mean[i], "sd_over_weeks_pct": row_sd[i]})
    pd.DataFrame(recs).to_csv(out_dir / f"{name}.csv", index=False)

    full = np.column_stack([mat, row_mean])
    vmax = np.nanmax(np.abs(full)) if np.isfinite(full).any() else 1
    nc = len(weeks) + 1
    fig, ax = plt.subplots(figsize=(1.05 * len(weeks) + 1.6 + 3.0, 0.55 * len(roles) + 1.2))
    im = ax.imshow(full, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto",
                   extent=(-0.5, nc - 0.5, len(roles) - 0.5, -0.5))
    for i in range(len(roles)):
        for j in range(nc):
            v = full[i, j]
            if j < len(weeks):
                txt = f"{v:+.0f}%" if np.isfinite(v) else "n/a"
            else:
                sd = row_sd[i]
                txt = (f"{v:+.0f} ± {sd:.0f}%" if np.isfinite(sd) else f"{v:+.0f}%") \
                    if np.isfinite(v) else "n/a"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9,
                    fontweight="bold" if j == len(weeks) else "normal",
                    color="white" if np.isfinite(v) and abs(v) > 0.6 * vmax else INK)
    ax.axvline(len(weeks) - 0.5, color=INK, linewidth=1.4)
    ax.set_xticks(range(nc))
    ax.set_xticklabels([tp_label(w) for w in weeks] + ["Mean ± SD\n(all weeks)"])
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels([LABEL[r] for r in roles])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Change vs. t0 (%)")
    cb.outline.set_visible(False)
    save(fig, out_dir, name)



# ---------------------------------------------------------------------------
# Streubreite der Verteilungen
# ---------------------------------------------------------------------------
def dispersion(values):
    """
    Kennzahlen zur Streubreite einer Verteilung (Einzelzellwerte).
      cv           = SD / Mittelwert           (klassischer Variationskoeffizient)
      robust_cv    = IQR / Median              (robust gegen Ausreißer und Schiefe)
      qcd          = (Q3 - Q1) / (Q3 + Q1)     (Quartil-Dispersionskoeffizient, 0-1)
      p90_p10      = P90 / P10                 (nur wenn P10 > 0)
      frac_le_0    = Anteil Zellen mit Wert <= 0 (kein Signal über Hintergrund)
    Relative Maße werden nicht berechnet (NaN), wenn Mittelwert bzw. Median <= 0.
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {"n_cells": len(v)}
    mean, sd, med = v.mean(), v.std(ddof=1), np.median(v)
    q1, q3, p10, p90 = np.percentile(v, [25, 75, 10, 90])
    iqr = q3 - q1
    return {
        "n_cells": len(v), "mean": mean, "sd": sd, "median": med, "q1": q1, "q3": q3,
        "iqr": iqr, "p10": p10, "p90": p90,
        "cv": sd / mean if mean > 0 else np.nan,
        "robust_cv": iqr / med if med > 0 else np.nan,
        "qcd": iqr / (q3 + q1) if (q3 + q1) > 0 else np.nan,
        "p90_p10": p90 / p10 if p10 > 0 else np.nan,
        "frac_le_0": float((v <= 0).mean()),
    }


def print_dispersion(rows, title):
    print(f"\n{title}")
    print(f"  {'Strain':<34}{'Measure':<16}{'n':>7}{'CV':>8}{'robust CV':>11}{'QCD':>7}"
          f"{'P90/P10':>9}{'<=0':>7}")
    f = lambda v, fmt: fmt.format(v) if v is not None and np.isfinite(v) else "-"
    for r in rows:
        print(f"  {r['strain'][:33]:<34}{r['measure']:<16}{r.get('n_cells', 0):>7}"
              f"{f(r.get('cv'), '{:.2f}'):>8}{f(r.get('robust_cv'), '{:.2f}'):>11}"
              f"{f(r.get('qcd'), '{:.2f}'):>7}{f(r.get('p90_p10'), '{:.1f}'):>9}"
              f"{f(r.get('frac_le_0', np.nan) * 100, '{:.1f}%'):>7}")


def fig_cv(tab, labels, colors, out_dir, name):
    """
    Variationskoeffizient (CV = SD / Mittelwert) der integrierten GFP-Intensität pro Stamm.
    tab: Tabelle aus dispersion(); labels: [(name_in_tabelle, anzeige_name)].
    """
    t = tab[tab["measure"] == "integrated"]
    vals = []
    for pl, _ in labels:
        r = t[t["strain"] == pl]
        vals.append(float(r["cv"].iloc[0]) if len(r) and pd.notna(r["cv"].iloc[0]) else np.nan)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(5.2, 0.45 * n + 1.1))
    for i, ((pl, _), v) in enumerate(zip(labels, vals)):
        if np.isfinite(v):
            ax.barh(i, v, height=0.62, color=colors[pl], edgecolor="white", linewidth=1, zorder=2)
            ax.text(v, i, f" {v:.2f}", va="center", ha="left", fontsize=8.5, color=INK)
        else:
            ax.text(0, i, " n/a", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([d for _, d in labels])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    vmax = np.nanmax(vals) if np.isfinite(vals).any() else 1
    ax.set_xlim(0, vmax * 1.15)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Coefficient of variation (SD / mean)")
    save(fig, out_dir, name)


def dispersion_tables(df, value_col, out_dir, t0_roles):
    """Tabellen zur Streubreite: integriertes Signal und mittlere Intensität, WT-korrigiert."""
    measures = [("integrated", "signal")]
    mi_col = value_col.replace("integrated_intensity", "mean_intensity")
    if mi_col != value_col and mi_col in df.columns:
        wt = df[df["role"] == "WT"].groupby("week")[mi_col].mean()
        df["_mi"] = df[mi_col] - df["week"].map(wt).fillna(wt.mean())
        measures.append(("mean_intensity", "_mi"))
    else:
        print(f"Hinweis: Spalte '{mi_col}' fehlt - Streubreite nur für das integrierte Signal.")
    names = dict(LABEL, PTX_NOG418=LABEL["PTX_WITHOUT"],
                 PTX_READD=f"pTX-{GFP}(without G418, G418 re-added)")
    rows = []
    for role in ["K1", "K2", "K6", "POOL", "PTX", "PTX_NOG418", "PTX_READD"]:
        for w in sorted(df["week"].unique()):
            d = subset(df, role, w)
            if len(d) == 0:
                continue
            for mname, col in measures:
                rows.append({"strain": plain(names[role]), "timepoint": tp_label(w),
                             "measure": mname, **dispersion(d[col])})
    allt = pd.DataFrame(rows)
    allt.to_csv(out_dir / "dispersion_all_timepoints.csv", index=False)
    t0_names = [plain(names[r]) for r in t0_roles]
    t0 = allt[(allt["timepoint"] == "t0") & allt["strain"].isin(t0_names)]
    t0.to_csv(out_dir / "fig2_t0_dispersion.csv", index=False)
    print_dispersion(t0.to_dict("records"), "Streubreite bei t0 (Stämme der Ridgeplots):")

    col_of = dict(COLOR, PTX_NOG418=COLOR["PTX_WITHOUT"], PTX_READD=COLOR["PTX_WITH"])
    colors = {plain(names[r]): col_of[r] for r in names if r in col_of}
    fig_cv(t0, [(plain(names[r]), names[r]) for r in t0_roles], colors, out_dir, "fig2b_t0_cv")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out_dir", default=None, help="Standard: results_dir/abbildungen_arbeit")
    ap.add_argument("--value_col", default="integrated_intensity_bgsub_meanbg")
    ap.add_argument("--vertical_ridges", action="store_true",
                    help="Ridgeplots senkrecht (Signal auf der y-Achse)")
    ap.add_argument("--ridge_whisker", choices=["sd", "p95"], default="sd",
                    help="Striche im Ridgeplot: sd = Mittelwert ± 1 SD (Standard), "
                         "p95 = mittlere 95 %% der Zellen (2,5.-97,5. Perzentil)")
    args = ap.parse_args()

    if not Path(args.results_dir).is_dir():
        drive = Path(args.results_dir).drive
        hint = (f" Laufwerk '{drive}' ist auf diesem Rechner nicht vorhanden - Festplatte "
                f"angeschlossen? Laufwerksbuchstaben im Explorer unter 'Dieser PC' prüfen."
                if drive and not Path(drive + "\\").exists() else "")
        raise SystemExit(f"FEHLER: Ordner nicht gefunden: {args.results_dir}.{hint}")
    out = Path(args.out_dir) if args.out_dir else Path(args.results_dir) / "abbildungen_arbeit"
    out.mkdir(parents=True, exist_ok=True)

    df = wt_correct(load(args.results_dir, args.value_col), args.value_col)
    print(f"\nSignal: {args.value_col} minus WT-Mittel desselben Zeitpunkts")
    wt_tab = df.groupby("week")["wt_mean"].first()
    print("WT-Mittel pro Zeitpunkt:", ", ".join(f"{tp_label(k)}: {v:.4g}" for k, v in wt_tab.items()))

    rows_mean, rows_dist, rows_tc = [], [], []
    print(f"\nAbbildungen in {out}:")
    T0_ROLES = ["K1", "K2", "K6", "POOL", "PTX"]
    fig_mean_bars(df, T0_ROLES, out, "fig1_t0_mean_per_strain", rows_mean)

    c = float(df.loc[(df["role"] == "WT") & (df["week"] == 0), "signal"].std(ddof=1))
    if not np.isfinite(c) or c <= 0:
        c = float(np.nanstd(df["signal"])) or 1.0
    rk = dict(vertical=args.vertical_ridges, rows=rows_dist, whisker=args.ridge_whisker)
    fig_ridges(df, T0_ROLES, out, "fig2_t0_ridgeplot", **rk)
    fig_ridges(df, T0_ROLES, out, "fig2_t0_ridgeplot_asinh", scale="asinh", asinh_c=c, **rk)

    TC_ROLES = ACT5 + ["POOL"]
    draw_bars([bars_for(df, r, r) for r in TC_ROLES], out, "fig4_timecourse_A5GFP",
              [LABEL[r] for r in TC_ROLES], rows=rows_tc)
    # Abb. 4b: wie Abb. 4, zusätzlich pTX-gfp (mit G418) als fünfter Cluster
    draw_bars([bars_for(df, r, r) for r in TC_ROLES] + [bars_for(df, "PTX", "PTX")], out,
              "fig4b_timecourse_A5GFP_and_pTX", [LABEL[r] for r in TC_ROLES] + [LABEL["PTX"]])

    b5 = bars_for(df, "PTX", "PTX_WITH")
    has_nog = (df["role"] == "PTX_NOG418").any()
    has_readd = (df["role"] == "PTX_READD").any()
    b6 = bars_for(df, "PTX_NOG418", "PTX_WITHOUT", t0_from="PTX") if has_nog else []
    b8 = []
    if has_nog and has_readd:
        w_re = int(subset(df, "PTX_READD")["week"].min())
        nog = subset(df, "PTX_NOG418")
        b8 = bars_for(df, "PTX_NOG418", "PTX_WITHOUT", t0_from="PTX", replace={w_re: "PTX_READD"})
        b8 = [b for b in b8 if b["week"] <= w_re]
    yl = ylim_for(b5, b6, b8)
    note_t0 = f"t0: value of {LABEL['PTX_WITH']}"

    draw_bars([b5], out, "fig5_timecourse_pTX_with_G418", [LABEL["PTX_WITH"]], ylim=yl,
              rows=rows_tc)
    if has_nog:
        draw_bars([b6], out, "fig6_timecourse_pTX_without_G418", [LABEL["PTX_WITHOUT"]],
                  ylim=yl, footnote=note_t0, rows=rows_tc)
        fig_g418_comparison(df, out, "fig6b_pTX_G418_comparison")
    else:
        print("WARNUNG: Kein pTX-GFP ohne G418 gefunden - Abb. 6 und 8 entfallen.")

    fig_heatmap(df, out, "fig7_heatmap_change_vs_t0")

    if b8:
        draw_bars([b8], out, "fig8_timecourse_pTX_without_G418_readded",
                  [LABEL["PTX_WITHOUT"]], ylim=yl, footnote=note_t0, rows=rows_tc)
        prev_weeks = sorted(w for w in nog["week"].unique() if w < w_re)
        if prev_weeks:
            wp = prev_weeks[-1]
            before = [b for b in bars_for(df, "PTX_NOG418", "PTX_WITHOUT", t0_from="PTX")
                      if b["week"] == wp][0]
            after = [b for b in b8 if b["week"] == w_re][0]
            before = dict(before, tick=f"{tp_label(wp)}\nwithout G418",
                          color=shades(COLOR["PTX_WITHOUT"], 1)[0], note=None)
            after = dict(after, tick=f"{tp_label(w_re)}\nafter G418 re-addition",
                         color=shades(COLOR["PTX_WITH"], 1)[0], note=None)
            draw_bars([[before, after]], out, "fig8b_pTX_before_vs_after_G418_readdition",
                      [LABEL["PTX_WITHOUT"]], rows=rows_tc, strain_label=LABEL["PTX"],
                      ylim=ylim_for([before, after]))
        # Abb. 8c: wie Abb. 6/8, in der letzten Woche ohne G418 und nach erneuter
        # G418-Zugabe direkt nebeneinander
        b6_all = bars_for(df, "PTX_NOG418", "PTX_WITHOUT", t0_from="PTX")
        same_week = [b for b in b6_all if b["week"] == w_re]
        if same_week:
            b8c = [b for b in b6_all if b["week"] < w_re]
            b8c.append(dict(same_week[0], tick=f"{tp_label(w_re)}\nwithout G418"))
            readd = [b for b in b8 if b["week"] == w_re][0]
            b8c.append(dict(readd, tick=f"{tp_label(w_re)}\nafter G418\nre-addition",
                            color=shades(COLOR["PTX_WITH"], 1)[0], note=None))
            draw_bars([b8c], out, "fig8c_timecourse_pTX_without_vs_readded_G418",
                      [LABEL["PTX_WITHOUT"]], ylim=yl, footnote=note_t0)
            # Abb. 8d: dieselben Daten als Ridgeplot (Verteilungen der Einzelzellen)
            groups8d = [(k, bb["tick"], subset(df, bb["src"], bb["week"])["signal"].values,
                         bb["color"]) for k, bb in enumerate(b8c)]
            for sc, suffix in (("linear", ""), ("asinh", "_asinh")):
                fig_ridges(df, None, out, f"fig8d_ridgeplot_pTX_without_vs_readded_G418{suffix}",
                           rows=rows_dist, scale=sc, asinh_c=c, whisker=args.ridge_whisker,
                           groups=groups8d, top_label=LABEL["PTX_WITHOUT"], footnote=note_t0)
        else:
            print(f"Hinweis: Keine Messung ohne G418 in {tp_label(w_re)} - Abb. 8c entfällt.")
    elif has_nog:
        print("Hinweis: Keine Messung 'pTX-GFP_OhneG418_WiederMitG418' gefunden - Abb. 8 entfällt.")

    dispersion_tables(df, args.value_col, out, T0_ROLES)

    pd.DataFrame(rows_mean).to_csv(out / "fig1_t0_means.csv", index=False)
    pd.DataFrame(rows_dist).to_csv(out / "fig2_t0_distributions.csv", index=False)
    pd.DataFrame(rows_tc).to_csv(out / "fig4_5_6_8_timecourse_means.csv", index=False)
    print("\nTabellen: fig1_t0_means.csv, fig2_t0_distributions.csv, "
          "fig4_5_6_8_timecourse_means.csv, fig7_heatmap_change_vs_t0.csv,\n"
          "          fig2_t0_dispersion.csv, dispersion_all_timepoints.csv")
    print("Fertig.")
