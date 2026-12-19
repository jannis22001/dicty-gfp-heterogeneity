r"""
Abbildungen für die Masterarbeit - Vereinzelungs-Experiment (ein Zeitpunkt)
==========================================================================

Liest die '*_results.csv' (z.B. 20261028_pTX-GFP, 20261029-pTX-A3, ...) und
erstellt im Stil der Zeitverlauf-Abbildungen (nur PDF):

  fig_vereinzelung_mean.pdf                   Mittelwert pro Zelle je Klon (± SEM)
  fig_vereinzelung_mean_relative.pdf          dasselbe relativ zu pTX-gfp (= 1)
  fig_vereinzelung_ridgeplot.pdf              Verteilungen (linear)
  fig_vereinzelung_ridgeplot_asinh.pdf        Verteilungen (arcsinh-Skala)
  fig_vereinzelung_cv.pdf                     Variationskoeffizient (CV) je Klon
  fig_vereinzelung_density_method_comparison.pdf
                                              Spearman rho Zellen/Bild vs. Signal,
                                              Hintergrund 5%-Perzentil vs. Mittelwert
Dazu CSV-Tabellen mit allen Zahlen.

pTX-gfp steht immer an erster Stelle und in Schwarz, die Klone heißen
"pTX-gfp A3", "pTX-gfp A4", ... (gfp kursiv). Am Ende steht zusätzlich
"pTX-gfp clones (pooled)" (alle Klone ohne pTX-gfp zusammen, grau) in den
Balkendiagrammen und Ridgeplots.

Signal: 'integrated_intensity_bgsub_meanbg' (Hintergrund = Mittelwert aller
Nicht-Zell-Pixel). Gibt es einen WT-Ordner, wird zusätzlich dessen Mittel
abgezogen; sonst nicht.

Nutzung:
    py thesis_figures_vereinzelung.py --results_dir "<path>\20261029_pTX-GFP-Vereinzellung\ergebnisse"
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import blended_transform_factory
from scipy.stats import gaussian_kde, spearmanr

GFP = r"$\mathit{gfp}$"
REF_LABEL = f"pTX-{GFP}"
POOL_LABEL = f"pTX-{GFP} clones (pooled)"
REF_PATTERN = r"^ptx[-_ ]?gfp$"
WT_PATTERN = r"^(wt|wildtyp|wildtype|wild[-_ ]type|ax2|ax3|ax4)$"
CLONE_PATTERN = r"^ptx[-_ ]?(?:gfp[-_ ]?)?([a-z]\d+)$"     # pTX-A3 -> A3

COLOR_REF = "#191919"       # pTX-gfp: schwarz
COLOR_CLONE = "#f2a600"     # Klone ohne eigene Farbe unten
# Klonfarben je Gruppe (grün, orange, rot). Die Reihenfolge der Farben hier
# bestimmt auch die Sortierung in den Abbildungen (erst grün, dann orange, dann rot;
# innerhalb einer Farbe nach Name).
CLONE_COLORS = {
    "A3": "#2fbf3a", "A4": "#2fbf3a", "F2": "#2fbf3a",     # grün
    "G10": "#f47230", "D1": "#f47230", "E6": "#f47230",    # orange
    "H3": "#d62728", "C10": "#d62728", "F4": "#d62728",    # rot
}
COLOR_POOL = "#6b6b6b"      # alle Klone gepoolt: grau wie "A5GFP (pooled)" im Zeitverlauf
COLOR_BG_P5 = "#9a9a9a"     # Methodenvergleich: 5%-Perzentil
COLOR_BG_MEAN = "#257de0"   # Methodenvergleich: Mittelwert
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "mathtext.default": "regular",
    "pdf.fonttype": 42,
})


# ---------------------------------------------------------------------------
def sci(v, digits=None):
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


def plain(s):
    return re.sub(r"\$\\mathit\{(.*?)\}\$", r"\1", s)


def save(fig, out_dir, name):
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {name}.pdf")


def summarize(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, 0
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan), len(v)


# ---------------------------------------------------------------------------
def fix_day_strain(df):
    pat = re.compile(r"^(\d{8})[_\-\s]+(.+)$")
    mapping = {}
    for s in df["strain"].dropna().unique():
        m = pat.match(str(s))
        mapping[s] = (m.group(1), m.group(2)) if m else (None, str(s))
    df["strain"] = df["strain"].map(lambda s: mapping.get(s, (None, s))[1])
    return df


def load(results_dir, value_col):
    files = sorted(Path(results_dir).glob("*_results.csv"))
    if not files:
        raise SystemExit(f"FEHLER: Keine '*_results.csv' in {results_dir}.")
    df = fix_day_strain(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    if value_col not in df.columns:
        fallback = "integrated_intensity_bgsub"
        print(f"WARNUNG: Spalte '{value_col}' fehlt - verwende '{fallback}' "
              f"(5%-Perzentil-Hintergrund). Für den Mittelwert-Hintergrund die Bilder "
              f"mit der aktuellen segmentation/cellpose_gfp_analysis.py auswerten.")
        value_col = fallback

    def role(s):
        n = str(s).strip().lower()
        if re.match(REF_PATTERN, n):
            return "REF", REF_LABEL, ("", 0, "")
        if re.match(WT_PATTERN, n):
            return "WT", "WT", ("", 0, "")
        m = re.match(CLONE_PATTERN, n)
        if m:
            clone = m.group(1).upper()
            key = (clone[0], int(clone[1:]), clone)
            return "CLONE", f"pTX-{GFP} {clone}", key
        return "CLONE", str(s), (str(s), 0, str(s))

    info = {s: role(s) for s in df["strain"].unique()}
    df["role"] = df["strain"].map(lambda s: info[s][0])
    df["label"] = df["strain"].map(lambda s: info[s][1])
    print("Gefundene Strains -> Beschriftung:")
    for s, (r, lab, _) in sorted(info.items()):
        print(f"  {s:<20} -> {plain(lab)}" + ("  (Referenz)" if r == "REF" else ""))
    if not (df["role"] == "REF").any():
        raise SystemExit("FEHLER: pTX-GFP (Referenz) nicht gefunden. REF_PATTERN im Skript anpassen.")

    group_rank = {c: i for i, c in enumerate(dict.fromkeys(CLONE_COLORS.values()))}

    def clone_key(kv):
        lab, key = kv
        col = CLONE_COLORS.get(lab.split()[-1].upper())
        return (group_rank.get(col, len(group_rank)), key)

    clones = sorted({lab: info[s][2] for s, (r, lab, _) in info.items() if r == "CLONE"}.items(),
                    key=clone_key)
    order = [REF_LABEL] + [lab for lab, _ in clones]

    wt_corr = (df["role"] == "WT").any()
    wt_mean = df.loc[df["role"] == "WT", value_col].mean() if wt_corr else 0.0
    if wt_corr:
        print(f"WT gefunden: Mittel {wt_mean:.4g} wird von allen Zellen abgezogen.")
    df["signal"] = df[value_col] - wt_mean
    mi_col = value_col.replace("integrated_intensity", "mean_intensity")
    if mi_col != value_col and mi_col in df.columns:
        wt_mi = df.loc[df["role"] == "WT", mi_col].mean() if wt_corr else 0.0
        df["_mi"] = df[mi_col] - wt_mi
    else:
        print(f"Hinweis: Spalte '{mi_col}' fehlt - Streubreite nur für das integrierte Signal.")
    df = df[df["role"] != "WT"].copy()
    # alle Klone (ohne pTX-gfp) gepoolt als zusätzliche Gruppe am Ende
    pool = df[df["role"] == "CLONE"].copy()
    pool["label"] = POOL_LABEL
    pool["role"] = "POOL"
    df = pd.concat([df, pool], ignore_index=True)
    order = order + [POOL_LABEL]
    return df, order, value_col, wt_corr


def color_of(label):
    if label == REF_LABEL:
        return COLOR_REF
    if label == POOL_LABEL:
        return COLOR_POOL
    return CLONE_COLORS.get(label.split()[-1].upper(), COLOR_CLONE)


# ---------------------------------------------------------------------------
def fig_bars(df, order, out_dir, ylabel, rows):
    stats = {lab: summarize(df.loc[df["label"] == lab, "signal"]) for lab in order}
    m_ref, sem_ref, _ = stats[REF_LABEL]
    for rel in (False, True):
        fig, ax = plt.subplots(figsize=(0.75 * len(order) + 2.0, 4.6))
        ticks = []
        for i, lab in enumerate(order):
            m, sem, n = stats[lab]
            if rel:
                f = m / m_ref
                # Fehlerfortpflanzung der relativen SEMs (Klon und Referenz)
                fe = (sem / m_ref if lab == REF_LABEL
                      else abs(f) * np.sqrt((sem / m) ** 2 + (sem_ref / m_ref) ** 2))
                val, err = f, fe
            else:
                val, err = m, sem
            ax.bar(i, val, width=0.65, color=color_of(lab), edgecolor="white", linewidth=1,
                   zorder=2)
            ax.errorbar(i, val, yerr=err, color=INK if lab != REF_LABEL else "#7a7a7a",
                        capsize=3, linewidth=1, zorder=3)
            ticks.append(f"{lab}\n{n_text(n)}")
            if not rel:
                rows.append({"strain": plain(lab), "n_cells": n, "mean": m, "sem": sem,
                             "fold_vs_pTX-gfp": m / m_ref,
                             "fold_sem": (sem / m_ref if lab == REF_LABEL else
                                          abs(m / m_ref) * np.sqrt((sem / m) ** 2
                                                                   + (sem_ref / m_ref) ** 2))})
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(ticks, rotation=45, ha="right", rotation_mode="anchor", fontsize=8.5)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=INK2, linewidth=0.8, zorder=1)
        if rel:
            ax.axhline(1, color=INK, linewidth=1, linestyle="--", zorder=1)
            ax.set_ylabel(f"Mean integrated GFP intensity\nper cell (relative to pTX-{GFP})")
        else:
            ax.set_ylabel(ylabel)
            ax.yaxis.set_major_formatter(SCI_FMT)
        save(fig, out_dir, "fig_vereinzelung_mean_relative" if rel else "fig_vereinzelung_mean")


# ---------------------------------------------------------------------------
def _nice_ticks(lo, hi):
    t = [0.0]
    for e in range(0, 9):
        for m in (1, 2, 5):
            t += [m * 10 ** e, -m * 10 ** e]
    return sorted(x for x in t if lo <= x <= hi)


def fig_ridges(df, order, out_dir, name, xlabel, scale="linear", c=None, whisker="sd",
               rows=None):
    raw = {lab: df.loc[df["label"] == lab, "signal"].dropna().values for lab in order}
    raw = {k: v for k, v in raw.items() if len(v) >= 2}
    order = [o for o in order if o in raw]
    fwd = (lambda v: np.arcsinh(np.asarray(v, float) / c)) if scale == "asinh" \
        else (lambda v: np.asarray(v, float))
    data = {k: fwd(v) for k, v in raw.items()}
    allv = np.concatenate(list(data.values()))
    lo, hi = np.percentile(allv, [0.5, 99.5])
    pad = (hi - lo) * 0.05
    hi += pad
    kdes = {k: gaussian_kde(v) for k, v in data.items()}
    wide_lo = min(v.min() - 4 * kdes[k].factor * v.std(ddof=1) for k, v in data.items())
    wide = np.linspace(wide_lo, hi, 4000)
    lo_lim = lo - pad
    for k in kdes.values():
        dd = k(wide)
        lo_lim = min(lo_lim, wide[int(np.argmax(dd > dd.max() * 0.01))])
    lo_lim -= 0.02 * (hi - lo_lim)
    grid = np.linspace(lo_lim, hi, 600)

    step = 0.75
    fig, ax = plt.subplots(figsize=(7.8, 0.62 * len(order) + 1.4))
    ypos, labels = [], []
    for i, lab in enumerate(order):
        rv = raw[lab]
        dens = kdes[lab](grid)
        y0 = (len(order) - 1 - i) * step
        y = y0 + dens / dens.max() * 0.95
        col = color_of(lab)
        ax.fill_between(grid, y0, y, color=col, alpha=0.75 if lab != REF_LABEL else 0.85,
                        linewidth=0, zorder=2 + i)
        ax.plot(grid, y, color=col, linewidth=1.1, zorder=2 + i)
        ax.plot([grid[0], grid[-1]], [y0, y0], color=INK2, linewidth=0.6, zorder=2 + i)
        mu = rv.mean()
        a, b = (np.percentile(rv, [2.5, 97.5]) if whisker == "p95"
                else (mu - rv.std(ddof=1), mu + rv.std(ddof=1)))
        tm = fwd(mu)
        wcol = "white" if lab == REF_LABEL else INK
        eb = ax.errorbar(tm, y0 + 0.07, xerr=[[tm - fwd(a)], [fwd(b) - tm]], fmt="o",
                         color=wcol, ms=3.5, capsize=2.5, linewidth=1, zorder=40,
                         mec=INK if lab == REF_LABEL else wcol)
        if lab == REF_LABEL:   # weiße Striche mit dunklem Rand: auf Schwarz und Weiß sichtbar
            for art in [eb.lines[0], *eb.lines[1], *eb.lines[2]]:
                art.set_path_effects([pe.withStroke(linewidth=2.6, foreground=INK), pe.Normal()])
        ypos.append(y0 + 0.3)
        ax.text(1.01, y0 + 0.3, cv_label(rv), transform=blended_transform_factory(ax.transAxes,
                ax.transData), ha="left", va="center", fontsize=8.5, color=INK)
        labels.append(f"{lab}\n{n_text(len(rv))}")
        if rows is not None:
            rows.append({"figure": name, "strain": plain(lab), "mean": mu,
                         "sd": rv.std(ddof=1), "median": np.median(rv),
                         "p2_5": np.percentile(rv, 2.5), "p97_5": np.percentile(rv, 97.5),
                         "n_cells": len(rv)})
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if grid[0] < 0:
        ax.axvline(0, color=INK, linewidth=1.8, zorder=1)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylim(-0.1, (len(order) - 1) * step + 1.05)
    ax.set_xlabel(xlabel)
    if scale == "asinh":
        lo_o, hi_o = c * np.sinh(grid[0]), c * np.sinh(grid[-1])
        min_gap = (grid[-1] - grid[0]) / 11
        keep, last = [], -np.inf
        for v in sorted(v for v in _nice_ticks(max(lo_o, 0), hi_o) if v >= 0):
            tpos = np.arcsinh(v / c)
            if tpos - last >= min_gap:
                keep.append(v)
                last = tpos
        pos = [np.arcsinh(v / c) for v in keep]
    else:
        keep = [t for t in MaxNLocator(6).tick_values(max(grid[0], 0), grid[-1])
                if max(grid[0], 0) <= t <= grid[-1]]
        pos = keep
    ax.set_xticks(pos)
    ax.set_xlim(grid[0], grid[-1])
    for t, v in zip(ax.set_xticklabels([sci(v) for v in keep]), keep):
        if v == 0:
            t.set_fontweight("bold")
            t.set_color(INK)
    save(fig, out_dir, name)


# ---------------------------------------------------------------------------
def fig_density_methods(df, order, out_dir, rho_thr=0.3):
    cols = [("integrated_intensity_bgsub", "Background: 5th percentile", COLOR_BG_P5),
            ("integrated_intensity_bgsub_meanbg", "Background: mean", COLOR_BG_MEAN)]
    if any(c not in df.columns for c, _, _ in cols) or "image" not in df.columns:
        print("Hinweis: Methodenvergleich übersprungen (Spalten für beide Hintergründe "
              "oder 'image' fehlen).")
        return
    keys = [k for k in ("nd2_file", "image") if k in df.columns]
    recs = []
    for lab in order:
        d = df[df["label"] == lab]
        rec = {"strain": plain(lab)}
        for col, name, _ in cols:
            g = d.groupby(keys).agg(n=(col, "size"), m=(col, "mean"))
            if len(g) >= 5 and g["n"].nunique() > 1:
                rho, p = spearmanr(g["n"], g["m"])
            else:
                rho, p = np.nan, np.nan
            rec[f"rho_{name}"], rec[f"p_{name}"], rec["n_images"] = rho, p, len(g)
        recs.append(rec)
    res = pd.DataFrame(recs)
    res.to_csv(out_dir / "fig_vereinzelung_density_method_comparison.csv", index=False)

    rhos = res[[f"rho_{n}" for _, n, _ in cols]].values
    positive = np.nanmin(rhos) >= 0
    y = np.arange(len(order))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(order) + 1.3))
    for k, (_, name, color) in enumerate(cols):
        ax.barh(y - h / 2 + k * h, res[f"rho_{name}"], height=h, color=color,
                edgecolor="white", linewidth=0.8, label=name, zorder=2)
    ax.axvline(0, color=INK2, linewidth=0.8)
    for x_ in ((rho_thr,) if positive else (-rho_thr, rho_thr)):
        ax.axvline(x_, color=INK2, linestyle="--", linewidth=0.8, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlim((0, 1) if positive else (-1, 1))
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Spearman ρ (cells per image vs. mean integrated GFP intensity per cell)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    if not positive:
        print("Hinweis: Es gibt negative rho-Werte - Achse daher von -1 bis 1.")
    save(fig, out_dir, "fig_vereinzelung_density_method_comparison")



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


def dispersion_table(df, order, out_dir):
    measures = [("integrated", "signal")] + ([("mean_intensity", "_mi")] if "_mi" in df.columns else [])
    rows = []
    for lab in order:
        d = df[df["label"] == lab]
        for mname, col in measures:
            rows.append({"strain": plain(lab), "measure": mname, **dispersion(d[col])})
    pd.DataFrame(rows).to_csv(out_dir / "fig_vereinzelung_dispersion.csv", index=False)
    print_dispersion(rows, "Streubreite der Verteilungen (Ridgeplots):")
    fig_cv(pd.DataFrame(rows), [(plain(l), l) for l in order],
           {plain(l): color_of(l) for l in order}, out_dir, "fig_vereinzelung_cv")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out_dir", default=None, help="Standard: results_dir/abbildungen_arbeit")
    ap.add_argument("--value_col", default="integrated_intensity_bgsub_meanbg")
    ap.add_argument("--ridge_whisker", choices=["sd", "p95"], default="sd",
                    help="Striche im Ridgeplot: sd = Mittelwert ± 1 SD, p95 = 2,5.-97,5. Perzentil")
    args = ap.parse_args()

    if not Path(args.results_dir).is_dir():
        drive = Path(args.results_dir).drive
        hint = (f" Laufwerk '{drive}' ist auf diesem Rechner nicht vorhanden."
                if drive and not Path(drive + "\\").exists() else "")
        raise SystemExit(f"FEHLER: Ordner nicht gefunden: {args.results_dir}.{hint}")
    out = Path(args.out_dir) if args.out_dir else Path(args.results_dir) / "abbildungen_arbeit"
    out.mkdir(parents=True, exist_ok=True)

    df, order, value_col, wt_corr = load(args.results_dir, args.value_col)
    corr = " (WT-corrected)" if wt_corr else ""
    ylabel = f"Mean integrated GFP intensity\nper cell{corr} [a.u.]"
    ridge_label = f"Integrated GFP intensity per cell{corr} [a.u.]"
    print(f"\nSignal: {value_col}" + (" minus WT-Mittel" if wt_corr else ""))
    print(f"Abbildungen in {out}:")

    rows_mean, rows_dist = [], []
    fig_bars(df, order, out, ylabel, rows_mean)
    # arcsinh-Skala: linear bis etwa 5 % des Medians, darüber logarithmisch
    c = max(abs(float(np.nanmedian(df["signal"]))) * 0.05, 1.0)
    fig_ridges(df, order, out, "fig_vereinzelung_ridgeplot", ridge_label,
               whisker=args.ridge_whisker, rows=rows_dist)
    fig_ridges(df, order, out, "fig_vereinzelung_ridgeplot_asinh", ridge_label, scale="asinh",
               c=c, whisker=args.ridge_whisker, rows=rows_dist)
    fig_density_methods(df, [o for o in order if o != POOL_LABEL], out)

    dispersion_table(df, order, out)

    pd.DataFrame(rows_mean).to_csv(out / "fig_vereinzelung_mean.csv", index=False)
    pd.DataFrame(rows_dist).to_csv(out / "fig_vereinzelung_distributions.csv", index=False)
    print("\nTabellen: fig_vereinzelung_mean.csv, fig_vereinzelung_distributions.csv, "
          "fig_vereinzelung_density_method_comparison.csv, fig_vereinzelung_dispersion.csv")
    print("Fertig.")
