r"""
Anteil der Zellen mit Wert <= 0 - pTX-gfp ohne G418 (Daten wie Abb. 8c/8d)
==========================================================================

Zeitpunkte wie in Abb. 8c/8d:
  t0                         = pTX-gfp (mit G418)
  week 1 ... letzte Woche    = pTX-gfp ohne G418
  letzte Woche, re-addition  = pTX-gfp ohne G418, nach erneuter G418-Zugabe

Pro Zeitpunkt wird gezählt, wie viele Zellen ein integriertes GFP-Signal <= 0 haben,
und zwar für zwei Varianten:
  - WT-korrigiert   (wie in den Abbildungen: Hintergrund und WT-Mittel abgezogen)
                    -> Zelle nicht heller als die Autofluoreszenz des WT
  - nur Hintergrund (nur Bildhintergrund abgezogen, kein WT-Abzug)
                    -> Zelle nicht heller als der Bildhintergrund
Dazu ein 95%-Konfidenzintervall des Anteils (Wilson-Intervall).

Das Skript braucht thesis_figures_timecourse.py im selben Ordner.

Nutzung:
    py fraction_nonpositive_pTX_noG418.py --results_dir "<path>\ergebnisse"
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from thesis_figures_timecourse import load, wt_correct, subset, tp_label
except ImportError:
    raise SystemExit("FEHLER: thesis_figures_timecourse.py muss im selben Ordner liegen "
                     "wie dieses Skript.")


def wilson(k, n, z=1.96):
    """95%-Konfidenzintervall eines Anteils (Wilson)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--value_col", default="integrated_intensity_bgsub_meanbg")
    ap.add_argument("--out", default=None,
                    help="CSV-Datei (Standard: results_dir/abbildungen_arbeit/"
                         "fraction_nonpositive_pTX_noG418.csv)")
    args = ap.parse_args()

    if not Path(args.results_dir).is_dir():
        raise SystemExit(f"FEHLER: Ordner nicht gefunden: {args.results_dir}")
    df = wt_correct(load(args.results_dir, args.value_col), args.value_col)

    if not (df["role"] == "PTX_NOG418").any():
        raise SystemExit("FEHLER: Keine Daten für pTX-GFP ohne G418 gefunden.")
    nog_weeks = sorted(w for w in subset(df, "PTX_NOG418")["week"].unique() if w > 0)
    readd = subset(df, "PTX_READD")
    w_re = int(readd["week"].min()) if len(readd) else None

    groups = [("t0", "pTX-gfp (with G418)", subset(df, "PTX", 0))]
    for w in nog_weeks:
        if w_re is not None and w > w_re:
            continue
        name = tp_label(w) + (" without G418" if w == w_re else "")
        groups.append((name, "pTX-gfp (without G418)", subset(df, "PTX_NOG418", w)))
    if w_re is not None:
        groups.append((f"{tp_label(w_re)} after G418 re-addition",
                       "pTX-gfp (G418 re-added)", subset(df, "PTX_READD", w_re)))

    rows = []
    for tp, source, d in groups:
        n = len(d)
        rec = {"timepoint": tp, "data_from": source, "n_cells": n}
        for key, col in (("wt_corrected", "signal"), ("background_only", args.value_col)):
            k = int((d[col] <= 0).sum())
            lo, hi = wilson(k, n)
            rec[f"n_le0_{key}"] = k
            rec[f"pct_le0_{key}"] = 100 * k / n if n else np.nan
            rec[f"ci95_low_{key}"] = 100 * lo
            rec[f"ci95_high_{key}"] = 100 * hi
        rows.append(rec)
    res = pd.DataFrame(rows)

    out = Path(args.out) if args.out else \
        Path(args.results_dir) / "abbildungen_arbeit" / "fraction_nonpositive_pTX_noG418.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    print("\nAnteil Zellen mit integriertem GFP-Signal <= 0 (pTX-gfp, Daten wie Abb. 8c/8d)")
    print(f"{'Zeitpunkt':<34}{'n':>8}{'WT-korrigiert':>26}{'nur Hintergrund':>26}")
    for r in rows:
        a = (f"{r['n_le0_wt_corrected']:>6} = {r['pct_le0_wt_corrected']:5.1f}% "
             f"[{r['ci95_low_wt_corrected']:4.1f}-{r['ci95_high_wt_corrected']:4.1f}]")
        b = (f"{r['n_le0_background_only']:>6} = {r['pct_le0_background_only']:5.1f}% "
             f"[{r['ci95_low_background_only']:4.1f}-{r['ci95_high_background_only']:4.1f}]")
        print(f"{r['timepoint']:<34}{r['n_cells']:>8}{a:>26}{b:>26}")
    print("\n[ ] = 95%-Konfidenzintervall (Wilson). Es beschreibt nur die Zählunsicherheit über "
          "Zellen, nicht die Schwankung zwischen unabhängigen Kulturen.")
    print(f"Tabelle gespeichert: {out}")


if __name__ == "__main__":
    main()
