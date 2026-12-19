# dicty-gfp-heterogeneity

Python pipeline for single-cell GFP quantification in *Dictyostelium discoideum* from
phase-contrast and fluorescence microscopy (Nikon `.nd2` files). Cells are segmented with
[Cellpose](https://github.com/MouseLand/cellpose) on the phase-contrast channel, the GFP signal
is integrated per cell after background correction, and the results are turned into the
figures of the thesis (bar charts, ridge plots with coefficient of variation, heatmap of the
change over time).

Developed for a Master's thesis on cell-to-cell heterogeneity of GFP expression in
genomically integrated reporter strains (act5 locus, A5GFP) and plasmid-based strains (pTX-*gfp*).

> Code comments, docstrings and console messages are in German; figure labels are in English.

## Workflow

```
.nd2 images
    │
    ▼
segmentation/cellpose_gfp_analysis.py   ──►  one CSV per day/strain folder (+ masks, overview images)
    │
    ├──► figures/thesis_figures_timecourse.py        time-course experiment (A5GFP K1/K2/K6, pTX-gfp)
    │        └── figures/fraction_nonpositive_pTX_noG418.py
    └──► figures/thesis_figures_vereinzelung.py      isolated pTX-gfp clones (one time point)
```

### Expected folder structure

```
<experiment>/
├── 20260923_act5-gfp-k1/      one folder per day and strain: YYYYMMDD_strain (or YYYYMMDD-strain)
│   └── *.nd2                  multi-position files, channels: 0 = GFP, 1 = phase, 2 = phase
├── 20260923_pTX-GFP/
├── ...
└── ergebnisse/                results folder (created by the segmentation script)
```

## Scripts

| Folder | Script | Purpose |
|---|---|---|
| `segmentation/` | `cellpose_gfp_analysis.py` | Cellpose segmentation (model `cpsam`, GPU optional) on the phase-contrast channel, mask filters (area, solidity), focus score, per-cell GFP quantification with three background estimates (5th percentile and mean of all non-cell pixels, local ring); batch mode over all day/strain folders with resume |
| `figures/` | `thesis_figures_timecourse.py` | Figures of the time-course experiment: WT-corrected means at t0, ridge plots with CV, time courses of A5GFP strains and pTX-*gfp*, with/without G418 and after G418 re-addition, heatmap of change vs. t0, CV plot, dispersion tables |
| | `fraction_nonpositive_pTX_noG418.py` | Fraction of cells with signal ≤ 0 for the pTX-*gfp* series without G418 (imports `thesis_figures_timecourse.py`, keep both in the same folder) |
| | `thesis_figures_vereinzelung.py` | Figures of the isolated clones: bar charts (absolute and relative to pTX-*gfp*), ridge plots with CV, CV plot, comparison of background methods (Spearman ρ between cells per image and mean signal per cell) |

## Installation

Tested with Python 3.13 on Windows.

```bash
py -m pip install -r requirements.txt
```

For GPU segmentation install a CUDA build of PyTorch first, e.g.

```bash
py -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## Usage

Run `py <script>.py --help` for all options. Typical calls (Windows):

```bash
# 1. Segmentation of all day/strain folders
py segmentation/cellpose_gfp_analysis.py --day_strain_dir "<experiment>" --outdir "<experiment>\ergebnisse" --diameter 50 --gpu --min_solidity 0.85 --min_area 50

# 2a. Figures of the time-course experiment
py figures/thesis_figures_timecourse.py --results_dir "<experiment>\ergebnisse"

# 2b. Figures of the isolated clones
py figures/thesis_figures_vereinzelung.py --results_dir "<experiment>\ergebnisse"
```

Figures and tables are written to `ergebnisse/abbildungen_arbeit/`.

## Method notes

- **GFP signal per cell:** integrated intensity = (mean cell intensity − image background) × cell area.
- **Background:** mean of all non-cell pixels per image (used for the thesis figures); the
  5th percentile is also stored. The mean background reduced the dependence of the signal on
  cell density (see the background-method comparison in `thesis_figures_vereinzelung.py`).
- **Autofluorescence:** in the time course, the mean WT signal of the same time
  point is subtracted.
- **Statistics:** all cells of a strain and time point come from one culture dish. Errors describe
  cell-to-cell variability (SEM or SD over cells); no hypothesis tests are performed.

## Requirements

See `requirements.txt`: cellpose (≥ 4.2), nd2, tifffile, numpy, pandas, scipy, scikit-image,
matplotlib, Pillow.
