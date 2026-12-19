"""
Cellpose-basierte Zellsegmentierung + GFP-Signalquantifizierung
=================================================================

Workflow:
  1. Phasenkontrastbild wird mit Cellpose segmentiert (Instanzmaske,
     jede Zelle bekommt ein eindeutiges Label).
  2. Anzahl der Zellen = Anzahl eindeutiger Labels (ohne Hintergrund 0).
  3. Für jedes Label wird das GFP-Signal über die zugehörige Fläche
     integriert (Summe der Pixelwerte) sowie weitere Kennzahlen
     (mittlere Intensität, Fläche, Hintergrund-korrigiertes Signal).
  4. Ergebnisse werden als CSV-Tabelle gespeichert.
  5. Eine Kontroll-Grafik (Maske + Zellnummern) wird als PNG gespeichert.

Voraussetzungen:
    pip install cellpose scikit-image tifffile pandas matplotlib

Nutzung (Beispiel, siehe unten in __main__):
    python cellpose_gfp_analysis.py \
        --phase pfad/zu/phase.tif \
        --gfp   pfad/zu/gfp.tif \
        --outdir ergebnisse/ \
        --diameter 30

Für ganze Ordner mit vielen Bildpaaren siehe Funktion `batch_process()`
weiter unten.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from cellpose import models
from skimage.measure import regionprops_table, regionprops
from skimage.segmentation import find_boundaries, relabel_sequential, expand_labels
from skimage.filters import laplace
from scipy import ndimage as ndi

try:
    import nd2  # pip install nd2
except ImportError:
    nd2 = None

from PIL import Image  # zum Zusammenfügen der Übersichtsbilder zu einer PDF


# ---------------------------------------------------------------------------
# 1. Bilder laden
# ---------------------------------------------------------------------------
def load_image(path, channel=None):
    """
    Lädt ein Bild als 2D-numpy-Array (Graustufen).

    Parameters
    ----------
    path : str oder Path
        Pfad zur Bilddatei.
    channel : int oder None
        Falls das Bild mehrere Kanäle hat (z.B. eine Multi-Channel-TIFF aus
        einer .nd2-Datei mit Achsen CYX), wird dieser Kanal-Index
        ausgewählt. None = automatische Behandlung: bei genau 2 oder 3
        Dimensionen mit kleiner erster Achse (typisch für CYX) wird
        Kanal 0 genutzt; bei "echtem" RGB (letzte Achse = 3/4) wird
        gemittelt.
    """
    path = str(path)
    if path.lower().endswith((".tif", ".tiff")):
        img = tifffile.imread(path)
    else:
        img = plt.imread(path)

    img = np.asarray(img)

    if img.ndim == 2:
        return img.astype(np.float32)

    if img.ndim == 3:
        if channel is not None:
            # Explizit gewählter Kanal, Achse 0 = Kanal (CYX, wie bei den
            # ND2-Exporten: shape (3, H, W))
            img = img[channel]
        elif img.shape[0] <= 5 and img.shape[0] < img.shape[-1]:
            # Wahrscheinlich CYX (Kanäle zuerst) -> Standardmäßig Kanal 0
            img = img[0]
        else:
            # Wahrscheinlich echtes RGB (Kanäle zuletzt) -> mitteln
            img = img.mean(axis=-1)
        return img.astype(np.float32)

    raise ValueError(f"Unerwartete Bilddimensionen {img.shape} in {path}")


# ---------------------------------------------------------------------------
# 2. Segmentierung mit Cellpose
# ---------------------------------------------------------------------------
def segment_cells(phase_img, diameter=None, model_type="cpsam", gpu=False,
                   flow_threshold=0.4, cellprob_threshold=0.0, _model_cache={}):
    """
    Segmentiert Zellen im Phasenkontrastbild mit Cellpose (>= 4.0 API).

    Parameters
    ----------
    phase_img : 2D np.ndarray
        Phasenkontrastbild.
    diameter : float or None
        Ungefährer Zelldurchmesser in Pixeln. None = automatische Schätzung
        durch Cellpose. Ein manuell gesetzter Wert ist meist robuster.
    model_type : str
        In Cellpose >= 4.0 ist "cpsam" das aktuelle, auf Segment-Anything
        basierende Allzweckmodell (ersetzt "cyto3"/"cyto2" aus Cellpose 3.x)
        und ist kanal-invariant (kein channels=[...]-Parameter mehr nötig).
    gpu : bool
        GPU verwenden, falls verfügbar.
    flow_threshold : float
        Maximal erlaubter Flussfehler pro erkannter Maske (Cellpose-Default
        0.4). KLEINERE Werte = strenger: unsaubere/haloartige Masken mit
        inkonsistentem Flussfeld werden eher verworfen. Bei Fokusproblemen
        lohnt es sich, z.B. 0.3 oder niedriger zu testen.
    cellprob_threshold : float
        Schwelle für die Zell-Wahrscheinlichkeit (Cellpose-Default 0.0).
        HÖHERE Werte = konservativer: schwache/diffuse Signale (z.B.
        Fokus-Halos) werden eher ignoriert. Bei Halo-Problemen z.B. 0.5-1.0
        testen.
    """
    # Modell cachen, damit es bei vielen aufeinanderfolgenden Aufrufen
    # (z.B. 150 Sichtfelder) nicht jedes Mal neu geladen wird.
    cache_key = (model_type, gpu)
    if cache_key not in _model_cache:
        _model_cache[cache_key] = models.CellposeModel(gpu=gpu, model_type=model_type)
        print(f"Cellpose-Modell '{model_type}' geladen. GPU aktiv: {_model_cache[cache_key].gpu}")
    model = _model_cache[cache_key]

    # Cellpose >= 4.0: eval() gibt nur noch (masks, flows, styles) zurück,
    # kein channels-Parameter mehr nötig (cpsam ist kanal-invariant).
    masks, flows, styles = model.eval(
        phase_img, diameter=diameter,
        flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
    )
    return masks


# ---------------------------------------------------------------------------
# 2b. Nachträgliche Filterung implausibler Masken (z.B. Fokus-Halos)
# ---------------------------------------------------------------------------
def filter_implausible_masks(masks, min_area=None, max_area=None, min_solidity=None):
    """
    Entfernt Masken, die anhand von Fläche und Form (Solidity) unplausibel
    sind - typisch für Fokus-Halos (ringförmig, niedrige Solidity) oder
    Rauschen (sehr klein) bzw. verschmolzene Zellklumpen (sehr groß).

    Solidity = Fläche der Maske / Fläche ihrer konvexen Hülle.
    Eine echte, kompakte Zelle hat meist eine Solidity nahe 1.0; ein
    Halo-Ring oder eine unregelmäßige Kontur liegt oft deutlich darunter
    (z.B. < 0.85-0.9, muss je nach Zelltyp getestet werden).

    Parameters
    ----------
    min_area, max_area : int or None
        Minimale/maximale erlaubte Fläche in Pixeln. None = kein Limit.
    min_solidity : float or None
        Minimal erlaubte Solidity (0-1). None = kein Filter.

    Returns
    -------
    filtered_masks : 2D np.ndarray (int)
        Neue Labelmaske mit sequentiell neu vergebenen Labels (1..N).
    n_removed : int
        Anzahl der entfernten Objekte (zur Kontrolle/Logging).
    """
    if min_area is None and max_area is None and min_solidity is None:
        return masks, 0

    props = regionprops(masks)
    keep_labels = []
    for p in props:
        if min_area is not None and p.area < min_area:
            continue
        if max_area is not None and p.area > max_area:
            continue
        if min_solidity is not None and p.solidity < min_solidity:
            continue
        keep_labels.append(p.label)

    n_removed = len(props) - len(keep_labels)
    filtered = np.where(np.isin(masks, keep_labels), masks, 0)
    filtered, _, _ = relabel_sequential(filtered)
    return filtered, n_removed


# ---------------------------------------------------------------------------
# 2c. Fokus-Score eines Bildes schätzen
# ---------------------------------------------------------------------------
def compute_focus_score(img):
    """
    Schätzt die Bildschärfe über die Varianz des Laplace-Filters
    (Standardmethode zur Fokus-Erkennung in der Mikroskopie). Niedrige
    Werte deuten auf ein unscharfes/defokussiertes Bild hin.

    Der absolute Wert hängt von Bildinhalt und -intensität ab - er eignet
    sich daher primär zum RELATIVEN Vergleich zwischen Sichtfeldern
    desselben Experiments, nicht als allgemeingültiger Schwellenwert.
    """
    return float(laplace(img).var())


# ---------------------------------------------------------------------------
# 3. GFP-Signal pro Zelle quantifizieren
# ---------------------------------------------------------------------------
def compute_local_background(masks, gfp_img, ring_width=10):
    """
    Schätzt für JEDE Zelle einzeln den lokalen Hintergrund in einem
    schmalen Ring direkt um ihre Maske herum (statt eines einzigen
    globalen Werts für das ganze Bild). Das korrigiert für lokale
    Variation - z.B. wenn eine vergrößerte Halo-Maske (durch
    Unschärfe/Defokussierung) in einen Bereich mit tatsächlich erhöhtem,
    verschmiertem GFP-Signal hineinreicht, das die globale
    Hintergrundschätzung nicht erfassen würde.

    Funktionsweise: Jede Maske wird um `ring_width` Pixel "aufgebläht"
    (watershed-artig, sodass sich benachbarte Zell-Ringe nicht
    überlappen/doppelt zählen). Der neu hinzugekommene Ring-Bereich
    (aufgeblähte Maske MINUS Original-Maske, nur dort wo kein anderes
    Objekt liegt) liefert den lokalen Hintergrundwert dieser Zelle.

    Returns
    -------
    dict: {label: lokaler_hintergrundwert}
    """
    expanded = expand_labels(masks, distance=ring_width)
    # Nur die neu hinzugekommenen Ring-Pixel behalten (Original-Hintergrund),
    # mit dem jeweiligen Label versehen, zu dem der Ring-Pixel am nächsten liegt
    ring_label_img = np.where(masks == 0, expanded, 0)

    labels = np.unique(masks)
    labels = labels[labels != 0]
    if labels.size == 0:
        return {}, {}

    # Effizient in einem Durchgang berechnet (scipy.ndimage, vektorisiert)
    means = np.atleast_1d(ndi.mean(gfp_img, labels=ring_label_img, index=labels))
    # Zusätzlich: wie viele Pixel standen für den Ring jeweils zur Verfügung?
    # Wichtiger Zuverlässigkeits-Indikator - bei dicht gepackten Zellen (Haufen)
    # kann der Ring sehr klein oder leer sein (von Nachbarzellen "aufgefressen").
    pixel_counts = np.atleast_1d(
        ndi.sum(np.ones_like(gfp_img, dtype=np.float32), labels=ring_label_img, index=labels)
    )
    return (dict(zip(labels.tolist(), means.tolist())),
            dict(zip(labels.tolist(), pixel_counts.tolist())))


def quantify_gfp(masks, gfp_img, background_percentile=5, local_bg_ring_width=10):
    """
    Berechnet pro Zelle (Label) Fläche, mittlere und integrierte
    GFP-Intensität sowie zwei Varianten der Hintergrundkorrektur:
    global (ein Wert fürs ganze Bild) und lokal (individueller Ring pro
    Zelle, siehe compute_local_background()).

    Parameters
    ----------
    masks : 2D np.ndarray (int)
        Labelmaske aus segment_cells().
    gfp_img : 2D np.ndarray
        GFP-Kanal, muss dieselbe Größe wie masks haben und mit dem
        Phasenkontrastbild registriert (pixelgenau überlagerbar) sein.
    background_percentile : float
        Perzentil der Hintergrundpixel (Label==0) zur Schätzung des
        GLOBALEN Hintergrundsignals (ein Wert fürs ganze Bild).
    local_bg_ring_width : int
        Breite des Rings (in Pixeln) um jede Zelle zur LOKALEN
        Hintergrundschätzung. Sollte größer sein als die typische
        Halo-Breite, aber kleiner als der Zellabstand.

    Returns
    -------
    df : pandas.DataFrame
        Eine Zeile pro Zelle mit den Kennzahlen.
    """
    assert masks.shape == gfp_img.shape, (
        "Phasenkontrast- und GFP-Bild müssen dieselbe Größe haben "
        "und pixelgenau zueinander registriert sein!"
    )

    # Globaler Hintergrund (bisherige Methode)
    background_pixels = gfp_img[masks == 0]
    background_value = (
        np.percentile(background_pixels, background_percentile)
        if background_pixels.size > 0
        else 0.0
    )

    # Alternative: MITTELWERT aller Nicht-Zell-Pixel als Hintergrund
    background_mean_value = (
        float(np.mean(background_pixels)) if background_pixels.size > 0 else 0.0
    )

    props = regionprops_table(
        masks,
        intensity_image=gfp_img,
        properties=("label", "area", "mean_intensity", "centroid"),
    )
    df = pd.DataFrame(props)

    # Integriertes Rohsignal = mittlere Intensität * Fläche (= Summe der Pixelwerte)
    df["integrated_intensity_raw"] = df["mean_intensity"] * df["area"]

    # --- Global hintergrundkorrigiert (bisherige Methode) ---
    df["background_value"] = background_value
    df["mean_intensity_bgsub"] = df["mean_intensity"] - background_value
    df["integrated_intensity_bgsub"] = df["mean_intensity_bgsub"] * df["area"]

    # --- Hintergrund = Mittelwert aller Nicht-Zell-Pixel (Vergleichsmethode) ---
    df["background_mean_value"] = background_mean_value
    df["mean_intensity_bgsub_meanbg"] = df["mean_intensity"] - background_mean_value
    df["integrated_intensity_bgsub_meanbg"] = df["mean_intensity_bgsub_meanbg"] * df["area"]

    # --- Lokal hintergrundkorrigiert (Ring pro Zelle) ---
    local_bg, ring_pixel_counts = compute_local_background(
        masks, gfp_img, ring_width=local_bg_ring_width
    )
    df["local_background_value"] = df["label"].map(local_bg)
    df["local_bg_ring_pixels"] = df["label"].map(ring_pixel_counts).fillna(0)
    # Fallback auf globalen Wert, falls für eine Zelle kein/kaum Ring-Hintergrund
    # ermittelbar war (z.B. komplett von anderen Zellen in einem Haufen umschlossen).
    # min_ring_pixels als Mindestmenge, ab der der lokale Wert als verlässlich gilt.
    min_ring_pixels = 30
    unreliable = df["local_bg_ring_pixels"] < min_ring_pixels
    df.loc[unreliable, "local_background_value"] = background_value
    df["local_bg_reliable"] = ~unreliable
    df["mean_intensity_localbgsub"] = df["mean_intensity"] - df["local_background_value"]
    df["integrated_intensity_localbgsub"] = df["mean_intensity_localbgsub"] * df["area"]

    df = df.rename(columns={"centroid-0": "centroid_row", "centroid-1": "centroid_col"})

    return df


# ---------------------------------------------------------------------------
# 4. Kontroll-Grafik erzeugen
# ---------------------------------------------------------------------------
def save_overview_figure(phase_img, gfp_img, masks, df, out_path):
    """Speichert eine Übersichtsgrafik: Phasenkontrast, GFP, Maske mit Zellnummern."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(phase_img, cmap="gray")
    axes[0].set_title("Phasenkontrast")

    axes[1].imshow(gfp_img, cmap="viridis")
    axes[1].set_title("GFP-Kanal")

    # Zufällige, aber reproduzierbare Farben pro Label für bessere Unterscheidbarkeit
    rng = np.random.default_rng(0)
    n_labels = masks.max()
    colors = rng.random((n_labels + 1, 3))
    colors[0] = 0  # Hintergrund schwarz
    cmap = ListedColormap(colors)

    axes[2].imshow(masks, cmap=cmap)
    boundaries = find_boundaries(masks, mode="outer")
    overlay = np.zeros((*masks.shape, 4))
    overlay[boundaries] = [1, 1, 1, 1]
    axes[2].imshow(overlay)
    axes[2].set_title(f"Segmentierung ({n_labels} Zellen)")

    for _, row in df.iterrows():
        axes[2].text(
            row["centroid_col"], row["centroid_row"], str(int(row["label"])),
            color="white", fontsize=6, ha="center", va="center",
        )

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Alles zusammen für ein Bildpaar
# ---------------------------------------------------------------------------
def process_image_pair(phase_path, gfp_path, outdir, diameter=None,
                        model_type="cpsam", gpu=False,
                        phase_channel=None, gfp_channel=None,
                        flow_threshold=0.4, cellprob_threshold=0.0,
                        min_area=None, max_area=None, min_solidity=None):
    """
    phase_path / gfp_path können auf dieselbe Multi-Channel-Datei zeigen
    (z.B. ein aus .nd2 exportiertes 3-Kanal-TIFF); in dem Fall
    phase_channel und gfp_channel setzen, um den jeweiligen Kanal
    auszuwählen (z.B. gfp_channel=0, phase_channel=1).

    min_area/max_area/min_solidity: optionale Nachfilterung implausibler
    Masken (z.B. Fokus-Halos), siehe filter_implausible_masks().
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = Path(phase_path).stem

    phase_img = load_image(phase_path, channel=phase_channel)
    gfp_img = load_image(gfp_path, channel=gfp_channel)

    focus_score = compute_focus_score(phase_img)

    masks = segment_cells(phase_img, diameter=diameter, model_type=model_type, gpu=gpu,
                           flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold)
    n_cells_before = masks.max()

    masks, n_removed = filter_implausible_masks(
        masks, min_area=min_area, max_area=max_area, min_solidity=min_solidity
    )
    n_cells = masks.max()
    if n_removed > 0:
        print(f"[{name}] {n_cells_before} Zellen erkannt, {n_removed} als implausibel "
              f"gefiltert (z.B. Halos) -> {n_cells} verbleiben. Fokus-Score: {focus_score:.1f}")
    else:
        print(f"[{name}] {n_cells} Zellen erkannt. Fokus-Score: {focus_score:.1f}")

    df = quantify_gfp(masks, gfp_img)
    df.insert(0, "image", name)
    df["focus_score"] = focus_score

    df.to_csv(outdir / f"{name}_results.csv", index=False)
    tifffile.imwrite(outdir / f"{name}_mask.tif", masks.astype(np.uint16))
    save_overview_figure(phase_img, gfp_img, masks, df, outdir / f"{name}_overview.png")

    return df


# ---------------------------------------------------------------------------
# 6. Batch-Verarbeitung eines ganzen Ordners
# ---------------------------------------------------------------------------
def batch_process(phase_dir, gfp_dir, outdir, diameter=None,
                   model_type="cyto3", gpu=False, pattern="*.tif"):
    """
    Verarbeitet alle Bildpaare in zwei Ordnern. Es wird angenommen, dass
    Phasenkontrast- und GFP-Bild denselben Dateinamen haben (jeweils im
    entsprechenden Ordner).
    """
    phase_dir = Path(phase_dir)
    gfp_dir = Path(gfp_dir)

    all_results = []
    overview_paths = []
    for phase_path in sorted(phase_dir.glob(pattern)):
        gfp_path = gfp_dir / phase_path.name
        if not gfp_path.exists():
            print(f"WARNUNG: Kein passendes GFP-Bild für {phase_path.name}, übersprungen.")
            continue
        df = process_image_pair(
            phase_path, gfp_path, outdir,
            diameter=diameter, model_type=model_type, gpu=gpu,
        )
        all_results.append(df)
        overview_paths.append(Path(outdir) / f"{phase_path.stem}_overview.png")

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        combined.to_csv(Path(outdir) / "all_results_combined.csv", index=False)
        print(f"\nFertig. Gesamt-Tabelle: {Path(outdir) / 'all_results_combined.csv'}")
        combine_overviews_to_pdf(overview_paths, Path(outdir) / "all_overviews.pdf")


def combine_overviews_to_pdf(png_paths, out_pdf_path):
    """
    Fügt mehrere Übersichts-PNGs (Phase | GFP | Maske) zu einer einzigen,
    durchblätterbaren PDF-Datei zusammen - eine Seite pro Bild. So lässt
    sich die Segmentierungsqualität über viele Sichtfelder schnell
    durchscrollen, ohne jede PNG einzeln öffnen zu müssen.
    """
    png_paths = [p for p in png_paths if Path(p).exists()]
    if not png_paths:
        print("Keine Übersichtsbilder zum Zusammenfügen gefunden.")
        return

    images = [Image.open(p).convert("RGB") for p in png_paths]
    images[0].save(out_pdf_path, save_all=True, append_images=images[1:])
    print(f"Kombinierte Übersicht ({len(images)} Seiten) gespeichert: {out_pdf_path}")


# ---------------------------------------------------------------------------
# 7. Direkte Verarbeitung einer kompletten .nd2-Datei (alle Sichtfelder)
# ---------------------------------------------------------------------------
def process_nd2_file(nd2_path, outdir, diameter=None, model_type="cpsam",
                      gpu=False, phase_channel=2, gfp_channel=0,
                      flow_threshold=0.4, cellprob_threshold=0.0,
                      min_area=None, max_area=None, min_solidity=None):
    """
    Liest eine .nd2-Datei mit mehreren Sichtfeldern (Positionen) und
    mehreren Kanälen ein und verarbeitet jedes Sichtfeld einzeln.

    Benötigt: pip install nd2
    """
    if nd2 is None:
        raise ImportError(
            "Das Paket 'nd2' wird benötigt, um .nd2-Dateien direkt einzulesen. "
            "Installieren mit: py -m pip install nd2"
        )

    nd2_path = Path(nd2_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with nd2.ND2File(str(nd2_path)) as f:
        sizes = f.sizes  # z.B. {'P': 25, 'C': 3, 'Y': 2424, 'X': 2424}
        print(f"Gefundene Dimensionen in {nd2_path.name}: {sizes}")
        arr = f.asarray()  # lädt die gesamte Datei in den Speicher
        axes = "".join(f.sizes.keys())  # Reihenfolge der Achsen im Array

    if "C" not in axes:
        raise ValueError(
            f"'{nd2_path.name}' hat keine Kanal-Achse (gefundene Achsen: '{axes}', "
            f"Dimensionen: {sizes}). Vermutlich eine Einzelkanal-Aufnahme statt der "
            f"erwarteten 3 Kanäle (GFP + 2x Phase) - diese Datei passt nicht zum "
            f"erwarteten Format und wird übersprungen."
        )

    # Positions-Achse ("P") und Kanal-Achse ("C") in Standardposition bringen
    p_axis = axes.index("P") if "P" in axes else None
    c_axis = axes.index("C")

    n_positions = sizes.get("P", 1)
    print(f"{n_positions} Sichtfelder gefunden. Starte Verarbeitung...")

    all_results = []
    overview_paths = []
    for p in range(n_positions):
        # Entsprechenden Slice für dieses Sichtfeld extrahieren
        if p_axis is not None:
            frame = np.take(arr, indices=p, axis=p_axis)
            # c_axis-Index anpassen, falls p_axis davor lag
            this_c_axis = c_axis if p_axis > c_axis else c_axis - 1
        else:
            frame = arr
            this_c_axis = c_axis

        phase_img = np.take(frame, indices=phase_channel, axis=this_c_axis).astype(np.float32)
        gfp_img = np.take(frame, indices=gfp_channel, axis=this_c_axis).astype(np.float32)

        name = f"{nd2_path.stem}_pos{p+1:02d}"
        print(f"\n--- Sichtfeld {p+1}/{n_positions} ({name}) ---")

        focus_score = compute_focus_score(phase_img)

        masks = segment_cells(phase_img, diameter=diameter, model_type=model_type, gpu=gpu,
                               flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold)
        n_cells_before = masks.max()

        masks, n_removed = filter_implausible_masks(
            masks, min_area=min_area, max_area=max_area, min_solidity=min_solidity
        )
        n_cells = masks.max()
        if n_removed > 0:
            print(f"[{name}] {n_cells_before} Zellen erkannt, {n_removed} als implausibel "
                  f"gefiltert (z.B. Halos) -> {n_cells} verbleiben. Fokus-Score: {focus_score:.1f}")
        else:
            print(f"[{name}] {n_cells} Zellen erkannt. Fokus-Score: {focus_score:.1f}")

        df = quantify_gfp(masks, gfp_img)
        df.insert(0, "image", name)
        df["focus_score"] = focus_score
        df.to_csv(outdir / f"{name}_results.csv", index=False)
        tifffile.imwrite(outdir / f"{name}_mask.tif", masks.astype(np.uint16))
        overview_path = outdir / f"{name}_overview.png"
        save_overview_figure(phase_img, gfp_img, masks, df, overview_path)
        overview_paths.append(overview_path)

        all_results.append(df)

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(outdir / f"{nd2_path.stem}_all_results_combined.csv", index=False)
    print(f"\nFertig. Gesamt-Tabelle: {outdir / (nd2_path.stem + '_all_results_combined.csv')}")
    print(f"Gesamtzahl erkannter Zellen über alle Sichtfelder: {len(combined)}")

    combine_overviews_to_pdf(
        overview_paths, outdir / f"{nd2_path.stem}_all_overviews.pdf"
    )

    return combined


# ---------------------------------------------------------------------------
# 8. Alle .nd2-Dateien in einem Ordner nacheinander verarbeiten
# ---------------------------------------------------------------------------
def batch_process_nd2_dir(nd2_dir, outdir, diameter=None, model_type="cpsam",
                           gpu=False, phase_channel=2, gfp_channel=0,
                           pattern="*.nd2", flow_threshold=0.4, cellprob_threshold=0.0,
                           min_area=None, max_area=None, min_solidity=None):
    """
    Verarbeitet alle .nd2-Dateien in einem Ordner nacheinander (z.B. die
    6 Aufnahmen eines Messtags). Für jede Datei wird ein eigener
    Unterordner in outdir angelegt (benannt nach der .nd2-Datei), damit
    die Ergebnisse (CSV, Masken, Übersichts-PDF) sauber getrennt bleiben.
    Zusätzlich wird eine Gesamt-CSV über alle Dateien/Sichtfelder/Zellen
    hinweg erstellt.
    """
    nd2_dir = Path(nd2_dir)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    nd2_files = sorted(nd2_dir.glob(pattern))
    if not nd2_files:
        print(f"Keine .nd2-Dateien in {nd2_dir} gefunden.")
        return

    print(f"{len(nd2_files)} .nd2-Dateien gefunden: {[f.name for f in nd2_files]}")

    all_results = []
    for i, nd2_path in enumerate(nd2_files, start=1):
        print(f"\n{'='*70}")
        print(f"Datei {i}/{len(nd2_files)}: {nd2_path.name}")
        print(f"{'='*70}")

        file_outdir = outdir / nd2_path.stem
        df = process_nd2_file(
            nd2_path, file_outdir,
            diameter=diameter, model_type=model_type, gpu=gpu,
            phase_channel=phase_channel, gfp_channel=gfp_channel,
            flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
            min_area=min_area, max_area=max_area, min_solidity=min_solidity,
        )
        all_results.append(df)

    combined = pd.concat(all_results, ignore_index=True)
    combined_path = outdir / "all_nd2_files_combined.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\n{'='*70}")
    print(f"Alle Dateien fertig verarbeitet.")
    print(f"Gesamt-Tabelle über alle Dateien: {combined_path}")
    print(f"Gesamtzahl erkannter Zellen über alle Dateien/Sichtfelder: {len(combined)}")


# ---------------------------------------------------------------------------
# 9. Ganze Experiment-Struktur verarbeiten: Oberordner -> Tag-Unterordner
#    -> je mehrere Strain-.nd2-Dateien
# ---------------------------------------------------------------------------
def process_experiment_folder(top_dir, outdir, diameter=None, model_type="cpsam",
                               gpu=False, phase_channel=2, gfp_channel=0,
                               pattern="*.nd2", flow_threshold=0.4, cellprob_threshold=0.0,
                               min_area=None, max_area=None, min_solidity=None):
    """
    Erwartete Struktur:
        top_dir/
            2024-05-06/              <- ein Unterordner pro Tag (beliebiger Name)
                strainA.nd2
                strainB.nd2
                ...
            2024-05-13/
                strainA.nd2
                ...

    Der Unterordnername wird als 'day', der .nd2-Dateiname (ohne Endung)
    als 'strain' in die Ergebnistabelle geschrieben. Am Ende entsteht eine
    Gesamt-CSV 'experiment_all_results.csv' mit allen Zellen aller
    Tage/Strains - die Basis für die spätere Verteilungs-Visualisierung.
    """
    top_dir = Path(top_dir)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    day_dirs = sorted([d for d in top_dir.iterdir() if d.is_dir()])
    if not day_dirs:
        print(f"Keine Unterordner (Tage) in {top_dir} gefunden.")
        return

    print(f"{len(day_dirs)} Tag-Ordner gefunden: {[d.name for d in day_dirs]}")

    all_results = []
    for day_dir in day_dirs:
        nd2_files = sorted(day_dir.glob(pattern))
        if not nd2_files:
            print(f"WARNUNG: Keine .nd2-Dateien in {day_dir}, übersprungen.")
            continue

        day_label = day_dir.name
        for nd2_path in nd2_files:
            strain_label = nd2_path.stem
            print(f"\n{'='*70}")
            print(f"Tag: {day_label} | Strain: {strain_label} | Datei: {nd2_path.name}")
            print(f"{'='*70}")

            file_outdir = outdir / day_label / strain_label
            df = process_nd2_file(
                nd2_path, file_outdir,
                diameter=diameter, model_type=model_type, gpu=gpu,
                phase_channel=phase_channel, gfp_channel=gfp_channel,
                flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
                min_area=min_area, max_area=max_area, min_solidity=min_solidity,
            )
            df.insert(0, "strain", strain_label)
            df.insert(0, "day", day_label)
            all_results.append(df)

    combined = pd.concat(all_results, ignore_index=True)
    combined_path = outdir / "experiment_all_results.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\n{'='*70}")
    print(f"Experiment komplett verarbeitet.")
    print(f"Gesamt-Tabelle (Basis für Visualisierung): {combined_path}")
    print(f"Gesamtzahl erkannter Zellen: {len(combined)}")
    return combined


# ---------------------------------------------------------------------------
# 10. Struktur: Oberordner -> je ein Ordner pro "Tag_Strain", darin mehrere
#     .nd2-Dateien (Replikate). Pro Ordner wird eine CSV direkt im
#     Ergebnisordner abgelegt, benannt nach Datum und Strain.
# ---------------------------------------------------------------------------
def parse_day_strain_from_folder(folder_name):
    """
    Erwartet Ordnernamen im Muster 'JJJJMMTT_strain' (auch 'JJJJMMTT-strain'), z.B.
    '20260923_act5-gfp-k1' -> ('20260923', 'act5-gfp-k1').
    Falls kein Datum am Anfang erkannt wird, wird der ganze Name als
    Strain übernommen und day=None gesetzt.
    """
    m = re.match(r"^(\d{8})[_\-\s]+(.+)$", folder_name)
    if m:
        return m.group(1), m.group(2)
    return None, folder_name


def process_day_strain_folders(top_dir, outdir, diameter=None, model_type="cpsam",
                                gpu=False, phase_channel=2, gfp_channel=0,
                                pattern="*.nd2", flow_threshold=0.4, cellprob_threshold=0.0,
                                min_area=None, max_area=None, min_solidity=None,
                                exclude_dir_names=("ergebnisse", "ergebnis", "results", "output")):
    """
    top_dir enthält mehrere Unterordner (je einer pro Tag+Strain-Kombination,
    z.B. '20260923_act5-gfp-k1'), jeweils mit mehreren .nd2-Dateien
    (Replikaten) darin. Ein evtl. vorhandener Ergebnisordner (z.B.
    'ergebnisse') wird automatisch übersprungen.

    Pro Unterordner wird eine eigene CSV direkt in outdir gespeichert,
    benannt als '{Datum}_{Strain}_results.csv'. Masken/Übersichtsbilder
    landen zusätzlich in outdir/{Ordnername}/... zur Qualitätskontrolle.
    """
    top_dir = Path(top_dir)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    candidate_dirs = sorted([
        d for d in top_dir.iterdir()
        if d.is_dir() and d.name.lower() not in exclude_dir_names
        and d.resolve() != outdir.resolve()
    ])
    if not candidate_dirs:
        print(f"Keine passenden Unterordner in {top_dir} gefunden.")
        return

    print(f"{len(candidate_dirs)} Ordner gefunden: {[d.name for d in candidate_dirs]}")

    summary_rows = []
    for folder in candidate_dirs:
        nd2_files = sorted(folder.glob(pattern))
        if not nd2_files:
            print(f"WARNUNG: Keine .nd2-Dateien in '{folder.name}', übersprungen.")
            continue

        day, strain = parse_day_strain_from_folder(folder.name)
        label = f"{day}_{strain}" if day else strain
        out_csv = outdir / f"{label}_results.csv"

        # Resume: bereits fertig verarbeitete Ordner nicht nochmal rechnen
        if out_csv.exists():
            print(f"Überspringe '{folder.name}': {out_csv.name} existiert bereits.")
            existing = pd.read_csv(out_csv)
            summary_rows.append({"day": day, "strain": strain, "n_cells": len(existing),
                                  "csv": str(out_csv), "status": "bereits vorhanden"})
            continue

        print(f"\n{'='*70}")
        print(f"Ordner: {folder.name}  ->  Tag={day}, Strain={strain}")
        print(f"{'='*70}")

        folder_outdir = outdir / folder.name
        all_results = []
        for nd2_path in nd2_files:
            file_outdir = folder_outdir / nd2_path.stem
            try:
                df = process_nd2_file(
                    nd2_path, file_outdir,
                    diameter=diameter, model_type=model_type, gpu=gpu,
                    phase_channel=phase_channel, gfp_channel=gfp_channel,
                    flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
                    min_area=min_area, max_area=max_area, min_solidity=min_solidity,
                )
            except Exception as e:
                print(f"FEHLER bei '{nd2_path.name}', wird übersprungen: {e}")
                continue
            df.insert(0, "nd2_file", nd2_path.stem)
            all_results.append(df)

        if not all_results:
            print(f"WARNUNG: Keine verwertbaren Dateien in '{folder.name}', kein CSV erzeugt.")
            summary_rows.append({"day": day, "strain": strain, "n_cells": 0,
                                  "csv": None, "status": "alle Dateien fehlgeschlagen"})
            continue

        combined = pd.concat(all_results, ignore_index=True)
        combined.insert(0, "strain", strain)
        combined.insert(0, "day", day)

        combined.to_csv(out_csv, index=False)
        print(f"Gespeichert: {out_csv}  ({len(combined)} Zellen)")
        summary_rows.append({"day": day, "strain": strain, "n_cells": len(combined),
                              "csv": str(out_csv), "status": "ok"})

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(outdir / "_overview_all_folders.csv", index=False)
    print(f"\n{'='*70}")
    print("Alle Ordner fertig verarbeitet. Übersicht:")
    print(summary_df)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", help="Pfad zu einem einzelnen Phasenkontrastbild")
    parser.add_argument("--gfp", help="Pfad zu einem einzelnen GFP-Bild")
    parser.add_argument("--phase_dir", help="Ordner mit Phasenkontrastbildern (Batch-Modus)")
    parser.add_argument("--gfp_dir", help="Ordner mit GFP-Bildern (Batch-Modus)")
    parser.add_argument("--nd2", help="Pfad zu einer .nd2-Datei mit mehreren Sichtfeldern "
                                       "(verarbeitet automatisch alle Positionen)")
    parser.add_argument("--nd2_dir", help="Pfad zu einem Ordner mit mehreren .nd2-Dateien "
                                           "(z.B. alle Aufnahmen eines Messtags, verarbeitet "
                                           "automatisch alle Dateien nacheinander)")
    parser.add_argument("--experiment_dir", help="Pfad zum Oberordner mit einem Unterordner "
                                                  "pro Tag, darin je mehrere Strain-.nd2-Dateien. "
                                                  "Erstellt eine Gesamt-CSV mit 'day'- und "
                                                  "'strain'-Spalten für die Visualisierung.")
    parser.add_argument("--day_strain_dir", help="Pfad zum Oberordner mit einem Unterordner pro "
                                                  "'JJJJMMTT_strain'-Kombination (z.B. "
                                                  "20260923_act5-gfp-k1), darin mehrere .nd2-"
                                                  "Replikate. Erstellt pro Ordner eine eigene CSV, "
                                                  "benannt nach Datum+Strain, direkt in --outdir. "
                                                  "Ein 'ergebnisse'-Unterordner wird automatisch "
                                                  "übersprungen.")
    parser.add_argument("--outdir", required=True, help="Ausgabeordner")
    parser.add_argument("--diameter", type=float, default=None,
                         help="Geschätzter Zelldurchmesser in Pixeln (empfohlen!)")
    parser.add_argument("--model_type", default="cpsam",
                         help="Cellpose-Modelltyp (Standard: 'cpsam', Cellpose >= 4.0)")
    parser.add_argument("--gpu", action="store_true", help="GPU verwenden")
    parser.add_argument("--flow_threshold", type=float, default=0.4,
                         help="Cellpose flow_threshold (Standard 0.4). Kleiner = strenger, "
                              "verwirft eher unsaubere/haloartige Masken.")
    parser.add_argument("--cellprob_threshold", type=float, default=0.0,
                         help="Cellpose cellprob_threshold (Standard 0.0). Höher = "
                              "konservativer, ignoriert eher schwache/diffuse Signale (Halos).")
    parser.add_argument("--min_area", type=int, default=None,
                         help="Nachfilterung: minimale Maskenfläche in Pixeln")
    parser.add_argument("--max_area", type=int, default=None,
                         help="Nachfilterung: maximale Maskenfläche in Pixeln")
    parser.add_argument("--min_solidity", type=float, default=None,
                         help="Nachfilterung: minimale Solidity (0-1), z.B. 0.85-0.9. "
                              "Entfernt ringförmige/unregelmäßige Masken wie Fokus-Halos.")
    parser.add_argument("--phase_channel", type=int, default=None,
                         help="Kanal-Index für Phasenkontrast, falls --phase und --gfp "
                              "auf dieselbe Multi-Channel-Datei zeigen (z.B. ND2-Export)")
    parser.add_argument("--gfp_channel", type=int, default=None,
                         help="Kanal-Index für GFP, falls --phase und --gfp "
                              "auf dieselbe Multi-Channel-Datei zeigen (z.B. ND2-Export)")
    args = parser.parse_args()

    common_kwargs = dict(
        flow_threshold=args.flow_threshold, cellprob_threshold=args.cellprob_threshold,
        min_area=args.min_area, max_area=args.max_area, min_solidity=args.min_solidity,
    )

    if args.day_strain_dir:
        process_day_strain_folders(
            args.day_strain_dir, args.outdir,
            diameter=args.diameter, model_type=args.model_type, gpu=args.gpu,
            phase_channel=(args.phase_channel if args.phase_channel is not None else 2),
            gfp_channel=(args.gfp_channel if args.gfp_channel is not None else 0),
            **common_kwargs,
        )
    elif args.experiment_dir:
        process_experiment_folder(
            args.experiment_dir, args.outdir,
            diameter=args.diameter, model_type=args.model_type, gpu=args.gpu,
            phase_channel=(args.phase_channel if args.phase_channel is not None else 2),
            gfp_channel=(args.gfp_channel if args.gfp_channel is not None else 0),
            **common_kwargs,
        )
    elif args.nd2_dir:
        batch_process_nd2_dir(
            args.nd2_dir, args.outdir,
            diameter=args.diameter, model_type=args.model_type, gpu=args.gpu,
            phase_channel=(args.phase_channel if args.phase_channel is not None else 2),
            gfp_channel=(args.gfp_channel if args.gfp_channel is not None else 0),
            **common_kwargs,
        )
    elif args.nd2:
        process_nd2_file(
            args.nd2, args.outdir,
            diameter=args.diameter, model_type=args.model_type, gpu=args.gpu,
            phase_channel=(args.phase_channel if args.phase_channel is not None else 2),
            gfp_channel=(args.gfp_channel if args.gfp_channel is not None else 0),
            **common_kwargs,
        )
    elif args.phase and args.gfp:
        process_image_pair(
            args.phase, args.gfp, args.outdir,
            diameter=args.diameter, model_type=args.model_type, gpu=args.gpu,
            phase_channel=args.phase_channel, gfp_channel=args.gfp_channel,
            **common_kwargs,
        )
    elif args.phase_dir and args.gfp_dir:
        batch_process(
            args.phase_dir, args.gfp_dir, args.outdir,
            diameter=args.diameter, model_type=args.model_type, gpu=args.gpu,
        )
    else:
        parser.error(
            "Entweder --day_strain_dir (Oberordner mit 'Tag_Strain'-Unterordnern), "
            "--experiment_dir (Oberordner mit Tag-Unterordnern), "
            "--nd2_dir (Ordner mit mehreren .nd2-Dateien), "
            "--nd2 (einzelne .nd2-Datei), --phase und --gfp (Einzelbild) "
            "oder --phase_dir und --gfp_dir (Batch) angeben."
        )
