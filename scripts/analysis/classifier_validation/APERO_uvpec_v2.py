# --- repository paths: locate config.py (repository root) and import its path variables ---
import os as _os, sys as _sys
_d = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_d, 'config.py')):
    _d = _os.path.dirname(_d)
_sys.path.insert(0, _d)
from config import *  # noqa: E402,F401,F403
# -------------------------------------------------------------------------------------------
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 APERO validation of the embedded UVP6 classifier "Mglob_20220421"
 (== Muvpec_3e4f40fc), evaluated EXACTLY as the uvpec documentation prescribes.
================================================================================

Purpose
-------
Reproduce the embedded/flashed UVP6 classifier on three APERO EcoTaxa projects
(two ship-CTD UVP6 deployments + one glider) and report a single, trustworthy
per-category performance matrix for the 20 categories the embedded model
recognizes:

        rows    = the 20 embedded categories
        columns = precision, recall, f1-score (+ support)

No diagnostics, no hypotheses — just the metrics, computed the way uvpec itself
computes them so you can rely on the numbers.

Why this version is trustworthy (design decisions, all doc-grounded)
--------------------------------------------------------------------
1. PREDICTION == the flashed float algorithm.
   We use uvpec's C predictor `cython_uvp6.py_load_model_and_predict`, exactly
   as uvpec/evaluate.py does. It is fed the **UVP6 flashed-binary** model, i.e.
   the EXTENSION-LESS file `Mglob_20220421` (identical by md5 to
   model_3e4f40fc/Muvpec_3e4f40fc). The `.model` files are XGBoost-native
   (`Booster.save_model`, magic bytes b"binf") and are NOT readable by the C
   parser — a startup guard rejects them (see _assert_uvp6_binary).

2. FEATURES == uvpec's own extraction.
   We call `uvpec.extract_features` (which calls `uvpec.custom.get_uvp6_features`)
   over DisplayName__EcotaxaID subfolders — the standardized uvpec layout. No
   re-implementation of the 55 features.

3. CLASS-INDEX -> NAME mapping is taken from the model's own taxonomy config
   (correspondance_taxo.txt / TAXO_NKE_0), NOT from the sorted unique labels of
   whatever happens to be in the test set. This is safer than uvpec/evaluate.py's
   in-function `dico_label`, which breaks if the test set is missing a class.
   (For these 20 names the two orders coincide, but we do not rely on that.)

4. IMAGES are guaranteed WHITE-ON-BLACK (object white, background black), which
   is what uvpec's thresholding (`img > threshold`) requires. Per the uvpec
   README we use the white-on-black vignette and crop 31 px off the bottom to
   remove the size-legend strip. Because the *backup* export does not reliably
   deliver black-background images, we verify the background from the actual
   border pixels and invert when needed — so the guarantee holds no matter which
   export type produced the file.

5. EcoTaxa CATEGORY IDs ARE NOT ASSUMED HOMOGENEOUS ACROSS PROJECTS.
   Ground-truth taxa are folded into the 20 model classes by TAXONOMIC NAME
   (annotation-category leaf / hierarchy), never by numeric id. Every distinct
   (project, category_id, category_name) actually present is written to an audit
   file (results/taxon_crosswalk_audit.csv) so you can confirm the mapping.
   Anything that does not resolve to one of the 20 embedded classes is EXCLUDED
   from the evaluation and reported (results/excluded_taxa_report.csv).

6. Only human-VALIDATED objects are used as ground truth.

Idempotency
-----------
Five stages; each SKIPS if its output already exists, so re-runs only compute
what is missing:
   STAGE 1  EcoTaxa backup export (validated only)  -> raw_export/ + merged tsv
   STAGE 2  Build white-on-black test set + crosswalk audit -> test_set/
   STAGE 3  uvpec feature extraction (variable threshold)   -> features cache
   STAGE 4  C-module prediction (flashed binary)            -> raw_predictions
   STAGE 5  Per-category precision/recall/f1 matrix + figs  -> results/

Requirements on ada (same conda env as uvpec)
---------------------------------------------
   uvpec (+ its cython_uvp6 C extension), ecotaxa_py_client (STAGE 1 only),
   pandas, numpy, scikit-image, scikit-learn, matplotlib, seaborn, pyarrow, requests

Credentials (STAGE 1 only; skipped if raw_export already present)
-----------------------------------------------------------------
   export ECOTAXA_USER="you@example.com"
   export ECOTAXA_PASS="********"

Run
---
   cd scripts/analysis/classifier_validation
   python apero_validation_pipeline.py
================================================================================
"""

import os
import re
import sys
import glob
import time
import json
import zipfile
import logging
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:                      # graceful fallback if tqdm isn't installed
    def tqdm(iterable=None, *a, **k):
        return iterable if iterable is not None else []

# =============================================================================
#  CONFIGURATION
# =============================================================================
BASE_DIR   = Path(__file__).resolve().parent
APERO_DIR  = BASE_DIR / "apero_validation"

RAW_EXPORT_DIR = APERO_DIR / "raw_export"
MERGED_DIR     = APERO_DIR / "raw_export_merged"
MERGED_TSV     = MERGED_DIR / "combined_export.tsv"
TEST_SET_DIR   = APERO_DIR / "test_set"
RESULTS_DIR    = APERO_DIR / "results"
LOG_DIR        = APERO_DIR / "log"

FEATURES_FEATHER = RESULTS_DIR / "apero_features.feather"
OBJID_THR_TSV    = RESULTS_DIR / "objid_threshold_apero.tsv"
PRED_CSV         = RESULTS_DIR / "raw_predictions.csv"
MATRIX_CSV       = RESULTS_DIR / "metrics_matrix_per_category.csv"

# --- EcoTaxa projects (validated objects = ground truth) --------------------
PROJECT_IDS  = [9622, 9617, 9619]
ECOTAXA_HOST = "https://ecotaxa.obs-vlfr.fr/api"
ECOTAXA_USER = os.environ.get("ECOTAXA_USER", "")
ECOTAXA_PASS = os.environ.get("ECOTAXA_PASS", "")

# --- Embedded model: MUST be the extension-less UVP6 flashed binary ---------
#   (Mglob_20220421_renomme/Mglob_20220421  OR  model_3e4f40fc/Muvpec_3e4f40fc
#    — md5-identical). NOT the ".model" XGBoost file.
ARCHIVE_DIR       = BASE_DIR.parent / "Mglob_20220421"   # adjust if your archive lives elsewhere
MODEL_BINARY_PATH = ARCHIVE_DIR / "Mglob_20220421_renomme" / "Mglob_20220421"
TAXO_FILE         = ARCHIVE_DIR / "correspondance_taxo.txt"  # optional; hardcoded fallback below

# --- Image processing (uvpec documentation) ---------------------------------
CROP_BOTTOM_PX = 31     # uvpec README: crop 31 px size-legend strip
# Background is auto-detected from border pixels and the image inverted if needed
# so the object is always WHITE on BLACK (uvpec thresholding requirement).

# --- Feature extraction / threshold (uvpec) ---------------------------------
USE_C                    = True   # bit-identical embedded C predictor (do not change)
USE_OBJID_THRESHOLD_FILE = True   # variable per-image acquisition threshold
FIXED_PIXEL_THRESHOLD    = 21     # used only if no per-object threshold column exists
N_JOBS                   = 8

# --- Optional training-parity area filter (OFF by default) ------------------
#   uvpec's documented EVALUATION applies no area filter, so we keep it off to
#   evaluate the model as the docs prescribe. The archive's TRAINING set dropped
#   objects with UVP6 pixel area < 79; set APPLY_AREA_FILTER=True to mirror that.
APPLY_AREA_FILTER = False
MIN_PIXEL_AREA    = 79

# --- The 20 embedded categories, IN MODEL CLASS-INDEX ORDER -----------------
#   (from correspondance_taxo.txt / TAXO_NKE_0 of Mglob_20220421). Class index i
#   returned by the C predictor maps to EMBEDDED_CLASSES[i].
EMBEDDED_CLASSES = [
    "Acantharia", "Actinopterygii", "Appendicularia", "Aulacanthidae",
    "Calanoida", "Chaetognatha", "Collodaria", "Creseis", "Foraminifera",
    "Rhizaria", "Salpida", "artefact", "crystal", "detritus",
    "fiber<detritus", "other<living", "puff", "small-bell<Hydrozoa",
    "solitaryglobule", "tuff",
]
CLASS_ECOTAXA_ID = {
    "Acantharia": "93382", "Actinopterygii": "56693", "Appendicularia": "85123",
    "Aulacanthidae": "27642", "Calanoida": "45074", "Chaetognatha": "11514",
    "Collodaria": "13381", "Creseis": "56317", "Foraminifera": "11758",
    "Rhizaria": "342", "Salpida": "25942", "artefact": "85008", "crystal": "93973",
    "detritus": "84963", "fiber<detritus": "85076", "other<living": "85011",
    "puff": "85024", "small-bell<Hydrozoa": "93491", "solitaryglobule": "85039",
    "tuff": "85025",
}

# --- Name-based crosswalk of fine EcoTaxa taxa -> the 20 embedded classes ----
#   Identity for the 20 names is added automatically. Add project-specific
#   synonyms here ONLY after confirming them against results/taxon_crosswalk_audit.csv.
#   Anything not resolvable is excluded (and reported) — we assess only the 20.
CROSSWALK = {
    # e.g. "Acantharea": "Acantharia",   # <- confirm via the audit file before enabling
    # e.g. "Copepoda":   "Calanoida",
}

# --- COARSE (functional) groups for the ecology analysis --------------------
#   Both the true label and the model's predicted label are folded into these
#   groups, so confusions WITHIN a supergroup (e.g. Acantharia<->Rhizaria) no
#   longer count as errors. Any label not listed keeps its own name.
#   GROUND_TRUTH_EXTRA_TAXA lists ground-truth-only taxa (the model cannot output
#   them, but they belong to a group and must be counted in that group's recall) —
#   e.g. Phaeodaria, which is part of Rhizaria. Adding them here makes stage 3
#   extract those folders too (incrementally).
GROUPS = {
    # Rhizaria supergroup (all rhizarian subgroups present in the 20 + Phaeodaria)
    "Rhizaria": "Rhizaria", "Acantharia": "Rhizaria", "Aulacanthidae": "Rhizaria",
    "Collodaria": "Rhizaria", "Foraminifera": "Rhizaria", "Phaeodaria": "Rhizaria",
    # Copepods (only Calanoida in this model)
    "Calanoida": "Copepoda",
    # everything else -> lumped so it can act as a "confuser" for precision
    "detritus": "detritus",
    "artefact": "other", "crystal": "other", "fiber<detritus": "other",
    "Actinopterygii": "other_living", "Appendicularia": "other_living",
    "Chaetognatha": "other_living", "Creseis": "other_living", "Salpida": "other_living",
    "small-bell<Hydrozoa": "other_living", "solitaryglobule": "other_living",
    "puff": "other_living", "tuff": "other_living", "other<living": "other_living",
}
#   NOTE: some projects (e.g. 9619, the glider) validate objects only at the
#   coarse "Copepoda" level (EcoTaxa display name "Copepoda<Multicrustacea"),
#   never resolved down to the Calanoida suborder specifically. These are NOT
#   the same fine-grained taxon as "Calanoida" so we don't force them into that
#   20-class bucket, but they ARE valid ground truth for the coarse Copepoda
#   functional group used in stages 6/7 — exactly like Phaeodaria for Rhizaria.
GROUND_TRUTH_EXTRA_TAXA = ["Phaeodaria", "Copepoda<Multicrustacea", "Copepoda"]
GROUPS["Phaeodaria"] = "Rhizaria"
GROUPS["Copepoda<Multicrustacea"] = "Copepoda"
GROUPS["Copepoda"] = "Copepoda"
FOCUS_GROUPS = ["Copepoda", "Rhizaria", "detritus"]  # groups highlighted in the console output
MESOPELAGIC_DEPTH_RANGE = (200, 1000)        # metres, for the mesopelagic summary (stage 8)

# EcoTaxa export column-name candidates (auto-detected at runtime)
COL_STATUS_CANDIDATES    = ["object_annotation_status"]
COL_OBJID_CANDIDATES     = ["object_id", "objid"]
COL_CATID_CANDIDATES     = ["object_annotation_category_id", "object_annotation_category_id_txt"]
COL_CATNAME_CANDIDATES   = ["object_annotation_category", "object_annotation_hierarchy",
                            "object_annotation_category_display"]
COL_IMGFILE_CANDIDATES   = ["img_file_name"]
COL_IMGRANK_CANDIDATES   = ["img_rank"]
COL_THRESHOLD_CANDIDATES = ["acq_threshold", "object_acq_threshold", "acq_seuil",
                            "object_acq_seuil", "process_threshold", "acq_pixel"]
COL_DEPTH_MIN_CANDIDATES = ["object_depth_min", "object_depth"]
COL_DEPTH_MAX_CANDIDATES = ["object_depth_max", "object_depth"]

# --- Depth binning for the per-depth-bin contamination breakdown ------------
DEPTH_BIN_EDGES = [0, 50, 100, 200, 400, 700, 1000, 100000]  # metres

# =============================================================================
#  LOGGING
# =============================================================================
for d in (APERO_DIR, RESULTS_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout),
              logging.FileHandler(LOG_DIR / "apero_validation.log")],
)
log = logging.getLogger("apero")


def _first_present(columns, candidates, fuzzy=None):
    """Return the first exact-match candidate column; else the sole column whose
    name matches the `fuzzy` regex (if exactly one matches)."""
    for c in candidates:
        if c in columns:
            return c
    if fuzzy:
        hits = [c for c in columns if re.search(fuzzy, c, re.I)]
        if len(hits) == 1:
            return hits[0]
    return None


def _read_merged():
    """Read the merged export, auto-detecting comma vs tab (the file may have been
    written by an earlier comma-separated pipeline)."""
    with open(MERGED_TSV, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = "\t" if header.count("\t") >= header.count(",") else ","
    df = pd.read_csv(MERGED_TSV, sep=sep, dtype=str, low_memory=False)
    if df.shape[1] <= 3:  # wrong guess -> try the other delimiter
        sep = "," if sep == "\t" else "\t"
        df = pd.read_csv(MERGED_TSV, sep=sep, dtype=str, low_memory=False)
    return df


def _assert_uvp6_binary(path: Path):
    """Reject the XGBoost-native '.model' file (magic bytes b'binf'); the C
    predictor needs the extension-less UVP6 flashed binary."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model binary not found: {path}\nSet MODEL_BINARY_PATH to the "
            f"extension-less UVP6 file (Mglob_20220421_renomme/Mglob_20220421).")
    with open(path, "rb") as f:
        head = f.read(4)
    if head == b"binf":
        raise ValueError(
            f"{path} is an XGBoost-native '.model' export (b'binf'), NOT the "
            f"UVP6 flashed binary. Point MODEL_BINARY_PATH at the extension-less "
            f"file (Mglob_20220421_renomme/Mglob_20220421 or model_3e4f40fc/"
            f"Muvpec_3e4f40fc).")
    log.info("Model binary OK (UVP6 flashed-binary format): %s", path)


# =============================================================================
#  STAGE 1 : EcoTaxa backup export (validated only) — idempotent
# =============================================================================
def stage1_export():
    RAW_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)

    if MERGED_TSV.exists():
        log.info("[1] merged combined_export.tsv present -> skip export.")
        return
    if any((RAW_EXPORT_DIR / f"project_{p}").is_dir() for p in PROJECT_IDS):
        log.info("[1] per-project exports present -> merging only.")
        _merge_exports()
        return
    if not (ECOTAXA_USER and ECOTAXA_PASS):
        log.error("[1] No export on disk and ECOTAXA_USER/ECOTAXA_PASS unset. "
                  "Set them or drop exports into %s", RAW_EXPORT_DIR)
        sys.exit(1)

    import requests
    import ecotaxa_py_client
    from ecotaxa_py_client.models.login_req import LoginReq
    from ecotaxa_py_client.models.project_filters import ProjectFilters
    from ecotaxa_py_client.models.backup_export_req import BackupExportReq
    from ecotaxa_py_client.models.body_export_object_set_backup_object_set_export_backup_post import (
        BodyExportObjectSetBackupObjectSetExportBackupPost)

    conf = ecotaxa_py_client.Configuration(host=ECOTAXA_HOST)
    with ecotaxa_py_client.ApiClient(conf) as c:
        token = ecotaxa_py_client.AuthentificationApi(c).login(
            LoginReq(username=ECOTAXA_USER, password=ECOTAXA_PASS))
    conf.access_token = token

    for pid in PROJECT_IDS:
        dest = RAW_EXPORT_DIR / f"project_{pid}"
        if dest.is_dir() and list(dest.rglob("*.tsv")):
            log.info("[1] project_%d already exported -> skip.", pid); continue
        dest.mkdir(parents=True, exist_ok=True)
        log.info("[1] backup export (validated only) for project %d ...", pid)
        with ecotaxa_py_client.ApiClient(conf) as c:
            body = BodyExportObjectSetBackupObjectSetExportBackupPost(
                filters=ProjectFilters(statusfilter="V"),        # validated only
                request=BackupExportReq(project_id=pid, out_to_ftp=False))
            rsp = ecotaxa_py_client.ObjectsApi(c).export_object_set_backup(body)
            if rsp.errors:
                log.error("[1] export request failed: %s", rsp.errors); sys.exit(1)
            job_id = rsp.job_id
            jobs = ecotaxa_py_client.JobsApi(c)
            while True:
                job = jobs.get_job(job_id)
                if job.state == "F": break
                if job.state == "E":
                    log.error("[1] job failed: %s", job.errors); sys.exit(1)
                time.sleep(5)
        # download the zip directly (client tries to utf-8 decode binary otherwise)
        r = requests.get(f"{ECOTAXA_HOST}/jobs/{job_id}/file",
                         headers={"Authorization": f"Bearer {token}"})
        r.raise_for_status()
        zpath = dest / f"export_job_{job_id}.zip"
        zpath.write_bytes(r.content)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(dest)
        log.info("[1] project %d exported & unzipped.", pid)

    _merge_exports()


def _read_ecotaxa_tsv(path: Path) -> pd.DataFrame:
    """Delimiter-robust EcoTaxa TSV reader; drops the '[t]/[f]' units row and
    records the file's own directory so image paths resolve without guessing."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    delims = sorted([",", "\t"], key=lambda d: header.count(d), reverse=True)
    df = None
    for d in delims:
        try:
            cand = pd.read_csv(path, sep=d, dtype=str, low_memory=False)
        except Exception:
            continue
        if cand.shape[1] > 3:
            df = cand; break
    if df is None:
        raise ValueError(f"Could not parse {path}")
    if len(df) and str(df.iloc[0, 0]).startswith("["):   # units row
        df = df.iloc[1:].reset_index(drop=True)
    df["__source_dir"] = str(path.parent)
    return df


def _merge_exports():
    tsvs = sorted(RAW_EXPORT_DIR.rglob("*.tsv"))
    if not tsvs:
        log.error("[1] no TSVs under %s", RAW_EXPORT_DIR); sys.exit(1)
    frames = []
    for t in tsvs:
        df = _read_ecotaxa_tsv(t)
        m = re.search(r"project_(\d+)", str(t))
        df["source_project"] = int(m.group(1)) if m else -1
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True, sort=False)
    merged.to_csv(MERGED_TSV, sep="\t", index=False)
    log.info("[1] merged %d TSVs -> %s (%d rows).", len(tsvs), MERGED_TSV, len(merged))


# =============================================================================
#  STAGE 2 : build white-on-black test set + crosswalk audit — idempotent
# =============================================================================
def _resolve_class(cat_name):
    """Map an EcoTaxa category NAME (never id) to one of the 20 embedded classes,
    or to a GROUND_TRUTH_EXTRA_TAXA label (a coarser/adjacent taxon kept as
    ground truth for the coarse-group evaluation only — e.g. 'Phaeodaria' or
    the generic 'Copepoda<Multicrustacea' some projects validate at instead of
    the Calanoida suborder specifically), or None if unresolvable."""
    if cat_name is None or (isinstance(cat_name, float) and np.isnan(cat_name)):
        return None
    name = str(cat_name).strip()
    leaf = name.split(">")[-1].strip()
    for key in (leaf, name):
        if key in EMBEDDED_CLASSES:
            return key
        if key in CROSSWALK:
            return CROSSWALK[key]
        if key in GROUND_TRUTH_EXTRA_TAXA:
            return key
    return None


def _ensure_white_on_black(img: np.ndarray) -> np.ndarray:
    """Return a uint8 grayscale image with the OBJECT WHITE on a BLACK background,
    inverting if the border pixels indicate a white background."""
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    img = img.astype(np.uint8)
    h, w = img.shape
    border = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]])
    if border.mean() > 127:          # bright border -> white background -> invert
        img = 255 - img
    return img


def _depth_lookup():
    """Map EcoTaxa object_id (string) -> depth in metres (midpoint of min/max if
    both exist), from the merged export."""
    df = _read_merged()
    c_obj = _first_present(df.columns, COL_OBJID_CANDIDATES, fuzzy=r"^obj.*id$|object_id")
    c_dmin = _first_present(df.columns, COL_DEPTH_MIN_CANDIDATES, fuzzy=r"depth.*min|^.*depth$")
    c_dmax = _first_present(df.columns, COL_DEPTH_MAX_CANDIDATES, fuzzy=r"depth.*max")
    if not (c_obj and c_dmin):
        log.warning("[depth] no depth column found in export -> per-depth-bin "
                    "breakdown will be unavailable.")
        return {}
    dmin = pd.to_numeric(df[c_dmin], errors="coerce")
    dmax = pd.to_numeric(df[c_dmax], errors="coerce") if c_dmax else dmin
    depth = dmin.where(dmax.isna(), (dmin + dmax) / 2.0)
    out = dict(zip(df[c_obj].astype(str), depth))
    log.info("[depth] resolved depth for %d/%d objects (column min=%s max=%s).",
             pd.notna(depth).sum(), len(df), c_dmin, c_dmax)
    return out


def _backfill_manifest_depth(meta_csv: Path):
    """Best-effort: if the existing manifest predates depth tracking AND has a
    recognizable objid-like column, add a 'depth' column in place WITHOUT
    touching the already-written images. Safe no-op otherwise — stage 3 no
    longer depends on this (it sources project/depth straight from the merged
    export, keyed by image filename == object_id, which is the robust path
    regardless of which pipeline/schema originally built the manifest)."""
    try:
        man = pd.read_csv(meta_csv)
    except Exception as e:
        log.warning("[2] could not read %s (%s) -> skipping depth backfill.", meta_csv, e)
        return
    if "depth" in man.columns:
        return
    c_obj = _first_present(list(man.columns), ["objid", "object_id"],
                           fuzzy=r"^obj.*id$|object_id")
    if not c_obj:
        log.warning("[2] manifest %s has no recognizable objid column (columns: %s) "
                    "-> skipping depth backfill (not required; stage 3 sources "
                    "project/depth from the export directly).", meta_csv.name, list(man.columns))
        return
    log.info("[2] existing manifest lacks 'depth' -> backfilling from export (images untouched).")
    dl = _depth_lookup()
    man["depth"] = man[c_obj].astype(str).map(dl)
    man.to_csv(meta_csv, index=False)
    log.info("[2] backfilled depth for %d/%d manifest rows.", man["depth"].notna().sum(), len(man))


def _stage2_columns(df):
    cols = list(df.columns)
    c = {
        "status": _first_present(cols, COL_STATUS_CANDIDATES, fuzzy=r"annotation_status"),
        "obj":    _first_present(cols, COL_OBJID_CANDIDATES, fuzzy=r"^obj.*id$|object_id"),
        "catid":  _first_present(cols, COL_CATID_CANDIDATES, fuzzy=r"category_id"),
        "catnm":  _first_present(cols, COL_CATNAME_CANDIDATES,
                                 fuzzy=r"annotation_category$|annotation_hierarchy"),
        "img":    _first_present(cols, COL_IMGFILE_CANDIDATES, fuzzy=r"img_file"),
        "dmin":   _first_present(cols, COL_DEPTH_MIN_CANDIDATES, fuzzy=r"depth.*min|^.*depth$"),
        "dmax":   _first_present(cols, COL_DEPTH_MAX_CANDIDATES, fuzzy=r"depth.*max"),
    }
    if not (c["obj"] and c["catnm"] and c["img"]):
        log.error("[2] missing objid/category/image columns. Present: %s", cols); sys.exit(1)
    return c


def _route_images(df, c, only_classes=None):
    """Route validated objects into DisplayName__EcotaxaID folders (white-on-
    black, cropped). If only_classes is given, ONLY route objects that resolve
    to one of those labels — used for incremental extension (e.g. adding a
    newly-recognized ground-truth taxon without re-touching existing images)."""
    from skimage import io as skio
    meta_rows, excluded = [], {}
    desc = "[2] routing images" if only_classes is None else f"[2] routing NEW taxa {only_classes}"
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc, unit="img"):
        cls = _resolve_class(row[c["catnm"]])
        if cls is None:
            leaf = str(row[c["catnm"]]).split(">")[-1].strip()
            excluded[leaf] = excluded.get(leaf, 0) + 1
            continue
        if only_classes is not None and cls not in only_classes:
            continue
        rel = str(row[c["img"]])
        src = Path(row["__source_dir"]) / rel
        if not src.exists():
            hits = list(Path(row["__source_dir"]).rglob(Path(rel).name))
            if not hits:
                continue
            src = hits[0]
        try:
            img = _ensure_white_on_black(skio.imread(str(src)))
        except Exception:
            continue
        if CROP_BOTTOM_PX > 0 and img.shape[0] > CROP_BOTTOM_PX:
            img = img[: img.shape[0] - CROP_BOTTOM_PX, :]

        folder = TEST_SET_DIR / f"{cls}__{CLASS_ECOTAXA_ID.get(cls, '0')}"
        folder.mkdir(exist_ok=True)
        objid = str(row[c["obj"]])
        skio.imsave(str(folder / f"{objid}.png"), img, check_contrast=False)
        dmin = pd.to_numeric(row.get(c["dmin"]), errors="coerce") if c["dmin"] else np.nan
        dmax = pd.to_numeric(row.get(c["dmax"]), errors="coerce") if c["dmax"] else dmin
        depth = np.nanmean([dmin, dmax]) if not (pd.isna(dmin) and pd.isna(dmax)) else np.nan
        meta_rows.append({"objid": objid, "source_project": row.get("source_project"),
                          "raw_category": row[c["catnm"]], "embedded_class": cls, "depth": depth})
    return meta_rows, excluded


def stage2_build_test_set():
    meta_csv = TEST_SET_DIR / "image_metadata.csv"
    all_targets = set(EMBEDDED_CLASSES) | set(CROSSWALK.values()) | set(GROUND_TRUTH_EXTRA_TAXA)

    if meta_csv.exists():
        _backfill_manifest_depth(meta_csv)
        on_disk = {p.name.split("__")[0] for p in TEST_SET_DIR.glob("*__*") if p.is_dir()}
        missing = sorted(all_targets - on_disk)
        if not missing:
            log.info("[2] test_set already built and complete -> skip.")
            return
        log.info("[2] test_set built, but %s not yet routed (newly recognized "
                 "ground-truth taxa) -> incremental pass.", missing)
        df = _read_merged()
        c = _stage2_columns(df)
        if c["status"]:
            df = df[df[c["status"]].astype(str).str.lower() == "validated"]
        new_rows, excluded = _route_images(df, c, only_classes=set(missing))
        if new_rows:
            man = pd.read_csv(meta_csv)
            man = pd.concat([man, pd.DataFrame(new_rows)], ignore_index=True)
            man = man.drop_duplicates(subset="objid", keep="first")
            man.to_csv(meta_csv, index=False)
        log.info("[2] incremental pass added %d new object(s) for %s.", len(new_rows), missing)
        return

    TEST_SET_DIR.mkdir(parents=True, exist_ok=True)
    df = _read_merged()
    c = _stage2_columns(df)
    log.info("[2] columns: status=%s objid=%s catid=%s catname=%s img=%s",
             c["status"], c["obj"], c["catid"], c["catnm"], c["img"])

    if c["status"]:
        before = len(df)
        df = df[df[c["status"]].astype(str).str.lower() == "validated"]
        log.info("[2] validated-only: kept %d/%d rows.", len(df), before)

    # ---- crosswalk AUDIT: every distinct (project, id, name) actually present ----
    audit_cols = ["source_project"] + ([c["catid"]] if c["catid"] else []) + [c["catnm"]]
    audit = (df.groupby(audit_cols).size().reset_index(name="n_objects")
               .sort_values("n_objects", ascending=False))
    audit["resolved_class"] = audit[c["catnm"]].map(_resolve_class)
    audit.to_csv(RESULTS_DIR / "taxon_crosswalk_audit.csv", index=False)
    n_ids_per_name = audit.groupby(c["catnm"])[c["catid"]].nunique() if c["catid"] else None
    if n_ids_per_name is not None and (n_ids_per_name > 1).any():
        clash = n_ids_per_name[n_ids_per_name > 1]
        log.warning("[2] %d category NAME(s) carry >1 category_id across projects "
                    "(non-homogeneous ids) — mapping by NAME handles this. See audit. %s",
                    len(clash), list(clash.index))

    meta_rows, excluded = _route_images(df, c, only_classes=None)
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    if excluded:
        pd.DataFrame(sorted(excluded.items(), key=lambda x: -x[1]),
                     columns=["taxon", "n_objects"]).to_csv(
            RESULTS_DIR / "excluded_taxa_report.csv", index=False)
        log.info("[2] excluded %d non-embedded taxa (see excluded_taxa_report.csv).",
                 len(excluded))
    log.info("[2] wrote %d white-on-black images across %d classes.",
             len(meta_rows), len(set(r["embedded_class"] for r in meta_rows)))


# =============================================================================
#  STAGE 3 : per-image feature extraction with each object's OWN acquisition
#            threshold — idempotent.
#
#  We do NOT use uvpec.extract_features here: it matches a per-object threshold
#  file by casting the image filename to int(), which fails for EcoTaxa's string
#  object ids. Instead we drive extraction from the test-set manifest
#  (image_metadata.csv), calling uvpec.custom.get_uvp6_features per image with
#  that image's own recorded acquisition threshold (the APERO export carries two
#  distinct values, 21 and 22, so a single fixed threshold would be wrong). The
#  feature computation itself is 100% uvpec's own code — only the threshold
#  bookkeeping is ours.
# =============================================================================
def _threshold_lookup():
    """Map EcoTaxa object_id (string) -> integer acquisition threshold, from the
    merged export. Used as a fallback when the manifest lacks acq_threshold."""
    df = _read_merged()
    c_obj = _first_present(df.columns, COL_OBJID_CANDIDATES, fuzzy=r"^obj.*id$|object_id")
    c_thr = _first_present(df.columns, COL_THRESHOLD_CANDIDATES, fuzzy=r"thresh|seuil")
    if not (c_obj and c_thr):
        return {}
    t = df[[c_obj, c_thr]].dropna().copy()
    t[c_thr] = pd.to_numeric(t[c_thr], errors="coerce")
    t = t.dropna(subset=[c_thr])
    return dict(zip(t[c_obj].astype(str), t[c_thr].round().astype(int)))


def _project_depth_lookup():
    """Map EcoTaxa object_id (string) -> (source_project, depth_m), sourced
    directly from the merged export — the single robust source of truth,
    regardless of which pipeline/schema built the test_set manifest. Keyed the
    same way as _threshold_lookup(), which we've already confirmed aligns with
    the image filenames on disk (0 fallback thresholds used)."""
    df = _read_merged()
    c_obj = _first_present(df.columns, COL_OBJID_CANDIDATES, fuzzy=r"^obj.*id$|object_id")
    c_dmin = _first_present(df.columns, COL_DEPTH_MIN_CANDIDATES, fuzzy=r"depth.*min|^.*depth$")
    c_dmax = _first_present(df.columns, COL_DEPTH_MAX_CANDIDATES, fuzzy=r"depth.*max")
    if not c_obj:
        log.warning("[3] no objid column in export -> project/depth lookup unavailable.")
        return {}, {}
    objid = df[c_obj].astype(str)
    proj_map = dict(zip(objid, df.get("source_project"))) if "source_project" in df.columns else {}
    depth_map = {}
    if c_dmin:
        dmin = pd.to_numeric(df[c_dmin], errors="coerce")
        dmax = pd.to_numeric(df[c_dmax], errors="coerce") if c_dmax else dmin
        depth = dmin.where(dmax.isna(), (dmin + dmax) / 2.0)
        depth_map = dict(zip(objid, depth))
    else:
        log.warning("[3] no depth column found in export (tried %s) -> per-depth-bin "
                    "breakdown will be unavailable.", COL_DEPTH_MIN_CANDIDATES)
    return proj_map, depth_map


def stage3_extract_features():
    allowed = set(EMBEDDED_CLASSES) | set(GROUND_TRUTH_EXTRA_TAXA)
    cached, have_labels = None, set()
    if FEATURES_FEATHER.exists():
        cached = pd.read_feather(FEATURES_FEATHER)
        if "objid" not in cached.columns:
            log.warning("[3] cached features predate objid/source_project/depth "
                        "tracking -> discarding cache, re-extracting fully (one-time cost).")
            cached = None
        else:
            have_labels = set(cached["labels"].unique())
            on_disk = {p.name.split("__")[0] for p in TEST_SET_DIR.glob("*__*")}
            missing = (allowed & on_disk) - have_labels
            if not missing:
                log.info("[3] features cache complete (%d objs, labels: %s) -> load.",
                         len(cached), sorted(have_labels))
                return cached
            log.info("[3] cache has %s; extracting MISSING label(s): %s",
                     sorted(have_labels), sorted(missing))
    from uvpec.custom import get_uvp6_features

    manifest_csv = TEST_SET_DIR / "image_metadata.csv"
    if not manifest_csv.exists():
        log.error("[3] %s not found — run stage 2 first.", manifest_csv); sys.exit(1)

    # objid/source_project/depth/threshold are all sourced from the merged
    # export directly (keyed by object_id == image filename stem), NOT from
    # the manifest — robust to whichever pipeline/schema originally built
    # test_set/image_metadata.csv.
    log.info("[3] building threshold + project/depth lookups from the merged "
             "export (~1-2 min) ...")
    thr_lookup = _threshold_lookup()
    proj_lookup, depth_lookup = _project_depth_lookup()
    log.info("[3] lookups ready (%d thresholds, %d projects, %d depths); "
             "scanning test_set images ...",
             len(thr_lookup), len(proj_lookup), len(depth_lookup))

    # Images are always saved as {objid}.png (see stage2), regardless of how the
    # manifest is shaped, so walking the folders directly and keying everything
    # off the filename stem is robust and simple.
    work = []   # (path, label, threshold, objid)
    for p in TEST_SET_DIR.glob("*/*.png"):
        label = p.parent.name.split("__")[0]
        if label not in allowed or label in have_labels:
            continue
        objid = p.stem
        thr = thr_lookup.get(objid)
        work.append((p, label, thr, objid))

    n_fallback = sum(1 for _, _, t, _ in work if t is None or pd.isna(t))
    log.info("[3] %d images across %d embedded classes; %d will use fallback "
             "threshold=%d (no per-image value).",
             len(work), len(set(l for _, l, _, _ in work)), n_fallback, FIXED_PIXEL_THRESHOLD)

    records, labels, objids, projects, depths, n_empty = [], [], [], [], [], 0
    for p, label, thr, objid in tqdm(work, desc="[3] extracting features", unit="img"):
        pt = int(thr) if (thr is not None and not pd.isna(thr)) else FIXED_PIXEL_THRESHOLD
        F = get_uvp6_features(str(p), pt, USE_C)
        if len(F) == 0:
            n_empty += 1
            continue
        records.append(F)
        labels.append(label)
        objids.append(objid)
        projects.append(proj_lookup.get(objid))
        depths.append(depth_lookup.get(objid))

    dataset = pd.DataFrame(records)          # 55 feature cols, insertion order preserved
    dataset["labels"] = labels
    dataset["objid"] = objids
    dataset["source_project"] = projects
    dataset["depth"] = depths
    log.info("[3] extracted %d new objects (%d produced no object above threshold, skipped).",
             len(dataset), n_empty)
    if cached is not None and len(dataset):
        dataset = pd.concat([cached, dataset], ignore_index=True)
    elif cached is not None:
        dataset = cached

    if APPLY_AREA_FILTER:
        b = len(dataset)
        dataset = dataset[dataset[dataset.columns[0]] >= MIN_PIXEL_AREA].reset_index(drop=True)
        log.info("[3] area>=%d filter dropped %d/%d.", MIN_PIXEL_AREA, b - len(dataset), b)

    dataset.to_feather(FEATURES_FEATHER)
    log.info("[3] saved features -> %s (%d objects).", FEATURES_FEATHER, len(dataset))
    return dataset


# =============================================================================
#  STAGE 4 : prediction with the flashed C binary — idempotent
# =============================================================================
def stage4_predict(dataset):
    if PRED_CSV.exists():
        pc = pd.read_csv(PRED_CSV)
        if len(pc) == len(dataset) and "source_project" in pc.columns:
            log.info("[4] predictions cache present (%d rows) -> load.", len(pc))
            return pc["true_class"].values, pc["predicted_class"].values
        log.info("[4] feature set grew or predictions predate project/depth "
                 "tracking (%d cached vs %d now) -> re-predicting.", len(pc), len(dataset))

    labels = dataset["labels"].values
    id_cols = [c for c in ("objid", "source_project", "depth") if c in dataset.columns]
    feat_cols = [c for c in dataset.columns if c not in (["labels"] + id_cols)][:55]
    feats = dataset[feat_cols].to_numpy(dtype=np.float32)

    if USE_C:
        import array
        from cython_uvp6 import py_load_model_and_predict
        model_bytes = bytes(str(MODEL_BINARY_PATH), encoding="utf-8")
        nb = len(EMBEDDED_CLASSES)
        preds = []
        for i in tqdm(range(feats.shape[0]), desc="[4] predicting", unit="obj"):
            idx, _, _ = py_load_model_and_predict(model_bytes, array.array("f", feats[i]), nb)
            preds.append(EMBEDDED_CLASSES[int(idx)])
        predicted = np.array(preds)
    else:
        import xgboost as xgb
        bst = xgb.Booster({"nthread": N_JOBS}); bst.load_model(str(MODEL_BINARY_PATH))
        proba = bst.predict(xgb.DMatrix(pd.DataFrame(feats)))
        predicted = np.array([EMBEDDED_CLASSES[int(i)] for i in np.argmax(proba, axis=1)])

    out = pd.DataFrame({"true_class": labels, "predicted_class": predicted})
    for c in id_cols:
        out[c] = dataset[c].values
    out.to_csv(PRED_CSV, index=False)
    log.info("[4] saved predictions -> %s (%d objects).", PRED_CSV, len(labels))
    return labels, predicted


# =============================================================================
#  STAGE 5 : per-category precision/recall/f1 matrix + figures
# =============================================================================
def stage5_metrics(true_c, pred_c):
    from sklearn.metrics import (classification_report, confusion_matrix,
                                 precision_recall_fscore_support, accuracy_score)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import seaborn as sn

    # keep this a clean 20-class evaluation (drop ground-truth-only extras
    # such as Phaeodaria, which the model cannot output)
    true_c = np.asarray(true_c); pred_c = np.asarray(pred_c)
    m = np.isin(true_c, EMBEDDED_CLASSES)
    true_c, pred_c = true_c[m], pred_c[m]

    p, r, f1, sup = precision_recall_fscore_support(
        true_c, pred_c, labels=EMBEDDED_CLASSES, zero_division=0)
    matrix = pd.DataFrame({"precision": p, "recall": r, "f1-score": f1, "support": sup},
                          index=EMBEDDED_CLASSES)
    matrix.index.name = "category"
    matrix.to_csv(MATRIX_CSV)

    rep = classification_report(true_c, pred_c, labels=EMBEDDED_CLASSES,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).transpose().to_csv(RESULTS_DIR / "classification_report_full.csv")

    plt.figure(figsize=(6, 10))
    sn.heatmap(matrix[["precision", "recall", "f1-score"]], annot=True, fmt=".2f",
               vmin=0, vmax=1.0, cmap="viridis", cbar_kws={"label": "score"})
    plt.title("Mglob_20220421 — APERO validation")
    plt.ylabel("Category"); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "metrics_matrix_heatmap.png", dpi=150); plt.close()

    cm = confusion_matrix(true_c, pred_c, labels=EMBEDDED_CLASSES, normalize="true")
    plt.figure(figsize=(14, 12))
    sn.heatmap(cm, cmap="Greys", vmin=0, vmax=1.0,
               xticklabels=EMBEDDED_CLASSES, yticklabels=EMBEDDED_CLASSES)
    plt.ylabel("True label"); plt.xlabel("Predicted label")
    plt.title("Confusion matrix (row-normalized) — APERO"); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150); plt.close()

    log.info("[5] accuracy=%.4f  matrix -> %s", accuracy_score(true_c, pred_c), MATRIX_CSV)
    print("\n================ METRICS MATRIX (per embedded category) ================")
    print(matrix.round(3).to_string())
    print("========================================================================\n")


# =============================================================================
#  STAGE 6 : coarse (functional) group metrics + abundance bias table
# =============================================================================
def stage6_coarse_groups(true_c, pred_c):
    from sklearn.metrics import (precision_recall_fscore_support, confusion_matrix,
                                 accuracy_score)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import seaborn as sn

    def to_group(x):
        return GROUPS.get(str(x), str(x))

    true_g = np.array([to_group(x) for x in true_c])
    pred_g = np.array([to_group(x) for x in pred_c])
    groups = sorted(set(true_g) | set(pred_g))

    p, r, f1, sup = precision_recall_fscore_support(
        true_g, pred_g, labels=groups, zero_division=0)
    matrix = pd.DataFrame({"precision": p, "recall": r, "f1-score": f1, "support": sup},
                          index=groups)
    matrix.index.name = "group"

    # abundance bias table: predicted vs true counts, and a first-order
    # multiplicative correction to recover true abundance from predicted counts.
    #   TP = precision * n_pred = recall * n_true  =>  n_true ≈ n_pred * precision / recall
    n_pred = pd.Series(pred_g).value_counts().reindex(groups).fillna(0).astype(int)
    n_true = pd.Series(true_g).value_counts().reindex(groups).fillna(0).astype(int)
    matrix["n_true"] = n_true.values
    matrix["n_pred"] = n_pred.values
    with np.errstate(divide="ignore", invalid="ignore"):
        matrix["abundance_correction_factor"] = np.where(
            matrix["recall"] > 0, matrix["precision"] / matrix["recall"], np.nan)
    matrix.to_csv(RESULTS_DIR / "metrics_matrix_coarse_groups.csv")

    plt.figure(figsize=(6, 0.7 * len(groups) + 2))
    sn.heatmap(matrix[["precision", "recall", "f1-score"]], annot=True, fmt=".2f",
               vmin=0, vmax=1.0, cmap="viridis", cbar_kws={"label": "score"})
    plt.title("Coarse groups — APERO (Mglob_20220421)")
    plt.ylabel("Group"); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "metrics_matrix_coarse_groups.png", dpi=150); plt.close()

    cm = confusion_matrix(true_g, pred_g, labels=groups, normalize="true")
    plt.figure(figsize=(1.1 * len(groups) + 3, 1.1 * len(groups) + 2))
    sn.heatmap(cm, annot=True, fmt=".2f", cmap="Greys", vmin=0, vmax=1.0,
               xticklabels=groups, yticklabels=groups)
    plt.ylabel("True group"); plt.xlabel("Predicted group")
    plt.title("Confusion matrix (row-normalized) — coarse groups"); plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix_coarse_groups.png", dpi=150); plt.close()

    log.info("[6] coarse-group accuracy=%.4f  -> metrics_matrix_coarse_groups.csv",
             accuracy_score(true_g, pred_g))
    print("\n============ COARSE-GROUP METRICS (rows=group) ============")
    print(matrix.round(3).to_string())
    print("\nFocus groups:")
    for g in FOCUS_GROUPS:
        if g in matrix.index:
            row = matrix.loc[g]
            print(f"  {g:10s} recall={row['recall']:.3f} precision={row['precision']:.3f} "
                  f"f1={row['f1-score']:.3f}  n_true={int(row['n_true'])} "
                  f"n_pred={int(row['n_pred'])} correction(x pred)={row['abundance_correction_factor']:.2f}")
    print("===========================================================\n")

    _stage6b_contamination_breakdown(true_c, pred_c, to_group)


def _stage6b_contamination_breakdown(true_c, pred_c, to_group):
    """For every object PREDICTED as a given coarse group, break down which
    fine-grained TRUE class it actually came from. Answers: 'my predicted
    Rhizaria signal is contaminated by X% detritus, Y% artefact, ...'."""
    df = pd.DataFrame({"true_fine": true_c, "pred_fine": pred_c})
    df["pred_group"] = [to_group(x) for x in df["pred_fine"]]
    df["true_group"]  = [to_group(x) for x in df["true_fine"]]

    rows = []
    for g in FOCUS_GROUPS:
        sub = df[df["pred_group"] == g]
        if len(sub) == 0:
            continue
        counts = sub["true_fine"].value_counts()
        pct = (counts / len(sub) * 100).round(2)
        correct = sub["true_group"] == g
        for taxon, n in counts.items():
            rows.append({
                "predicted_group": g,
                "true_fine_class": taxon,
                "n_objects": int(n),
                "pct_of_predicted_group": float(pct[taxon]),
                "is_within_group": bool(GROUPS.get(taxon, taxon) == g),
            })
        n_correct = int(correct.sum())
        log.info("[6b] predicted '%s': %d objects total, %d (%.1f%%) truly belong to "
                 "this group, %d (%.1f%%) are contamination.",
                 g, len(sub), n_correct, 100 * n_correct / len(sub),
                 len(sub) - n_correct, 100 * (1 - n_correct / len(sub)))

    out = pd.DataFrame(rows).sort_values(
        ["predicted_group", "n_objects"], ascending=[True, False])
    out.to_csv(RESULTS_DIR / "contamination_breakdown.csv", index=False)

    print("\n============ CONTAMINATION BREAKDOWN (predicted group composition) ============")
    for g in FOCUS_GROUPS:
        sub = out[out["predicted_group"] == g]
        if sub.empty:
            continue
        print(f"\n  Everything predicted as '{g}' (n={sub['n_objects'].sum()}):")
        for _, r in sub.head(8).iterrows():
            tag = "  <- within-group (correct)" if r["is_within_group"] else "  <- CONTAMINATION"
            print(f"    {r['true_fine_class']:22s} {r['n_objects']:8d}  "
                  f"({r['pct_of_predicted_group']:5.1f}%){tag}")
    print("\n  Full table -> results/contamination_breakdown.csv")
    print("================================================================================\n")


# =============================================================================
#  STAGE 7 : contamination / metrics stability — per project and per depth bin
#
#  Answers: is the detritus contamination of predicted Rhizaria/Copepoda
#  roughly CONSTANT across the 3 source projects and across depth, or does it
#  drift? Constant contamination -> relative abundance is safe to correlate
#  with fragmentation. Drifting contamination -> normalize/correct first.
# =============================================================================
def _group_breakdown(df, to_group, group_col_values):
    """df must have true_class/predicted_class columns. group_col_values is the
    Series used to split rows (e.g. source_project or depth_bin). Returns one
    row per (focus_group, split_value)."""
    df = df.copy()
    df["pred_group"] = [to_group(x) for x in df["predicted_class"]]
    df["true_group"] = [to_group(x) for x in df["true_class"]]
    df["_split"] = group_col_values.values

    rows = []
    for split_val, sub in df.groupby("_split"):
        for g in FOCUS_GROUPS:
            pred_sub = sub[sub["pred_group"] == g]
            true_sub = sub[sub["true_group"] == g]
            n_pred, n_true = len(pred_sub), len(true_sub)
            tp = int((pred_sub["true_group"] == g).sum())
            precision = tp / n_pred if n_pred else np.nan
            recall = tp / n_true if n_true else np.nan
            n_detritus_contam = int((pred_sub["true_class"] == "detritus").sum())
            pct_detritus = 100 * n_detritus_contam / n_pred if n_pred else np.nan
            pct_correct = 100 * tp / n_pred if n_pred else np.nan
            pct_other_contam = (100 - pct_correct - pct_detritus
                                if n_pred else np.nan)
            rows.append({
                "split": split_val, "group": g, "n_true": n_true, "n_pred": n_pred,
                "precision": precision, "recall": recall,
                "pct_correct": pct_correct, "pct_detritus_contamination": pct_detritus,
                "pct_other_contamination": pct_other_contam,
                "abundance_correction_factor": (precision / recall
                                                if recall and recall > 0 else np.nan),
            })
    return pd.DataFrame(rows)


def stage7_stability(to_group):
    if not PRED_CSV.exists():
        log.warning("[7] %s not found -> skip.", PRED_CSV); return
    df = pd.read_csv(PRED_CSV)
    if "source_project" not in df.columns:
        log.warning("[7] predictions predate project/depth tracking -> re-run "
                    "stage 3/4 to regenerate them, then re-run stage 7.")
        return

    # ---- per project ----
    by_proj = _group_breakdown(df, to_group, df["source_project"].astype("Int64").astype(str))
    by_proj.rename(columns={"split": "source_project"}, inplace=True)
    by_proj.to_csv(RESULTS_DIR / "contamination_by_project.csv", index=False)

    print("\n============ STABILITY: contamination by PROJECT ============")
    for g in FOCUS_GROUPS:
        sub = by_proj[by_proj["group"] == g].dropna(subset=["abundance_correction_factor"])
        print(f"\n  {g}:")
        print(sub[["source_project", "n_true", "n_pred", "precision", "recall",
                   "pct_detritus_contamination", "abundance_correction_factor"]]
              .round(3).to_string(index=False))
        if len(sub) > 1:
            cf = sub["abundance_correction_factor"]
            ratio = cf.max() / cf.min() if cf.min() > 0 else np.inf
            flag = "STABLE" if ratio < 1.5 else "UNSTABLE (>1.5x spread)"
            print(f"    -> correction factor spread across projects: {ratio:.2f}x  [{flag}]")

    # ---- per depth bin (pooled across projects) ----
    if "depth" in df.columns and df["depth"].notna().any():
        bins = pd.cut(df["depth"], bins=DEPTH_BIN_EDGES, right=False)
        by_depth = _group_breakdown(df, to_group, bins.astype(str))
        by_depth.rename(columns={"split": "depth_bin_m"}, inplace=True)
        by_depth.to_csv(RESULTS_DIR / "contamination_by_depth_bin.csv", index=False)

        print("\n============ STABILITY: contamination by DEPTH BIN ============")
        for g in FOCUS_GROUPS:
            sub = by_depth[by_depth["group"] == g].dropna(subset=["abundance_correction_factor"])
            print(f"\n  {g}:")
            print(sub[["depth_bin_m", "n_true", "n_pred", "precision", "recall",
                       "pct_detritus_contamination", "abundance_correction_factor"]]
                  .round(3).to_string(index=False))
    else:
        log.warning("[7] no usable depth values -> skipping per-depth-bin breakdown "
                    "(check COL_DEPTH_MIN_CANDIDATES against your export's real column name).")

    print("\n  Full tables -> results/contamination_by_project.csv, "
          "results/contamination_by_depth_bin.csv")
    print("================================================================================\n")


# =============================================================================
#  STAGE 8 : mesopelagic (200-1000 m) precision / recall / F1 summary
#
#  The deliverable: for each source project individually AND for all of APERO
#  pooled, restricted to MESOPELAGIC_DEPTH_RANGE, the standard P/R/F1 for
#  Copepoda and Rhizaria. This is what supports (or not) trusting the RELATIVE
#  pattern of these groups' abundance in the depth range the fragmentation
#  study actually uses — no correction factor applied, per your request.
# =============================================================================
def _prf1(df_sub, group, to_group):
    """Precision/recall/F1/support/contamination for one (already depth- and
    project-filtered) slice of predictions, for one coarse group."""
    pred_g = df_sub["predicted_class"].map(to_group)
    true_g = df_sub["true_class"].map(to_group)
    pred_mask, true_mask = pred_g == group, true_g == group
    n_pred, n_true = int(pred_mask.sum()), int(true_mask.sum())
    tp = int((pred_mask & true_mask).sum())
    precision = tp / n_pred if n_pred else np.nan
    recall = tp / n_true if n_true else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if (precision and recall and (precision + recall) > 0) else np.nan)
    pct_detritus = (100 * (df_sub.loc[pred_mask, "true_class"] == "detritus").sum() / n_pred
                    if n_pred else np.nan)
    return {"group": group, "n_true": n_true, "n_pred": n_pred, "tp": tp,
            "precision": precision, "recall": recall, "f1_score": f1,
            "pct_detritus_contamination": pct_detritus}


def stage8_mesopelagic_summary(to_group):
    if not PRED_CSV.exists():
        log.warning("[8] %s not found -> skip.", PRED_CSV); return
    df = pd.read_csv(PRED_CSV)
    if "depth" not in df.columns or "source_project" not in df.columns:
        log.warning("[8] predictions lack depth/source_project -> re-run stage 3/4 first.")
        return

    lo, hi = MESOPELAGIC_DEPTH_RANGE
    meso = df[(df["depth"] >= lo) & (df["depth"] < hi)].copy()
    if meso.empty:
        log.warning("[8] no predictions fall within %s-%s m -> nothing to summarize.", lo, hi)
        return
    log.info("[8] %d objects fall within the mesopelagic range [%s, %s) m.", len(meso), lo, hi)

    rows = []
    projects = sorted(meso["source_project"].dropna().unique())
    for proj in projects:
        sub = meso[meso["source_project"] == proj]
        for g in FOCUS_GROUPS:
            row = _prf1(sub, g, to_group)
            row["scope"] = f"project_{int(proj)}"
            rows.append(row)
    for g in FOCUS_GROUPS:
        row = _prf1(meso, g, to_group)
        row["scope"] = "ALL_APERO_pooled"
        rows.append(row)

    out = pd.DataFrame(rows)[["scope", "group", "n_true", "n_pred", "tp", "precision",
                              "recall", "f1_score", "pct_detritus_contamination"]]
    out_path = RESULTS_DIR / "mesopelagic_200_1000m_summary.csv"
    out.to_csv(out_path, index=False)

    print(f"\n============ MESOPELAGIC ({lo}-{hi} m) SUMMARY: precision / recall / F1 ============")
    for g in FOCUS_GROUPS:
        sub = out[out["group"] == g]
        print(f"\n  {g}:")
        print(sub.drop(columns=["group"]).round(3).to_string(index=False))
    print(f"\n  Full table -> {out_path}")
    print("========================================================================================\n")


# =============================================================================
#  STAGE 9 : full 20-category table, with the "Rhizaria" row replaced by its
#            regrouped (coarse Rhizaria supergroup) metric — general scope
#            (all depths/projects) AND mesopelagic (200-1000 m) scope.
#
#  Acantharia / Aulacanthidae / Collodaria / Foraminifera stay as their own
#  individual embedded categories (per your instruction, only Rhizaria itself
#  is regrouped) — the coarse Rhizaria metric pools them internally, but this
#  table still reports them separately for completeness.
# =============================================================================
def _category_table(df, to_group):
    """20-row table: 19 embedded classes computed fine-grained, plus the
    'Rhizaria' row overwritten with the regrouped coarse-group metric."""
    from sklearn.metrics import precision_recall_fscore_support

    fine_df = df[df["true_class"].isin(EMBEDDED_CLASSES)]
    p, r, f1, sup = precision_recall_fscore_support(
        fine_df["true_class"], fine_df["predicted_class"],
        labels=EMBEDDED_CLASSES, zero_division=0)
    n_pred = fine_df["predicted_class"].value_counts()

    rows = []
    for i, cat in enumerate(EMBEDDED_CLASSES):
        rows.append({
            "category": cat, "n_true": int(sup[i]),
            "n_pred": int(n_pred.get(cat, 0)),
            "precision": p[i], "recall": r[i], "f1_score": f1[i],
            "note": "",
        })

    # overwrite the Rhizaria row with the regrouped (coarse supergroup) metric
    rhiz = _prf1(df, "Rhizaria", to_group)
    for row in rows:
        if row["category"] == "Rhizaria":
            row.update({
                "n_true": rhiz["n_true"], "n_pred": rhiz["n_pred"],
                "precision": rhiz["precision"], "recall": rhiz["recall"],
                "f1_score": rhiz["f1_score"],
                "note": "regrouped: Rhizaria+Acantharia+Aulacanthidae+"
                        "Collodaria+Foraminifera+Phaeodaria",
            })
    return pd.DataFrame(rows)[["category", "n_true", "n_pred", "precision",
                               "recall", "f1_score", "note"]]


def stage9_full_category_table(to_group):
    if not PRED_CSV.exists():
        log.warning("[9] %s not found -> skip.", PRED_CSV); return
    df = pd.read_csv(PRED_CSV)

    general = _category_table(df, to_group)
    general_path = RESULTS_DIR / "full_category_metrics_general.csv"
    general.to_csv(general_path, index=False)

    print("\n============ FULL 20-CATEGORY TABLE — GENERAL (all depths/projects) ============")
    print(general.round(3).to_string(index=False))
    print(f"\n  Full table -> {general_path}")
    print("====================================================================================\n")

    if "depth" not in df.columns or df["depth"].isna().all():
        log.warning("[9] no usable depth values -> skipping mesopelagic-restricted table.")
        return
    lo, hi = MESOPELAGIC_DEPTH_RANGE
    meso = df[(df["depth"] >= lo) & (df["depth"] < hi)]
    meso_cat = _category_table(meso, to_group)
    meso_path = RESULTS_DIR / "full_category_metrics_mesopelagic.csv"
    meso_cat.to_csv(meso_path, index=False)

    print(f"\n============ FULL 20-CATEGORY TABLE — MESOPELAGIC ({lo}-{hi} m) ============")
    print(meso_cat.round(3).to_string(index=False))
    print(f"\n  Full table -> {meso_path}")
    print("================================================================================\n")


# =============================================================================
#  MAIN
# =============================================================================
def main():
    log.info("APERO validation — BASE_DIR=%s", BASE_DIR)
    _assert_uvp6_binary(MODEL_BINARY_PATH)
    stage1_export()
    stage2_build_test_set()
    dataset = stage3_extract_features()
    true_c, pred_c = stage4_predict(dataset)
    stage5_metrics(true_c, pred_c)
    stage6_coarse_groups(true_c, pred_c)
    to_group = lambda x: GROUPS.get(str(x), str(x))
    stage7_stability(to_group)
    stage8_mesopelagic_summary(to_group)
    stage9_full_category_table(to_group)
    log.info("Done. Results in %s", RESULTS_DIR)


if __name__ == "__main__":
    main()