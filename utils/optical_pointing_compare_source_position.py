#!/usr/bin/env python3
"""Compare the detected position of a source in FITS images with its expected position.

Directory layout (one "run" = one image/housekeeping pair):
    <data_dir>/<run>/images/**/*.fits   (searched recursively, e.g. images/<camera>/*.fits)
    <data_dir>/<run>/hk/*.ecsv          (ACU position log)
If <data_dir> itself contains images/ and hk/, it is treated as a single run.

Several cameras: the camera of each image is taken from the FITS header INSTRUME, not
from the folder name. Every run is split by camera and each (run, camera) pair is
processed on its own (its own PDF page, results table and summary CSV row). The
camera model is fitted per camera: with --fit-scope global one model for all runs of
the same camera, with --fit-scope run one per (run, camera). --camera selects cameras.
The fixed camera options (--pixel-scale, --rotation, flips, --boresight) apply to all
cameras; --focal-length uses the pixel size and binning of each camera's header.

For every image of a run:
  1. subtract the local background, take the most significant compact peak and fit a
     2D Gaussian + tilted plane -> pixel centroid (x, y).
     Saturated sources (e.g. Jupiter): pixels at or above the saturation level
     (--saturation-level, default 98 % of the integer full scale, 250 for 8 bit) are
     left out, so the Gaussian is fitted to the unsaturated wings, in a fit box enlarged
     to the size of the saturated area. As a model-free cross-check, the centroid of the
     saturated area is recorded (sat_x_pix, sat_y_pix) and compared with the fit.
  2. read the acquisition window [DATE-BEG, DATE-END] from the header. The true
     exposure (~1 ms) happened somewhere inside this window, so the window is
     treated as a time uncertainty.
  3. interpolate the telescope Az/El (from the ECSV log) and compute the source
     Az/El at several times across the window. The source is always the header OBJECT:
     a solar system body known to astropy get_body (e.g. mars), otherwise --radec is
     required.
  4. expected offset of the source from the telescope pointing = gnomonic (tangent
     plane) projection of the source about the actual telescope Az/El, in arcsec
     (xi ~ dAz cos El, eta ~ dEl); its spread over the window is its error bar.
     The commanded offsets AZ_OFF/EL_OFF are already in the actual Az/El.
     A wrong azimuth zero (logged - true Az) is corrected with --az-zero or fitted
     together with the camera model (--fit-az-zero). It differs from a camera that points
     off axis because its offset on the sky scales with cos El.
  5. convert the measured pixel centroid to an offset with a simple camera model
     (plate scale, rotation, flips, boresight pixel) or fit that model (--fit-plate).

Output: one PDF with one page per (run, camera), plus a results table (ECSV) per
(run, camera), named <run>_<camera>_source_positions.ecsv.
With one camera model for all runs (--fit-scope global), a page after the runs of each
camera shows the residuals of all its runs together.
<name>_summary.csv lists the fit results and the mean/std values of each page, one row per
(run, camera);
<name>_summary_columns.csv describes its columns.
The right column of the page shows the detected pixel positions and the expected target
Az/El as they are, without any camera model.
The command line of every call is appended to a log file (--logfname).

Control-system check (camera independent): AZ_OFF / EL_OFF [deg] are added to the
source Az/El (plain coordinate addition, no cos El) when commanding, so
    commanded - (ephemeris + offset)   tests our time/ephemeris vs the control system
    actual - commanded                 is the tracking error.

Pixel convention: 0-based numpy indices, x = column, y = row.

Example:
    python optical_pointing_compare_source_position.py data --focal-length 500 --out-dir results
"""

import argparse
import csv
import glob
import logging
import os
import re
import shlex
import sys
import time
import traceback
from dataclasses import dataclass, field

import astropy.units as u
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.coordinates import (AltAz, SkyCoord, get_body,  # noqa: E402
                                 solar_system_ephemeris)
from astropy.io import fits  # noqa: E402
from astropy.table import Table, vstack  # noqa: E402
from astropy.time import Time  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.ndimage import label as label_regions  # noqa: E402
from scipy.optimize import curve_fit, minimize_scalar  # noqa: E402

# fyst_site.py is in the repository root, also found if the package is not installed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fyst_site import DEFAULT_WEATHER, FYST_LOCATION  # noqa: E402

# =============================================================================
# Constants (site location and default weather: fyst_site.py)
# =============================================================================

# --- Refraction ---
# default: fyst_site.DEFAULT_WEATHER; hk: weather from housekeeping; none: no refraction
REFRACTION_MODES = ("default", "hk", "none")
# [micron] effective wavelength per camera (FITS header INSTRUME); add new cameras here
CAMERA_WAVELENGTH_UM = {
    "ZWO ASI585MM Pro": 0.5,
    "ZWO ASI294MM" : 0.5,
}

# --- Directory layout ---
DEFAULT_RUN_PATTERN = "*"          # run directories inside data_dir
DEFAULT_IMAGE_SUBDIR = "images"
DEFAULT_HK_SUBDIR = "hk"
DEFAULT_FITS_PATTERN = "*.fits"    # searched recursively below the image subdirectory
UNKNOWN_CAMERA = "unknown"         # camera name of images without INSTRUME
CAMERA_SLUG_PATTERN = r"[^A-Za-z0-9]+"  # replaced by "_" in output names
DEFAULT_HK_PATTERN = "*.ecsv"
DEFAULT_OUT_DIR = "source_position_results"
DEFAULT_PDF_NAME = "source_positions.pdf"
SUMMARY_CSV_SUFFIX = "_summary.csv"  # appended to the --pdf name without extension

# --- Summary CSV (one row per run; the fit columns are identical for a global fit) ---
SUMMARY_DESCRIPTION_SUFFIX = "_summary_columns.csv"  # column descriptions of the summary CSV
SUMMARY_QUANTITIES = (             # (results column, CSV name, only detected images, description)
    ("res_xi", "res_dazcosel", True,
     "measured - expected source offset along Az (dAz cos El), detected images"),
    ("res_eta", "res_del", True,
     "measured - expected source offset along El, detected images"),
    ("cmd_model_xi", "cmd_minus_model_dazcosel", False,
     "commanded Az - (ephemeris Az + AZ_OFF), times cos El, all images"),
    ("cmd_model_eta", "cmd_minus_model_del", False,
     "commanded El - (ephemeris El + EL_OFF), all images; about minus the refraction if it "
     "was not applied when commanding"),
    ("tracking_xi", "tracking_dazcosel", False,
     "tracking error: actual - commanded Az, times cos El, all images"),
    ("tracking_eta", "tracking_del", False,
     "tracking error: actual - commanded El, all images"),
)
SUMMARY_COLUMNS = {                # CSV column: description, in the order of the CSV
    "run": "run directory name",
    "camera": "camera model from the FITS header INSTRUME; each run is split by camera",
    "source": "source name from OBJECT in the FITS headers; position from the solar system "
              "ephemeris, or from --radec (then RA/Dec [deg, ICRS] are given after the name)",
    "time_first_image_utc": "UTC of the first image (centre of DATE-BEG..DATE-END)",
    "n_images": "number of images in the run",
    "n_detected": "images with a good Gaussian fit and inside the pointing log",
    "n_saturated": "detected images with a saturated core; their centre is fitted to the "
                   "unsaturated wings (saturated pixels excluded)",
    "sat_minus_fit_x_mean_pix": "mean of (saturated-area centroid - Gaussian fit) in x over "
                                "the saturated detected images (cross-check, ~0 expected)",
    "sat_minus_fit_x_std_pix": "std of the same",
    "sat_minus_fit_y_mean_pix": "mean of (saturated-area centroid - Gaussian fit) in y",
    "sat_minus_fit_y_std_pix": "std of the same",
    "az_off_deg": "AZ_OFF in the FITS headers (distinct values), added to the source Az "
                  "without cos El when commanding",
    "el_off_deg": "EL_OFF in the FITS headers (distinct values), added to the source El",
    "mean_tel_az_deg": "mean logged telescope Az at the image times (azimuth zero not corrected)",
    "mean_tel_el_deg": "mean logged telescope El at the image times",
    "refraction": "refraction mode and parameters used for the expected source position",
    "fit_plate": "camera model: none = fixed by options, shift = boresight fitted, similarity = "
                 "scale + rotation + boresight fitted, affine = 6 parameters fitted",
    "fit_scope": "global = one fit for all runs (same fit values in every row), run = one fit "
                 "per run; empty without a fit",
    "n_points_used": "detections used in the fit after outlier rejection",
    "n_points": "detections available for the fit",
    "pixel_spread_pix": "sqrt(std(x)^2 + std(y)^2) of the detections used; a large spread "
                        "constrains scale and rotation better (not a fit quality)",
    "fit_rms_arcsec": "rms distance between measured and expected offsets of the detections used",
    "scale_arcsec_per_pix": "pixel scale of the (binned) image",
    "rotation_deg": "direction of the +x pixel axis on the sky, from +Az towards +El "
                    "(= --rotation; add --flip-y if parity is flipped)",
    "parity": "normal, or flipped = the image is a mirror image of the sky (Az right, El up)",
    "boresight_x_pix": "x pixel (0-based) of the telescope pointing direction, can be outside "
                       "the image",
    "boresight_y_pix": "y pixel (0-based) of the telescope pointing direction, can be outside "
                       "the image",
    "az_zero_deg": "azimuth zero error, logged - true Az (fitted or given)",
    "az_zero_err_deg": "1 sigma error of az_zero_deg from the residual scatter; empty if not "
                       "fitted",
    **{f"{name}_{statistic}_arcsec": f"{statistic} of: {description}"
       for _, name, _, description in SUMMARY_QUANTITIES for statistic in ("mean", "std")},
    "notes": "warnings of the script for this run",
    "error": "reason if the run was skipped",
}

# --- Script log (command line only), as kosma-ocs-translator/utils/compare_data_timing.py ---
DEFAULT_LOGFNAME = f"{os.path.splitext(os.path.basename(__file__))[0]}.log"
LOG_FORMAT_FILE = "%(asctime)s %(levelname)s : %(message)s"
LOG_FORMAT_STREAM = "%(levelname)s : %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# --- FITS header keywords ---
KEY_DATE_BEG = "DATE-BEG"          # [UTC] earliest possible acquisition time
KEY_DATE_END = "DATE-END"          # [UTC] latest possible acquisition time
KEY_DATE_OBS = "DATE-OBS"          # [UTC] fallback if BEG/END are missing
KEY_OBJECT = "OBJECT"              # source name; --radec is needed if it is not a solar system body
KEY_AZ_OFF = "AZ_OFF"              # [deg] added to source Az when commanding (no cos El)
KEY_EL_OFF = "EL_OFF"              # [deg] added to source El when commanding
KEY_WARNING = "WARNING"            # acquisition software's image-quality warning
KEY_PIXEL_SIZE = "XPIXSZ"          # [um] unbinned pixel size (ASI585MM: 2.9 um)
KEY_BINNING = "XBINNING"
KEY_INSTRUMENT = "INSTRUME"        # camera model, see CAMERA_WAVELENGTH_UM

# --- ECSV pointing log ---
COL_TIMESTAMP = "timestamp"        # [s] unix time, UTC
COL_DAY_OF_YEAR = "DayOfYear"      # 1-based day of year
COL_SECONDS_OF_DAY = "SecondsOfDay"  # [s] UTC
DEFAULT_AZ_COLUMN = "Azimuth"      # [deg] alternatives: AzimuthEncoder, AzimuthCommanded
DEFAULT_EL_COLUMN = "Elevation"    # [deg] alternatives: ElevationEncoder, ElevationCommanded
DEFAULT_AZ_CMD_COLUMN = "AzimuthCommanded"    # [deg]
DEFAULT_EL_CMD_COLUMN = "ElevationCommanded"  # [deg]
META_TRUNCATED = "truncated"       # InfluxDB export flag: row limit was hit
UNIX_TIME_MIN_S = 1.0e9            # numeric timestamps above this are unix seconds
UNIX_TIME_MIN_MS = 1.0e12          # ... above this, unix milliseconds
SECONDS_PER_DAY = 86400.0

# --- Source detection / Gaussian fit ---
SMOOTH_SIGMA_PIX = 2.0             # [pix] smoothing before peak search
BACKGROUND_SIGMA_PIX = 15.0        # [pix] smoothing for the local background; must be
                                   # clearly larger than the source, smaller than sky structure
MAX_CANDIDATES = 10                # peaks tried per image, most significant first
MIN_SOURCE_SIGMA_PIX = 0.7         # [pix] narrower fits are hot pixels / cosmic rays
MIN_AMPLITUDE_SNR = 5.0            # fitted amplitude / its fit error
DETECTION_SNR_MIN = 5.0            # peak / robust noise in the smoothed image
FIT_HALF_BOX_PIX = 20              # [pix] half size of the fit cutout
INITIAL_SIGMA_PIX = 3.0            # [pix] initial Gaussian sigma
FIT_MAXFEV = 5000
MAD_TO_SIGMA = 1.4826

# --- Saturated sources (--saturation-level overrides the threshold) ---
SATURATION_THRESHOLD_FRACTION = 0.98  # of the integer full scale (250 of 255): pixels at or
                                      # above are excluded from the fit (non-linear near the top)
MIN_SATURATED_PIXELS = 4           # smaller saturated groups (hot pixels): still excluded from
                                   # the fit, but no saturated-area centroid
SATURATED_BOX_FACTOR = 3.0         # fit half box >= factor x radius of the saturated area
SATURATED_AMPLITUDE_GUESS = 2.0    # initial amplitude = factor x (threshold - background)

# --- Camera model (placeholders: set to your camera!) ---
DEFAULT_PIXEL_SCALE_ARCSEC = 1.0   # [arcsec/pix] of the binned image
DEFAULT_ROTATION_DEG = 0.0         # [deg] rotation of pixel axes w.r.t. (dAz cosEl, dEl)
PLATE_FIT_MODES = ("none", "shift", "similarity", "affine")
MIN_POINTS_PLATE_FIT = {"shift": 1, "similarity": 2, "affine": 3}
N_PARAMS_PLATE_FIT = {"shift": 2, "similarity": 4, "affine": 6}
# azimuth zero = logged - true azimuth [deg]
AZ_ZERO_RANGE_DEG = (-10.0, 10.0)  # search range of --fit-az-zero
AZ_ZERO_GRID_STEP_DEG = 0.1        # coarse search, refined around the best value
AZ_ZERO_CURVATURE_STEP_DEG = 0.05  # finite difference for the error estimate
AZ_ZERO_MAX_ERR_DEG = 0.5          # larger errors: warn that it is not constrained
MIN_PIXEL_SPREAD_PIX = 20.0       # [pix] below: scale/rotation fit is unconstrained
CLIP_NSIGMA = 5.0                  # outlier rejection in the plate fit
CLIP_ITERATIONS = 3
CLIP_FLOOR_ARCSEC = 1.0            # [arcsec] never clip below this residual

# --- Time sampling inside the acquisition window ---
N_TIME_SAMPLES = 11                # odd, so the middle sample is the window centre

# --- Plotting ---
PAGE_SIZE_IN = (16.0, 10.0)        # [inch] landscape, 3 rows x 4 columns
COLOR_TRACK = "0.75"               # line joining consecutive images
TIME_COLORMAP = "cividis"
TIME_MARKER_AREA = 20              # [pt^2]
COLOR_MEASURED = "#1f77b4"
COLOR_EXPECTED = "#d95f02"
COLOR_RESIDUAL = "#444444"
COLOR_SATURATED = "#009E73"        # saturated-area centroid in the cutouts
COLOR_ZERO_LINE = "0.6"
MARKER_SIZE = 4
# runs on the last page: colour changes first, then the marker
RUN_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")
RUN_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
RUN_MARKER_SIZE = 7
CUTOUT_HALF_SIZE_PIX = 40          # [pix] half size of the per-image cutout plots
FIGURE_DPI = 150
ERRORBAR_NOTE = (
    "Time plots: horizontal bars = acquisition window DATE-BEG..DATE-END "
    "(exposure happened somewhere inside).  Vertical bars: measured = Gaussian-fit "
    "centroid error; expected = change of (source - telescope) offset within the window.")

ARCSEC_PER_DEG = 3600.0
ARCSEC_PER_RAD = 206264.806
UM_PER_MM = 1000.0


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class Detection:
    """2D Gaussian fit result in pixel coordinates."""
    ok: bool = False
    x: float = np.nan
    y: float = np.nan
    x_err: float = np.nan
    y_err: float = np.nan
    sigma_x: float = np.nan
    sigma_y: float = np.nan
    amplitude: float = np.nan
    snr: float = np.nan
    fit_half_box: int = 0          # [pix] half size of the fit cutout actually used
    n_saturated: int = 0           # pixels of the saturated area of the source (0: none)
    sat_x: float = np.nan          # centroid of the saturated area (cross-check)
    sat_y: float = np.nan


@dataclass
class SaturationMap:
    """Saturated pixels of one image and their connected areas."""
    threshold: float               # [ADU] pixels >= threshold are saturated
    mask: np.ndarray               # bool, True = saturated
    labels: np.ndarray             # connected-area number per pixel, 0 = not saturated
    sizes: np.ndarray              # pixels per area number


@dataclass
class Refraction:
    """Atmospheric parameters for the AltAz frame. pressure 0 = no refraction."""
    pressure_hpa: float = 0.0
    temperature_c: float = 0.0
    relative_humidity: float = 0.0
    obswl_um: float = 1.0


@dataclass
class RunPaths:
    """Images of one camera in one run + the run's housekeeping (pointing log) files."""
    name: str                      # <run>_<camera slug>, used for output file names
    run: str                       # run directory name
    camera: str                    # FITS header INSTRUME
    image_dir: str
    image_files: list = field(default_factory=list)
    hk_files: list = field(default_factory=list)


@dataclass
class RunData:
    """Pass-1 result of one (run, camera): everything that does not depend on the camera model."""
    name: str
    run: str
    camera: str
    results: Table
    t_ref: Time
    source_label: str
    body: str                      # solar system body, None if the position is from --radec
    notes: list
    header: object
    image_shape: tuple
    tel_az: np.ndarray             # [deg] as logged, (n_images, N_TIME_SAMPLES)
    tel_el: np.ndarray             # [deg] same shape
    src_az: np.ndarray             # [deg] same shape
    src_el: np.ndarray             # [deg] same shape
    files: list
    detections: list
    images: list                   # only filled with --cutouts


@dataclass
class CameraModel:
    """Pixel -> offset transformation and the azimuth zero it belongs to."""
    affine: np.ndarray
    text: str
    az_zero: float                 # [deg] logged - true azimuth
    az_zero_text: str
    values: dict                   # numbers for the summary CSV, see SUMMARY_COLUMNS
    notes: list = field(default_factory=list)


@dataclass
class RunResult:
    """Everything needed to draw one PDF page."""
    name: str
    results: Table = None
    t_ref: Time = None
    source_label: str = ""
    camera_text: str = ""
    notes: list = field(default_factory=list)
    error: str = ""
    fit_values: dict = field(default_factory=dict)
    run: str = ""
    camera: str = ""


# =============================================================================
# Script log
# =============================================================================

def log_script_start(logfname):
    """Log the command line (UTC time stamp) to logfname (appended) and the terminal."""
    logger = logging.getLogger(os.path.splitext(os.path.basename(sys.argv[0]))[0])
    logger.setLevel(logging.INFO)
    file_formatter = logging.Formatter(LOG_FORMAT_FILE, LOG_DATE_FORMAT)
    file_formatter.converter = time.gmtime
    file_handler = logging.FileHandler(os.path.expanduser(logfname))
    file_handler.setFormatter(file_formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter(LOG_FORMAT_STREAM))
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    logger.info(f"script starts : {os.path.basename(sys.argv[0])} {shlex.join(sys.argv[1:])}")
    return logger


# =============================================================================
# Directory layout
# =============================================================================

def camera_slug(camera):
    """Camera name usable in file names, e.g. 'ZWO ASI585MM Pro' -> 'ZWO_ASI585MM_Pro'."""
    return re.sub(CAMERA_SLUG_PATTERN, "_", camera).strip("_") or UNKNOWN_CAMERA


def camera_selected(camera, selections):
    """Whether the camera matches one of --camera (case-insensitive substring); all if None."""
    if not selections:
        return True
    return any(selection.lower() in camera.lower() for selection in selections)


def group_by_camera(paths):
    """{camera (INSTRUME): sorted list of FITS paths}; unreadable files are skipped."""
    groups = {}
    for path in paths:
        try:
            camera = camera_name(read_image_header(path))
        except Exception as error:  # noqa: BLE001 - astropy raises various errors
            print(f"WARNING: {path}: cannot read the header ({error}), skipped")
            continue
        groups.setdefault(camera, []).append(path)
    return {camera: sorted(files) for camera, files in groups.items()}


def find_runs(args):
    """Return a list of RunPaths, one per (run, camera), sorted by camera, then run.

    FITS files are searched recursively below the image subdirectory; the camera is the
    header INSTRUME (camera subfolder names are not reliable). data_dir may itself be a
    single run.
    """
    data_dir = args.data_dir
    if os.path.isdir(os.path.join(data_dir, args.image_subdir)):
        candidates = [data_dir]
    else:
        candidates = sorted(glob.glob(os.path.join(data_dir, args.run_pattern)))
    runs = []
    for run_dir in candidates:
        image_dir = os.path.join(run_dir, args.image_subdir)
        hk_dir = os.path.join(run_dir, args.hk_subdir)
        if not (os.path.isdir(image_dir) and os.path.isdir(hk_dir)):
            continue
        run = os.path.basename(os.path.normpath(run_dir))
        hk_files = sorted(glob.glob(os.path.join(hk_dir, args.hk_pattern)))
        image_files = glob.glob(os.path.join(image_dir, "**", args.fits_pattern),
                                recursive=True)
        if not image_files:
            print(f"WARNING: {run}: no {args.fits_pattern} below {image_dir}, skipped")
            continue
        for camera, files in group_by_camera(image_files).items():
            if not camera_selected(camera, args.camera):
                continue
            print(f"{run}: {len(files)} image(s) of camera '{camera}'")
            runs.append(RunPaths(f"{run}_{camera_slug(camera)}", run, camera, image_dir,
                                 files, hk_files))
    if not runs:
        selection = f" of camera(s) {args.camera}" if args.camera else ""
        sys.exit(f"No run directories with {args.image_subdir}/ (FITS files{selection}) and "
                 f"{args.hk_subdir}/ in {data_dir}")
    return sorted(runs, key=lambda run: (run.camera, run.run))


# =============================================================================
# Image I/O and source detection
# =============================================================================

def find_image_hdu(hdul, path):
    """First HDU with (at least 2D) image data."""
    for hdu in hdul:
        if hdu.is_image and hdu.header.get("NAXIS", 0) >= 2:
            return hdu
    raise ValueError(f"{path}: no image data")


def merged_header(hdul, hdu):
    """Header of the image HDU, completed by the primary header."""
    if hdu is hdul[0]:
        return hdu.header
    header = hdu.header.copy()
    header.update(hdul[0].header)
    return header


def integer_full_scale(header):
    """Largest physical value of integer image data [ADU]; None for float data.

    FITS 8 bit is unsigned; 16/32 bit are signed, unsigned via BZERO (e.g. 32768).
    """
    bitpix = int(header.get("BITPIX", -32))
    if bitpix < 0:
        return None
    raw_max = 255 if bitpix == 8 else 2 ** (bitpix - 1) - 1
    return raw_max * float(header.get("BSCALE", 1.0)) + float(header.get("BZERO", 0.0))


def read_image(path):
    """Return (2D float image, header, integer full scale [ADU] or None)."""
    with fits.open(path) as hdul:
        hdu = find_image_hdu(hdul, path)
        full_scale = integer_full_scale(hdu.header)   # before .data rescales the header
        data = np.asarray(hdu.data, dtype=float)
        header = merged_header(hdul, hdu)
    while data.ndim > 2:   # cube / colour: take the first plane
        data = data[0]
    return data, header, full_scale


def read_image_header(path):
    """Header as read_image returns it, without reading the data."""
    with fits.open(path) as hdul:
        return merged_header(hdul, find_image_hdu(hdul, path))


def saturation_threshold(saturation_level, full_scale):
    """[ADU] --saturation-level, else a fraction of the full scale; None: not checked."""
    if saturation_level is not None:
        return saturation_level
    if full_scale is None:
        return None
    return SATURATION_THRESHOLD_FRACTION * full_scale


def saturation_map(data, threshold):
    """SaturationMap of the image, None if the threshold is unknown or nothing is saturated."""
    if threshold is None:
        return None
    mask = np.isfinite(data) & (data >= threshold)
    if not np.any(mask):
        return None
    labels, _ = label_regions(mask)
    return SaturationMap(threshold, mask, labels, np.bincount(labels.ravel()))


def saturated_area(saturation, ix, iy, half_box):
    """(xs, ys) pixels of the largest saturated area touching the box around (ix, iy).

    None if there is none with at least MIN_SATURATED_PIXELS pixels.
    """
    if saturation is None:
        return None
    box = saturation.labels[max(iy - half_box, 0):iy + half_box + 1,
                            max(ix - half_box, 0):ix + half_box + 1]
    numbers = np.unique(box[box > 0])
    if numbers.size == 0:
        return None
    best = numbers[np.argmax(saturation.sizes[numbers])]
    if saturation.sizes[best] < MIN_SATURATED_PIXELS:
        return None
    ys, xs = np.nonzero(saturation.labels == best)
    return xs, ys


def camera_name(header):
    """Camera model from INSTRUME, UNKNOWN_CAMERA if missing."""
    return str(header.get(KEY_INSTRUMENT, "")).strip() or UNKNOWN_CAMERA


def read_time_window(header):
    """Return (t_beg, t_end) as astropy Time (UTC)."""
    beg = header.get(KEY_DATE_BEG, header.get(KEY_DATE_OBS))
    end = header.get(KEY_DATE_END, beg)
    if beg is None:
        raise KeyError(f"neither {KEY_DATE_BEG} nor {KEY_DATE_OBS} in header")
    return Time(beg, scale="utc"), Time(end, scale="utc")


def read_header_info(header):
    """Header values that are recorded alongside the fit results."""
    return {
        "object": str(header.get(KEY_OBJECT, "")).strip(),
        "az_off": float(header.get(KEY_AZ_OFF, np.nan)),
        "el_off": float(header.get(KEY_EL_OFF, np.nan)),
        "warning": str(header.get(KEY_WARNING, "")).strip(),
    }


def pixel_scale_from_focal_length(header, focal_length_mm):
    """[arcsec/pix] from header pixel size x binning and the focal length."""
    pixel_size_um = float(header[KEY_PIXEL_SIZE]) * int(header.get(KEY_BINNING, 1))
    return ARCSEC_PER_RAD * pixel_size_um / (focal_length_mm * UM_PER_MM)


def robust_std(values):
    values = values[np.isfinite(values)]
    return MAD_TO_SIGMA * np.median(np.abs(values - np.median(values)))


def gaussian_2d(coords, amplitude, x0, y0, sigma_x, sigma_y, theta, offset, slope_x, slope_y):
    """Elliptical 2D Gaussian + tilted plane; coords = (x, y) 1D arrays."""
    x, y = coords
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    xr = cos_t * (x - x0) + sin_t * (y - y0)
    yr = -sin_t * (x - x0) + cos_t * (y - y0)
    return (offset + slope_x * (x - x0) + slope_y * (y - y0)
            + amplitude * np.exp(-0.5 * ((xr / sigma_x) ** 2 + (yr / sigma_y) ** 2)))


def subtract_local_background(data, smooth_sigma, background_sigma):
    """Difference of two Gaussian smoothings: keeps compact sources, removes sky structure."""
    filled = np.where(np.isfinite(data), data, np.nanmedian(data))
    return gaussian_filter(filled, smooth_sigma) - gaussian_filter(filled, background_sigma)


def fit_source(data, ix, iy, peak, snr, half_box, saturation):
    """2D Gaussian fit around the candidate pixel (ix, iy).

    With a saturated area at the candidate: the box is centred on the area and enlarged
    to contain the unsaturated wings, saturated pixels are left out of the fit and the
    area centroid is kept as a cross-check.
    """
    area = saturated_area(saturation, ix, iy, half_box)
    sigma_guess = INITIAL_SIGMA_PIX
    saturated = {}
    if area is not None:
        xs, ys = area
        sat_x, sat_y = xs.mean(), ys.mean()
        radius = np.max(np.hypot(xs - sat_x, ys - sat_y)) + 0.5
        half_box = max(half_box, int(np.ceil(SATURATED_BOX_FACTOR * radius)))
        ix, iy = int(round(sat_x)), int(round(sat_y))
        sigma_guess = max(sigma_guess, radius)
        saturated = {"n_saturated": int(xs.size), "sat_x": sat_x, "sat_y": sat_y}
    common = {"snr": snr, "fit_half_box": half_box, **saturated}

    y_lo, y_hi = max(iy - half_box, 0), min(iy + half_box + 1, data.shape[0])
    x_lo, x_hi = max(ix - half_box, 0), min(ix + half_box + 1, data.shape[1])
    cutout = data[y_lo:y_hi, x_lo:x_hi]
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    good = np.isfinite(cutout)
    if saturation is not None:   # also other saturated pixels (hot pixels, other sources)
        good &= ~saturation.mask[y_lo:y_hi, x_lo:x_hi]

    offset = np.nanmedian(cutout)
    amplitude = max(np.nan_to_num(data[iy, ix] - offset), peak)
    if area is not None:
        amplitude = SATURATED_AMPLITUDE_GUESS * (saturation.threshold - offset)
    p0 = [amplitude, ix, iy, sigma_guess, sigma_guess, 0.0, offset, 0.0, 0.0]
    try:
        popt, pcov = curve_fit(gaussian_2d, (xx[good], yy[good]), cutout[good],
                               p0=p0, maxfev=FIT_MAXFEV)
    except (RuntimeError, ValueError, TypeError):
        return Detection(**common)
    if not np.all(np.isfinite(pcov)):
        return Detection(**common)

    perr = np.sqrt(np.diag(pcov))
    amplitude, x0, y0 = popt[:3]
    sigma_x, sigma_y = np.abs(popt[3:5])
    inside = (x_lo <= x0 < x_hi) and (y_lo <= y0 < y_hi)
    size_ok = (MIN_SOURCE_SIGMA_PIX < min(sigma_x, sigma_y)
               and max(sigma_x, sigma_y) < half_box)
    significant = amplitude > MIN_AMPLITUDE_SNR * perr[0]
    return Detection(ok=bool(inside and size_ok and significant), x=x0, y=y0,
                     x_err=perr[1], y_err=perr[2], sigma_x=sigma_x, sigma_y=sigma_y,
                     amplitude=amplitude, **common)


def detect_source(data, smooth_sigma, background_sigma, half_box, snr_min, threshold):
    """Most significant compact peak above the local background with a sane Gaussian fit.

    threshold [ADU]: saturation level (None: saturation not checked).
    """
    saturation = saturation_map(data, threshold)
    filtered = subtract_local_background(data, smooth_sigma, background_sigma)
    noise = robust_std(filtered)
    first_snr = np.nan
    for _ in range(MAX_CANDIDATES):
        iy, ix = np.unravel_index(np.argmax(filtered), filtered.shape)
        peak = filtered[iy, ix]
        if not np.isfinite(peak) or peak <= 0:
            break
        snr = peak / noise if noise > 0 else np.inf
        if np.isnan(first_snr):
            first_snr = snr
        if snr < snr_min:
            break
        detection = fit_source(data, ix, iy, peak, snr, half_box, saturation)
        if detection.ok:
            return detection
        # not a source (hot pixel, sky structure): exclude its surroundings, try the next
        exclude = detection.fit_half_box
        filtered[max(iy - exclude, 0):iy + exclude + 1,
                 max(ix - exclude, 0):ix + exclude + 1] = -np.inf
    return Detection(snr=first_snr)


# =============================================================================
# Pointing log (ECSV)
# =============================================================================

def read_pointing_table(path):
    """ECSV with YAML header; falls back to a plain whitespace-separated table."""
    try:
        table = Table.read(path, format="ascii.ecsv")
    except Exception:  # noqa: BLE001 - astropy raises various errors for missing YAML
        return Table.read(path, format="ascii.basic")
    if table.meta.get(META_TRUNCATED):
        print(f"WARNING: {path} is marked truncated (query row limit reached); "
              f"export shorter time ranges")
    return table


def read_pointing_log(paths):
    tables = [read_pointing_table(path) for path in paths]
    return vstack(tables) if len(tables) > 1 else tables[0]


def pointing_log_times(table, year, time_mode):
    """Return the log times as astropy Time (UTC).

    time_mode: 'auto' (timestamp column if usable, else DayOfYear+SecondsOfDay),
               'timestamp', or 'doy'.
    """
    if time_mode in ("auto", "timestamp") and COL_TIMESTAMP in table.colnames:
        column = table[COL_TIMESTAMP]
        if isinstance(column, Time):
            return column.utc
        if column.dtype.kind in "USO":
            return Time([str(value) for value in column], scale="utc")
        values = np.asarray(column, dtype=float)
        median = np.nanmedian(values)
        if median > UNIX_TIME_MIN_MS:
            return Time(values / 1000.0, format="unix", scale="utc")
        if median > UNIX_TIME_MIN_S:
            return Time(values, format="unix", scale="utc")
        if time_mode == "timestamp":
            raise ValueError(f"cannot interpret '{COL_TIMESTAMP}' column (median {median})")

    day_of_year = np.asarray(table[COL_DAY_OF_YEAR], dtype=float)
    seconds_of_day = np.asarray(table[COL_SECONDS_OF_DAY], dtype=float)
    year_start = Time(f"{year}-01-01T00:00:00", scale="utc")
    return year_start + ((day_of_year - 1.0) * SECONDS_PER_DAY + seconds_of_day) * u.s


def interpolate_pointing(log_unix, log_az_deg, log_el_deg, query_unix):
    """Linear interpolation of Az/El; NaN outside the log time range."""
    order = np.argsort(log_unix)
    log_unix = log_unix[order]
    az_unwrapped = np.rad2deg(np.unwrap(np.deg2rad(log_az_deg[order])))
    az = np.interp(query_unix, log_unix, az_unwrapped, left=np.nan, right=np.nan)
    el = np.interp(query_unix, log_unix, log_el_deg[order], left=np.nan, right=np.nan)
    return np.mod(az, 360.0), el


# =============================================================================
# Expected source position
# =============================================================================

def choose_refraction(mode, header):
    """Return (Refraction, description) for --refraction; wavelength from the camera model."""
    if mode == "none":
        return Refraction(), "none"
    if mode != "default":
        raise NotImplementedError(f"--refraction {mode} is not implemented yet")
    camera = camera_name(header)
    if camera not in CAMERA_WAVELENGTH_UM:
        raise ValueError(f"no wavelength for camera '{camera}' ({KEY_INSTRUMENT}): add it to "
                         f"CAMERA_WAVELENGTH_UM or use --refraction none")
    refraction = Refraction(DEFAULT_WEATHER["pressure"].to_value(u.hPa),
                            DEFAULT_WEATHER["temperature"].to_value(u.deg_C),
                            DEFAULT_WEATHER["relative_humidity"], CAMERA_WAVELENGTH_UM[camera])
    return refraction, (f"{mode} ({refraction.pressure_hpa:g} hPa, "
                        f"{refraction.temperature_c:g} C, "
                        f"RH {refraction.relative_humidity:g}, {refraction.obswl_um:g} um)")


def source_altaz(body, radec, times, location, refraction, ephemeris):
    """Return (az, el) in deg of the solar system body, or of radec if body is None."""
    frame = AltAz(obstime=times, location=location,
                  pressure=refraction.pressure_hpa * u.hPa,
                  temperature=refraction.temperature_c * u.deg_C,
                  relative_humidity=refraction.relative_humidity,
                  obswl=refraction.obswl_um * u.micron)
    if body is None:
        coord = SkyCoord(radec[0] * u.deg, radec[1] * u.deg, frame="icrs")
    else:
        with solar_system_ephemeris.set(ephemeris):
            coord = get_body(body, times, location)
    altaz = coord.transform_to(frame)
    return altaz.az.deg, altaz.alt.deg


def wrap_deg(angle_deg):
    """Wrap to [-180, 180)."""
    return (np.asarray(angle_deg) + 180.0) % 360.0 - 180.0


def tangent_plane_offset(az0_deg, el0_deg, az_deg, el_deg):
    """Gnomonic projection of (az, el) about the pointing (az0, el0) -> (xi, eta) [arcsec].

    xi points along +Az (~ dAz cos El), eta along +El. Exact also for degree-scale
    offsets, where dAz * cos El is ambiguous (cos of which El?).
    """
    az0, el0 = np.deg2rad(az0_deg), np.deg2rad(el0_deg)
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    daz = az - az0
    cos_c = np.sin(el0) * np.sin(el) + np.cos(el0) * np.cos(el) * np.cos(daz)
    xi = np.cos(el) * np.sin(daz) / cos_c
    eta = (np.cos(el0) * np.sin(el) - np.sin(el0) * np.cos(el) * np.cos(daz)) / cos_c
    return xi * ARCSEC_PER_RAD, eta * ARCSEC_PER_RAD


def expected_offsets(az_zero_deg, tel_az_deg, tel_el_deg, src_az_deg, src_el_deg):
    """Source offset (xi, eta) [arcsec] from the true pointing (logged Az - azimuth zero)."""
    return tangent_plane_offset(tel_az_deg - az_zero_deg, tel_el_deg, src_az_deg, src_el_deg)


def az_el_difference(az_deg, el_deg, az_ref_deg, el_ref_deg):
    """Small (arcsec-level) difference (dAz cos El, dEl) in arcsec."""
    d_xi = wrap_deg(az_deg - az_ref_deg) * np.cos(np.deg2rad(el_ref_deg)) * ARCSEC_PER_DEG
    d_eta = (el_deg - el_ref_deg) * ARCSEC_PER_DEG
    return d_xi, d_eta


def is_solar_system_body(name, obstime, location, ephemeris):
    """Whether astropy get_body knows the name (other errors, e.g. download, are raised)."""
    try:
        with solar_system_ephemeris.set(ephemeris):
            get_body(name, obstime, location)
    except KeyError:
        return False
    return True


def choose_source(args, infos, obstime, location):
    """Source from the header OBJECT. Returns (body or None for --radec, label, notes).

    Stops the script if OBJECT is not a solar system body and --radec is not given.
    """
    objects = sorted({info["object"].lower() for info in infos})
    if len(objects) > 1:
        raise ValueError(f"several {KEY_OBJECT} values in one run: {objects}")
    name = objects[0]
    if is_solar_system_body(name, obstime, location, args.ephemeris):
        notes = ([f"{KEY_OBJECT} '{name}' is a solar system body: --radec ignored"]
                 if args.radec is not None else [])
        return name, name, notes
    if args.radec is None:
        sys.exit(f"ERROR: {KEY_OBJECT} '{name}' is not a solar system body known to astropy "
                 f"(ephemeris {args.ephemeris}): give its position with --radec RA_DEG DEC_DEG")
    return None, f"{name} (RA {args.radec[0]:.5f} Dec {args.radec[1]:.5f})", []


# =============================================================================
# Camera model: pixel <-> offset (dAz cosEl, dEl) in arcsec
# =============================================================================

def build_affine(pixel_scale, rotation_deg, flip_x, flip_y, boresight_x, boresight_y):
    """Affine 2x3 matrix A with [xi, eta] = A @ [x, y, 1]."""
    rot = np.deg2rad(rotation_deg)
    rotation = np.array([[np.cos(rot), -np.sin(rot)],
                         [np.sin(rot), np.cos(rot)]])
    flips = np.diag([-1.0 if flip_x else 1.0, -1.0 if flip_y else 1.0])
    linear = pixel_scale * rotation @ flips
    shift = -linear @ np.array([boresight_x, boresight_y])
    return np.column_stack([linear, shift])


def fit_affine(x, y, xi, eta):
    """Least-squares affine fit pixel -> offset (needs >= 3 non-collinear points)."""
    design = np.column_stack([x, y, np.ones_like(x)])
    coef_xi, *_ = np.linalg.lstsq(design, xi, rcond=None)
    coef_eta, *_ = np.linalg.lstsq(design, eta, rcond=None)
    return np.vstack([coef_xi, coef_eta])


def affine_parameters(affine):
    """Scale, rotation, parity and boresight pixel of an affine camera model."""
    linear = affine[:, :2]
    boresight = np.linalg.solve(linear, -affine[:, 2])
    return {
        "scale_arcsec_per_pix": np.sqrt(abs(np.linalg.det(linear))),
        "rotation_deg": np.rad2deg(np.arctan2(linear[1, 0], linear[0, 0])),
        "parity": "normal" if np.linalg.det(linear) > 0 else "flipped",
        "boresight_x_pix": boresight[0],
        "boresight_y_pix": boresight[1],
    }


def describe_affine(affine):
    values = affine_parameters(affine)
    return (f"scale {values['scale_arcsec_per_pix']:.4f} arcsec/pix, "
            f"rotation {values['rotation_deg']:.2f} deg ({values['parity']}), "
            f"boresight pixel ({values['boresight_x_pix']:.1f}, "
            f"{values['boresight_y_pix']:.1f})")


def pixel_to_offset(affine, x, y):
    xi = affine[0, 0] * x + affine[0, 1] * y + affine[0, 2]
    eta = affine[1, 0] * x + affine[1, 1] * y + affine[1, 2]
    return xi, eta


def offset_to_pixel(affine, xi, eta):
    linear_inv = np.linalg.inv(affine[:, :2])
    dxi = np.asarray(xi) - affine[0, 2]
    deta = np.asarray(eta) - affine[1, 2]
    return (linear_inv[0, 0] * dxi + linear_inv[0, 1] * deta,
            linear_inv[1, 0] * dxi + linear_inv[1, 1] * deta)


def offset_error(affine, x_err, y_err):
    """Propagate pixel errors (assumed uncorrelated) to offset errors."""
    linear = affine[:, :2]
    xi_err = np.hypot(linear[0, 0] * x_err, linear[0, 1] * y_err)
    eta_err = np.hypot(linear[1, 0] * x_err, linear[1, 1] * y_err)
    return xi_err, eta_err


def fixed_camera_model(args, header, image_shape):
    """Affine from --pixel-scale/--focal-length, --rotation, flips, --boresight."""
    if args.boresight is not None:
        boresight_x, boresight_y = args.boresight
    else:
        boresight_y, boresight_x = (np.array(image_shape) - 1) / 2.0
    pixel_scale = (pixel_scale_from_focal_length(header, args.focal_length)
                   if args.focal_length else args.pixel_scale)
    return build_affine(pixel_scale, args.rotation, args.flip_x, args.flip_y,
                        boresight_x, boresight_y)


def fit_shift(base_affine, x, y, xi, eta):
    """Keep scale/rotation/flips of base_affine, fit only the boresight."""
    linear = base_affine[:, :2]
    pixel_offsets = np.linalg.solve(linear, np.vstack([xi, eta]))
    boresight = np.mean(np.vstack([x, y]) - pixel_offsets, axis=1)
    return np.column_stack([linear, -linear @ boresight])


def fit_similarity(x, y, xi, eta):
    """Fit scale, rotation and boresight; try both parities (mirror), keep the better.

    xi + i eta = a * (parity * x + i y) + c with complex a = scale * exp(i rotation).
    """
    target = xi + 1j * eta
    best = None
    for parity in (1.0, -1.0):
        design = np.column_stack([parity * x + 1j * y, np.ones(x.size, dtype=complex)])
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        rms = np.sqrt(np.mean(np.abs(design @ coef - target) ** 2))
        if best is None or rms < best[0]:
            best = (rms, parity, coef)
    _, parity, (a, c) = best
    linear = np.array([[a.real * parity, -a.imag],
                       [a.imag * parity, a.real]])
    return np.column_stack([linear, [c.real, c.imag]])


def fit_once(kind, base_affine, x, y, xi, eta):
    if kind == "shift":
        return fit_shift(base_affine, x, y, xi, eta)
    if kind == "similarity":
        return fit_similarity(x, y, xi, eta)
    return fit_affine(x, y, xi, eta)


def fit_residual_norm(affine, x, y, xi, eta):
    fit_xi, fit_eta = pixel_to_offset(affine, x, y)
    return np.hypot(fit_xi - xi, fit_eta - eta)


def az_zero_objective(az_zero, kind, base_affine, points):
    """Sum of squared residuals [pix^2] of the best camera model for this azimuth zero.

    In pixels, because the expected offsets themselves change with the azimuth zero.
    """
    x, y = points[:2]
    xi, eta = expected_offsets(az_zero, *points[2:])
    affine = fit_once(kind, base_affine, x, y, xi, eta)
    pixel_area = abs(np.linalg.det(affine[:, :2]))
    if pixel_area == 0:
        return np.inf
    return np.sum(fit_residual_norm(affine, x, y, xi, eta) ** 2) / pixel_area


def fit_az_zero(kind, base_affine, points):
    """Azimuth zero with the smallest residuals. Returns (value, 1 sigma error) [deg]."""
    fit_args = (kind, base_affine, points)
    low, high = AZ_ZERO_RANGE_DEG
    step = AZ_ZERO_GRID_STEP_DEG
    grid = np.arange(low, high + 0.5 * step, step)
    best = grid[np.argmin([az_zero_objective(value, *fit_args) for value in grid])]
    solution = minimize_scalar(az_zero_objective, args=fit_args, method="bounded",
                               bounds=(best - step, best + step), options={"xatol": 1e-5})

    # error from the curvature, with the scatter estimated from the residuals
    h = AZ_ZERO_CURVATURE_STEP_DEG
    curvature = (az_zero_objective(solution.x + h, *fit_args)
                 + az_zero_objective(solution.x - h, *fit_args)
                 - 2.0 * solution.fun) / (2.0 * h ** 2)
    n_free = 2 * points[0].size - N_PARAMS_PLATE_FIT[kind] - 1
    error = (np.sqrt(solution.fun / n_free / curvature)
             if n_free > 0 and curvature > 0 else np.nan)
    return float(solution.x), float(error)


def fit_with_clipping(kind, base_affine, points, az_zero, with_az_zero):
    """Iterative fit rejecting outliers (e.g. false detections).

    points = (x, y, tel_az, tel_el, src_az, src_el). az_zero is fitted if with_az_zero,
    otherwise kept. Returns (affine, keep, az_zero, az_zero_error).
    """
    x, y = points[:2]
    n_min = MIN_POINTS_PLATE_FIT[kind] + int(with_az_zero)
    keep = np.ones(x.size, dtype=bool)
    az_zero_err = np.nan
    for iteration in range(CLIP_ITERATIONS + 1):
        if with_az_zero:
            az_zero, az_zero_err = fit_az_zero(kind, base_affine,
                                               [values[keep] for values in points])
        xi, eta = expected_offsets(az_zero, *points[2:])
        affine = fit_once(kind, base_affine, x[keep], y[keep], xi[keep], eta[keep])
        norm = fit_residual_norm(affine, x, y, xi, eta)
        threshold = max(CLIP_NSIGMA * MAD_TO_SIGMA * np.median(norm[keep]), CLIP_FLOOR_ARCSEC)
        new_keep = norm < threshold
        if (iteration == CLIP_ITERATIONS or np.array_equal(new_keep, keep)
                or np.sum(new_keep) < n_min):
            break
        keep = new_keep
    return affine, keep, az_zero, az_zero_err


def camera_model(args, header, image_shape, *points):
    """CameraModel for the chosen --fit-plate / --fit-az-zero mode (points: fit_points)."""
    base = fixed_camera_model(args, header, image_shape)
    fixed = CameraModel(base, "fixed: " + describe_affine(base), args.az_zero,
                        f"{args.az_zero:g} deg (fixed)",
                        {"fit_plate": "none", "az_zero_deg": args.az_zero,
                         **affine_parameters(base)})
    if args.fit_plate == "none":
        return fixed
    x, y = points[:2]
    n_points = x.size
    n_min = MIN_POINTS_PLATE_FIT[args.fit_plate] + int(args.fit_az_zero)
    if n_points < n_min:
        fixed.notes.append(
            f"the requested fit needs >= {n_min} detections, got {n_points}; "
            f"using the fixed camera model and azimuth zero")
        return fixed

    affine, keep, az_zero, az_zero_err = fit_with_clipping(
        args.fit_plate, base, points, args.az_zero, args.fit_az_zero)
    xi, eta = expected_offsets(az_zero, *points[2:])
    rms = np.sqrt(np.mean(fit_residual_norm(affine, x[keep], y[keep], xi[keep],
                                            eta[keep]) ** 2))
    spread = np.hypot(np.std(x[keep]), np.std(y[keep]))
    text = (f"{args.fit_plate} fit, {args.fit_scope}: {np.sum(keep)}/{n_points} points, "
            f"pixel spread {spread:.1f} px, rms {rms:.1f} arcsec; {describe_affine(affine)}")
    notes = []
    if args.fit_plate != "shift" and spread < MIN_PIXEL_SPREAD_PIX:
        notes.append(f"detections spread only {spread:.1f} px: scale/rotation are poorly "
                     f"constrained, prefer --fit-plate shift with a known pixel scale")
    az_zero_text = f"{az_zero:g} deg (fixed)"
    if args.fit_az_zero:
        az_zero_text = f"{az_zero:.3f} +- {az_zero_err:.3f} deg (fitted)"
        if not az_zero_err < AZ_ZERO_MAX_ERR_DEG:
            notes.append("azimuth zero is poorly constrained: use runs at different elevations")
        if not AZ_ZERO_RANGE_DEG[0] < az_zero < AZ_ZERO_RANGE_DEG[1]:
            notes.append(f"azimuth zero is at the limit of the search range {AZ_ZERO_RANGE_DEG}")
    values = {
        "fit_plate": args.fit_plate, "fit_scope": args.fit_scope,
        "n_points_used": int(np.sum(keep)), "n_points": n_points,
        "pixel_spread_pix": spread, "fit_rms_arcsec": rms,
        "az_zero_deg": az_zero, **affine_parameters(affine),
    }
    if args.fit_az_zero:
        values["az_zero_err_deg"] = az_zero_err
    return CameraModel(affine, text, az_zero, az_zero_text, values, notes)


def fit_points(run_data):
    """x, y [pix], logged telescope Az/El, source Az/El [deg] (window centre) of detections."""
    results = run_data.results
    ok = np.asarray(results["detected"], dtype=bool)
    return [column(results, name)[ok]
            for name in ("x_pix", "y_pix", "tel_az_deg", "tel_el_deg",
                         "src_az_deg", "src_el_deg")]


# =============================================================================
# Processing of one run
# =============================================================================

def measure_run(run, args, location):
    """Pass 1: detections, expected offsets and control-system check (no camera model)."""
    files = run.image_files
    if not files:
        raise FileNotFoundError(f"no {args.fits_pattern} of '{run.camera}' in {run.image_dir}")
    if not run.hk_files:
        raise FileNotFoundError(f"no pointing log ({args.hk_pattern}) found")

    # --- images: detection + time windows ---
    images, detections, t_begs, t_ends, infos = [], [], [], [], []
    first_header, image_shape = None, None
    thresholds = []
    for path in files:
        data, header, full_scale = read_image(path)
        if first_header is None:
            first_header, image_shape = header, data.shape
        t_beg, t_end = read_time_window(header)
        info = read_header_info(header)
        threshold = saturation_threshold(args.saturation_level, full_scale)
        detection = detect_source(data, SMOOTH_SIGMA_PIX, args.background_sigma,
                                  args.fit_half_box, args.snr_min, threshold)
        status = (f"x={detection.x:.2f} y={detection.y:.2f}" if detection.ok
                  else "no detection")
        if detection.n_saturated:
            status += (f"  saturated {detection.n_saturated} px, area centroid - fit "
                       f"({detection.sat_x - detection.x:+.2f}, "
                       f"{detection.sat_y - detection.y:+.2f}) px")
        print(f"  {os.path.relpath(path, run.image_dir)}: {t_beg.isot} .. {t_end.isot}  {status}"
              f"  (snr {detection.snr:.1f}){'  [header warning]' if info['warning'] else ''}")
        if args.cutouts:
            images.append(data.astype(np.float32))
        detections.append(detection)
        t_begs.append(t_beg)
        t_ends.append(t_end)
        infos.append(info)
        thresholds.append(np.nan if threshold is None else threshold)

    body, source_label, notes = choose_source(args, infos, t_begs[0], location)
    thresholds = np.array(thresholds)
    if not np.all(np.isfinite(thresholds)):
        notes.append("float image data: saturation not checked in some images, "
                     "give --saturation-level")
    n_saturated = sum(1 for d in detections if d.ok and d.n_saturated)
    if n_saturated:
        notes.append(f"{n_saturated} image(s) saturated: centre fitted to the unsaturated "
                     f"wings (pixels >= {format_values(thresholds)} ADU excluded)")
    print(f"  source: {source_label}")
    refraction, refraction_text = choose_refraction(args.refraction, first_header)
    print(f"  refraction: {refraction_text}")

    # --- sample times across each acquisition window ---
    n_images = len(files)
    t_beg_unix = np.array([t.unix for t in t_begs])
    t_end_unix = np.array([t.unix for t in t_ends])
    fractions = np.linspace(0.0, 1.0, N_TIME_SAMPLES)
    sample_unix = t_beg_unix[:, None] + fractions[None, :] * (t_end_unix - t_beg_unix)[:, None]
    sample_times = Time(sample_unix.ravel(), format="unix", scale="utc")
    mid = N_TIME_SAMPLES // 2
    t_mid_unix = sample_unix[:, mid]

    # --- telescope pointing at the sample times ---
    log = read_pointing_log(run.hk_files)
    log_times = pointing_log_times(log, t_begs[0].datetime.year, args.time_mode)
    log_unix = log_times.unix
    tel_az, tel_el = interpolate_pointing(log_unix,
                                          np.asarray(log[args.az_column], dtype=float),
                                          np.asarray(log[args.el_column], dtype=float),
                                          sample_unix.ravel())
    tel_az = tel_az.reshape(n_images, N_TIME_SAMPLES)
    tel_el = tel_el.reshape(n_images, N_TIME_SAMPLES)
    n_outside = int(np.sum(~np.isfinite(tel_el[:, mid])))
    if n_outside:
        notes.append(f"{n_outside} image(s) outside the pointing log "
                     f"({log_times.min().isot} .. {log_times.max().isot})")
    if args.az_cmd_column in log.colnames and args.el_cmd_column in log.colnames:
        cmd_az, cmd_el = interpolate_pointing(
            log_unix, np.asarray(log[args.az_cmd_column], dtype=float),
            np.asarray(log[args.el_cmd_column], dtype=float), t_mid_unix)
    else:
        cmd_az = cmd_el = np.full(n_images, np.nan)
        notes.append(f"no {args.az_cmd_column}/{args.el_cmd_column} in log: "
                     f"control-system check skipped")

    # --- source position (the expected offset needs the azimuth zero: finalize_run) ---
    src_az, src_el = source_altaz(body, args.radec, sample_times, location,
                                  refraction, args.ephemeris)
    src_az = src_az.reshape(n_images, N_TIME_SAMPLES)
    src_el = src_el.reshape(n_images, N_TIME_SAMPLES)

    # --- control-system check: commanded = source + (AZ_OFF, EL_OFF), plain addition ---
    az_off = np.array([info["az_off"] for info in infos])
    el_off = np.array([info["el_off"] for info in infos])
    if not np.all(np.isfinite(az_off) & np.isfinite(el_off)):
        notes.append(f"{KEY_AZ_OFF}/{KEY_EL_OFF} missing in some headers")
    cmd_model_xi, cmd_model_eta = az_el_difference(
        cmd_az, cmd_el, src_az[:, mid] + az_off, src_el[:, mid] + el_off)
    tracking_xi, tracking_eta = az_el_difference(tel_az[:, mid], tel_el[:, mid],
                                                 cmd_az, cmd_el)

    # --- measured offset ---
    det_x = np.array([d.x for d in detections])
    det_y = np.array([d.y for d in detections])
    det_x_err = np.array([d.x_err for d in detections])
    det_y_err = np.array([d.y_err for d in detections])
    detected = np.array([d.ok for d in detections]) & np.isfinite(tel_el[:, mid])

    # --- results table ---
    t_ref = Time(t_mid_unix.min(), format="unix", scale="utc")
    t_ref.format = "isot"
    results = Table()
    results["file"] = [os.path.relpath(f, run.image_dir) for f in files]
    results["date_beg"] = [t.isot for t in t_begs]
    results["date_end"] = [t.isot for t in t_ends]
    results["t_mid_rel_s"] = t_mid_unix - t_mid_unix.min()
    results["t_halfwidth_s"] = 0.5 * (t_end_unix - t_beg_unix)
    results["fit_ok"] = [d.ok for d in detections]   # Gaussian fit only
    results["detected"] = detected                   # ... and inside the pointing log
    results["snr"] = [d.snr for d in detections]
    results["az_off_deg"], results["el_off_deg"] = az_off, el_off
    results["hdr_warning"] = [info["warning"] for info in infos]
    results["x_pix"], results["y_pix"] = det_x, det_y
    results["x_err_pix"], results["y_err_pix"] = det_x_err, det_y_err
    results["sigma_x_pix"] = [d.sigma_x for d in detections]
    results["sigma_y_pix"] = [d.sigma_y for d in detections]
    results["saturation_adu"] = thresholds            # NaN: not checked
    results["n_saturated_pix"] = [d.n_saturated for d in detections]
    results["sat_x_pix"] = [d.sat_x for d in detections]   # saturated-area centroid
    results["sat_y_pix"] = [d.sat_y for d in detections]
    results["sat_minus_fit_x_pix"] = column(results, "sat_x_pix") - det_x
    results["sat_minus_fit_y_pix"] = column(results, "sat_y_pix") - det_y
    results["tel_az_deg"], results["tel_el_deg"] = tel_az[:, mid], tel_el[:, mid]
    results["src_az_deg"], results["src_el_deg"] = src_az[:, mid], src_el[:, mid]
    results["cmd_az_deg"], results["cmd_el_deg"] = cmd_az, cmd_el
    results["cmd_model_xi"], results["cmd_model_eta"] = cmd_model_xi, cmd_model_eta
    results["tracking_xi"], results["tracking_eta"] = tracking_xi, tracking_eta
    results.meta["run"] = run.run
    results.meta["camera"] = run.camera
    results.meta["source"] = source_label
    results.meta["refraction"] = refraction_text

    return RunData(run.name, run.run, run.camera, results, t_ref, source_label, body, notes,
                   first_header, image_shape, tel_az, tel_el, src_az, src_el, files, detections, images)


def finalize_run(run_data, model, args):
    """Pass 2: expected and measured offsets with the camera model, residuals, table, cutouts."""
    results = run_data.results
    affine = model.affine
    exp_xi, exp_eta = expected_offsets(model.az_zero, run_data.tel_az, run_data.tel_el,
                                       run_data.src_az, run_data.src_el)
    mid = N_TIME_SAMPLES // 2
    for key, expected in (("xi", exp_xi), ("eta", exp_eta)):
        results[f"exp_{key}"] = expected[:, mid]
        results[f"exp_{key}_lo"] = expected[:, mid] - np.nanmin(expected, axis=1)
        results[f"exp_{key}_hi"] = np.nanmax(expected, axis=1) - expected[:, mid]
    meas_xi, meas_eta = pixel_to_offset(affine, column(results, "x_pix"),
                                        column(results, "y_pix"))
    meas_xi_err, meas_eta_err = offset_error(affine, column(results, "x_err_pix"),
                                             column(results, "y_err_pix"))
    results["meas_xi"], results["meas_eta"] = meas_xi, meas_eta
    results["meas_xi_err"], results["meas_eta_err"] = meas_xi_err, meas_eta_err
    results["res_xi"] = meas_xi - column(results, "exp_xi")
    results["res_eta"] = meas_eta - column(results, "exp_eta")
    results.meta["camera_model"] = model.text
    results.meta["az_zero"] = model.az_zero_text
    results.write(os.path.join(args.out_dir, f"{run_data.name}_source_positions.ecsv"),
                  format="ascii.ecsv", overwrite=True)

    if args.cutouts:
        cutout_dir = os.path.join(args.out_dir, run_data.name, "cutouts")
        os.makedirs(cutout_dir, exist_ok=True)
        for idx in range(len(run_data.files)):
            expected_x, expected_y = offset_to_pixel(affine, exp_xi[idx], exp_eta[idx])
            # relative path below images/: unique also with camera subfolders
            name = os.path.splitext(results["file"][idx])[0].replace(os.sep, "_")
            plot_cutout(run_data.images[idx], run_data.detections[idx],
                        expected_x, expected_y,
                        f"{run_data.run} ({run_data.camera})/{results['file'][idx]}\n"
                        f"{results['date_beg'][idx]} .. {results['date_end'][idx]}",
                        os.path.join(cutout_dir, f"{name}.png"))

    return RunResult(run_data.name, results, run_data.t_ref, run_data.source_label,
                     model.text, run_data.notes + model.notes, fit_values=model.values,
                     run=run_data.run, camera=run_data.camera)


# =============================================================================
# Summary CSV
# =============================================================================

def mean_std(values):
    """Mean and standard deviation of the finite values (NaN if there are none)."""
    values = values[np.isfinite(values)]
    return (np.mean(values), np.std(values)) if values.size else (np.nan, np.nan)


def summary_row(run_result):
    """One row of the summary CSV; skipped runs only have the name and the error."""
    row = {"run": run_result.run, "camera": run_result.camera, "error": run_result.error,
           "notes": "; ".join(run_result.notes)}
    results = run_result.results
    if results is None:
        return row
    ok = np.asarray(results["detected"], dtype=bool)
    row.update(run_result.fit_values)
    row.update({
        "source": run_result.source_label,
        "time_first_image_utc": run_result.t_ref.isot,
        "n_images": len(results),
        "n_detected": int(np.sum(ok)),
        "az_off_deg": format_values(column(results, "az_off_deg")),
        "el_off_deg": format_values(column(results, "el_off_deg")),
        "mean_tel_az_deg": mean_std(column(results, "tel_az_deg"))[0],
        "mean_tel_el_deg": mean_std(column(results, "tel_el_deg"))[0],
        "refraction": results.meta["refraction"],
    })
    for key, name, only_detected, _ in SUMMARY_QUANTITIES:
        values = column(results, key)
        mean, std = mean_std(values[ok] if only_detected else values)
        row[f"{name}_mean_arcsec"], row[f"{name}_std_arcsec"] = mean, std
    saturated = ok & (column(results, "n_saturated_pix") > 0)
    row["n_saturated"] = int(np.sum(saturated))
    for axis in ("x", "y"):
        name = f"sat_minus_fit_{axis}"
        mean, std = mean_std(column(results, f"{name}_pix")[saturated])
        row[f"{name}_mean_pix"], row[f"{name}_std_pix"] = mean, std
    return {key: f"{value:.7g}" if isinstance(value, float) else value
            for key, value in row.items()}


def write_summary_csv(run_results, path):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_COLUMNS), restval="")
        writer.writeheader()
        writer.writerows(summary_row(run_result) for run_result in run_results)


def write_summary_descriptions(path):
    """One line per column of the summary CSV: name, description."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("column", "description"))
        writer.writerows(SUMMARY_COLUMNS.items())


# =============================================================================
# Plotting
# =============================================================================

def column(results, name):
    return np.asarray(results[name], dtype=float)


def residual_summary(values):
    if values.size == 0 or not np.any(np.isfinite(values)):
        return "no data"
    return f"mean {np.nanmean(values):+.2f}, std {np.nanstd(values):.2f} arcsec"


def draw_time_panels(ax_offset, ax_residual, results, key, label, t_ref):
    """Offset vs time (measured and expected) and residual vs time for one axis."""
    ok = np.asarray(results["detected"], dtype=bool)
    t_rel = column(results, "t_mid_rel_s")
    t_half = column(results, "t_halfwidth_s")
    meas = column(results, f"meas_{key}")
    meas_err = column(results, f"meas_{key}_err")
    expected = column(results, f"exp_{key}")
    exp_lo = column(results, f"exp_{key}_lo")
    exp_hi = column(results, f"exp_{key}_hi")
    residual = column(results, f"res_{key}")

    ax_offset.errorbar(t_rel, expected, xerr=t_half, yerr=[exp_lo, exp_hi],
                       fmt="s", ms=MARKER_SIZE, lw=1, mfc="none", color=COLOR_EXPECTED,
                       label="expected (ephemeris - telescope)")
    ax_offset.errorbar(t_rel[ok], meas[ok], xerr=t_half[ok], yerr=meas_err[ok],
                       fmt="o", ms=MARKER_SIZE, lw=1, color=COLOR_MEASURED,
                       label="measured (Gaussian fit)")
    ax_offset.set_ylabel(f"{label} offset [arcsec]")
    ax_offset.set_title(f"{label}: offset from boresight", fontsize=10)
    ax_offset.grid(alpha=0.3)
    ax_offset.legend(fontsize=7)
    ax_offset.tick_params(labelbottom=False)

    residual_err = np.hypot(meas_err, 0.5 * (exp_lo + exp_hi))
    ax_residual.errorbar(t_rel[ok], residual[ok], xerr=t_half[ok], yerr=residual_err[ok],
                         fmt="o", ms=MARKER_SIZE, lw=1, color=COLOR_RESIDUAL)
    ax_residual.axhline(0.0, color=COLOR_ZERO_LINE, lw=0.8)
    ax_residual.set_title(f"{label}: measured - expected  ({residual_summary(residual[ok])})",
                          fontsize=10)
    ax_residual.set_ylabel(f"{label} residual [arcsec]")
    ax_residual.tick_params(labelbottom=False)
    ax_residual.grid(alpha=0.3)


def draw_command_panel(ax, results, key, label, t_ref):
    """Control-system check vs time: commanded - (ephemeris + offset), actual - commanded."""
    t_rel = column(results, "t_mid_rel_s")
    cmd_model = column(results, f"cmd_model_{key}")
    tracking = column(results, f"tracking_{key}")
    ax.plot(t_rel, cmd_model, "s", ms=MARKER_SIZE, mfc="none", color=COLOR_EXPECTED,
            label="commanded - (ephemeris + offset)")
    ax.plot(t_rel, tracking, "o", ms=MARKER_SIZE, color=COLOR_MEASURED,
            label="actual - commanded (tracking)")
    ax.axhline(0.0, color=COLOR_ZERO_LINE, lw=0.8)
    ax.set_title(f"{label}: control-system check (camera independent)", fontsize=10)
    ax.set_ylabel(f"{label} [arcsec]")
    ax.set_xlabel(f"time since {t_ref.isot} UTC [s]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def format_values(values, max_items=6):
    unique = np.unique(values[np.isfinite(values)])
    text = ", ".join(f"{value:g}" for value in unique[:max_items])
    return text + (" ..." if unique.size > max_items else "") if unique.size else "-"


def saturation_summary(results, ok):
    """Summary line of the saturated detections and the area-centroid cross-check."""
    saturated = ok & (column(results, "n_saturated_pix") > 0)
    if not np.any(saturated):
        return "saturated         : none"
    parts = []
    for axis in ("x", "y"):
        mean, std = mean_std(column(results, f"sat_minus_fit_{axis}_pix")[saturated])
        parts.append(f"{axis} {mean:+.2f}+-{std:.2f}")
    return (f"saturated         : {np.sum(saturated)}; area centroid - fit [pix]: "
            + ", ".join(parts))


def draw_summary_text(ax, run_result):
    results = run_result.results
    ok = np.asarray(results["detected"], dtype=bool)
    lines = [
        f"images            : {len(results)}  (detected {np.sum(ok)})",
        saturation_summary(results, ok),
        f"{KEY_AZ_OFF} [deg]      : {format_values(column(results, 'az_off_deg'))}",
        f"{KEY_EL_OFF} [deg]      : {format_values(column(results, 'el_off_deg'))}",
        f"refraction        : {results.meta['refraction']}",
        f"Az logged - true  : {results.meta['az_zero']}",
        "",
        "measured - expected",
        f"  dAz cosEl : {residual_summary(column(results, 'res_xi')[ok])}",
        f"  dEl       : {residual_summary(column(results, 'res_eta')[ok])}",
        "commanded - (ephemeris + offset)",
        f"  dAz cosEl : {residual_summary(column(results, 'cmd_model_xi'))}",
        f"  dEl       : {residual_summary(column(results, 'cmd_model_eta'))}",
        "actual - commanded (tracking)",
        f"  dAz cosEl : {residual_summary(column(results, 'tracking_xi'))}",
        f"  dEl       : {residual_summary(column(results, 'tracking_eta'))}",
    ]
    ax.axis("off")
    ax.text(0.0, 1.0, "\n".join(lines), transform=ax.transAxes, va="top",
            family="monospace", fontsize=7.5)


def draw_plane_panels(ax_position, ax_residual, results):
    """Offsets and residuals in the (dAz cosEl, dEl) plane."""
    ok = np.asarray(results["detected"], dtype=bool)
    exp_xi, exp_eta = column(results, "exp_xi"), column(results, "exp_eta")
    meas_xi, meas_eta = column(results, "meas_xi"), column(results, "meas_eta")
    meas_xi_err, meas_eta_err = column(results, "meas_xi_err"), column(results, "meas_eta_err")
    res_xi, res_eta = column(results, "res_xi"), column(results, "res_eta")

    for idx in np.flatnonzero(ok):
        ax_position.plot([exp_xi[idx], meas_xi[idx]], [exp_eta[idx], meas_eta[idx]],
                         color="0.75", lw=0.8, zorder=1)
    ax_position.errorbar(exp_xi, exp_eta,
                         xerr=[column(results, "exp_xi_lo"), column(results, "exp_xi_hi")],
                         yerr=[column(results, "exp_eta_lo"), column(results, "exp_eta_hi")],
                         fmt="s", ms=MARKER_SIZE, mfc="none", lw=1, color=COLOR_EXPECTED,
                         label="expected")
    ax_position.errorbar(meas_xi[ok], meas_eta[ok], xerr=meas_xi_err[ok], yerr=meas_eta_err[ok],
                         fmt="o", ms=MARKER_SIZE, lw=1, color=COLOR_MEASURED, label="measured")
    ax_position.set_xlabel(r"$\Delta$Az cos El [arcsec]")
    ax_position.set_ylabel(r"$\Delta$El [arcsec]")
    ax_position.set_title("Offset plane (grey line joins each image's pair)", fontsize=10)
    ax_position.set_aspect("equal", adjustable="datalim")
    ax_position.grid(alpha=0.3)
    ax_position.legend(fontsize=7)

    ax_residual.errorbar(res_xi[ok], res_eta[ok], xerr=meas_xi_err[ok], yerr=meas_eta_err[ok],
                         fmt="o", ms=MARKER_SIZE, lw=1, color=COLOR_RESIDUAL)
    if np.any(ok):
        mean_xi, mean_eta = np.nanmean(res_xi[ok]), np.nanmean(res_eta[ok])
        ax_residual.plot(mean_xi, mean_eta, "+", ms=14, mew=2, color=COLOR_EXPECTED,
                         label=f"mean ({mean_xi:+.2f}, {mean_eta:+.2f})")
        ax_residual.legend(fontsize=7)
    ax_residual.axhline(0.0, color=COLOR_ZERO_LINE, lw=0.8)
    ax_residual.axvline(0.0, color=COLOR_ZERO_LINE, lw=0.8)
    ax_residual.set_xlabel(r"residual $\Delta$Az cos El [arcsec]")
    ax_residual.set_ylabel(r"residual $\Delta$El [arcsec]")
    ax_residual.set_title("Measured - expected", fontsize=10)
    ax_residual.set_aspect("equal", adjustable="datalim")
    ax_residual.grid(alpha=0.3)


def draw_time_coloured_track(fig, ax, x, y, t_rel, t_max):
    """Points coloured by time, joined in time order."""
    order = np.argsort(t_rel)
    ax.plot(x[order], y[order], "-", color=COLOR_TRACK, lw=0.8, zorder=1)
    points = ax.scatter(x, y, c=t_rel, s=TIME_MARKER_AREA, cmap=TIME_COLORMAP,
                        vmin=0.0, vmax=t_max, zorder=2)
    fig.colorbar(points, ax=ax, label="time since first image [s]")
    ax.ticklabel_format(useOffset=False)
    ax.tick_params(axis="x", labelrotation=30)
    ax.grid(alpha=0.3)


def draw_raw_panels(fig, ax_pixel, ax_azel, results):
    """Detected pixel positions and expected target Az/El (no camera model involved)."""
    fit_ok = np.asarray(results["fit_ok"], dtype=bool)
    t_rel = column(results, "t_mid_rel_s")
    t_max = max(t_rel.max(), 1.0)

    draw_time_coloured_track(fig, ax_pixel, column(results, "x_pix")[fit_ok],
                             column(results, "y_pix")[fit_ok], t_rel[fit_ok], t_max)
    ax_pixel.set_aspect("equal", adjustable="datalim")
    ax_pixel.set_xlabel("x [pix]")
    ax_pixel.set_ylabel("y [pix]")
    ax_pixel.set_title("Detected source position", fontsize=10)

    # continuous across Az = 0/360
    src_az = column(results, "src_az_deg")
    src_az = src_az[0] + wrap_deg(src_az - src_az[0])
    draw_time_coloured_track(fig, ax_azel, src_az, column(results, "src_el_deg"), t_rel, t_max)
    ax_azel.set_xlabel("Az [deg]")
    ax_azel.set_ylabel("El [deg]")
    ax_azel.set_title("Expected target position (ephemeris)", fontsize=10)


def add_run_page(pdf, run_result):
    """One PDF page per run."""
    fig = plt.figure(figsize=PAGE_SIZE_IN)
    if run_result.results is None:
        fig.text(0.5, 0.5, f"{run_result.run}   camera: {run_result.camera}\n\n"
                           f"skipped: {run_result.error}",
                 ha="center", va="center", fontsize=14)
        pdf.savefig(fig)
        plt.close(fig)
        return

    results = run_result.results
    n_detected = int(np.sum(np.asarray(results["detected"], dtype=bool)))
    grid = fig.add_gridspec(3, 4)
    ax_xi = fig.add_subplot(grid[0, 0])
    ax_xi_res = fig.add_subplot(grid[1, 0], sharex=ax_xi)
    ax_xi_cmd = fig.add_subplot(grid[2, 0], sharex=ax_xi)
    ax_eta = fig.add_subplot(grid[0, 1])
    ax_eta_res = fig.add_subplot(grid[1, 1], sharex=ax_eta)
    ax_eta_cmd = fig.add_subplot(grid[2, 1], sharex=ax_eta)
    ax_plane = fig.add_subplot(grid[0, 2])
    ax_plane_res = fig.add_subplot(grid[1, 2])
    ax_summary = fig.add_subplot(grid[2, 2:])
    ax_pixel = fig.add_subplot(grid[0, 3])
    ax_azel = fig.add_subplot(grid[1, 3])

    label_xi, label_eta = r"$\Delta$Az cos El", r"$\Delta$El"
    draw_time_panels(ax_xi, ax_xi_res, results, "xi", label_xi, run_result.t_ref)
    draw_time_panels(ax_eta, ax_eta_res, results, "eta", label_eta, run_result.t_ref)
    draw_command_panel(ax_xi_cmd, results, "xi", label_xi, run_result.t_ref)
    draw_command_panel(ax_eta_cmd, results, "eta", label_eta, run_result.t_ref)
    draw_plane_panels(ax_plane, ax_plane_res, results)
    draw_summary_text(ax_summary, run_result)
    draw_raw_panels(fig, ax_pixel, ax_azel, results)

    header_lines = [
        f"{run_result.run}   camera: {run_result.camera}   source: {run_result.source_label}   "
        f"detections: {n_detected}/{len(results)}",
        f"camera model ({run_result.camera_text})",
    ]
    if run_result.notes:
        header_lines.append("notes: " + "; ".join(run_result.notes))
    fig.suptitle("\n".join(header_lines), fontsize=10)
    fig.text(0.5, 0.01, ERRORBAR_NOTE, ha="center", fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    pdf.savefig(fig)
    plt.close(fig)


def add_summary_page(pdf, run_results, model, camera):
    """Page after the runs of one camera: residuals of all its runs for its common model."""
    fig, ax = plt.subplots(figsize=PAGE_SIZE_IN)
    all_xi, all_eta = [], []
    for idx, run_result in enumerate(run_results):
        if run_result.results is None:
            continue
        results = run_result.results
        ok = np.asarray(results["detected"], dtype=bool)
        if not np.any(ok):
            continue
        res_xi, res_eta = column(results, "res_xi")[ok], column(results, "res_eta")[ok]
        ax.errorbar(res_xi, res_eta, xerr=column(results, "meas_xi_err")[ok],
                    yerr=column(results, "meas_eta_err")[ok], ls="none", lw=1,
                    marker=RUN_MARKERS[(idx // len(RUN_COLORS)) % len(RUN_MARKERS)],
                    ms=RUN_MARKER_SIZE, mec="white", mew=0.5,
                    color=RUN_COLORS[idx % len(RUN_COLORS)],
                    label=f"{run_result.run}  (El {np.mean(column(results, 'tel_el_deg')[ok]):.1f}, "
                          f"off {format_values(column(results, 'az_off_deg'))} / "
                          f"{format_values(column(results, 'el_off_deg'))})")
        all_xi.append(res_xi)
        all_eta.append(res_eta)

    ax.axhline(0.0, color=COLOR_ZERO_LINE, lw=0.8)
    ax.axvline(0.0, color=COLOR_ZERO_LINE, lw=0.8)
    ax.set_xlabel(r"residual $\Delta$Az cos El [arcsec]")
    ax.set_ylabel(r"residual $\Delta$El [arcsec]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    if all_xi:
        ax.legend(title="run (telescope El [deg], AZ_OFF / EL_OFF [deg])", fontsize=8,
                  title_fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.set_title(f"dAz cosEl: {residual_summary(np.concatenate(all_xi))}     "
                     f"dEl: {residual_summary(np.concatenate(all_eta))}", fontsize=10)
    fig.suptitle(f"All runs of camera {camera}: measured - expected\ncamera model ({model.text})\n"
                 f"Az logged - true: {model.az_zero_text}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    pdf.savefig(fig)
    plt.close(fig)


def plot_cutout(data, detection, expected_x, expected_y, title, path):
    """Image cutout with the fitted centroid and the expected track over the window.

    Without a detection the full image is shown.
    """
    x_lo, y_lo = 0, 0
    y_hi, x_hi = data.shape
    if detection.ok:
        x_lo = int(max(detection.x - CUTOUT_HALF_SIZE_PIX, 0))
        x_hi = int(min(detection.x + CUTOUT_HALF_SIZE_PIX, data.shape[1]))
        y_lo = int(max(detection.y - CUTOUT_HALF_SIZE_PIX, 0))
        y_hi = int(min(detection.y + CUTOUT_HALF_SIZE_PIX, data.shape[0]))
    else:
        title += "\nno detection (full image)"

    fig, ax = plt.subplots(figsize=(5, 5))
    cutout = data[y_lo:y_hi, x_lo:x_hi]
    vmin, vmax = np.nanpercentile(cutout, [1, 99.8])
    ax.imshow(cutout, origin="lower", cmap="gray", vmin=vmin, vmax=vmax,
              extent=(x_lo - 0.5, x_hi - 0.5, y_lo - 0.5, y_hi - 0.5))
    ax.plot(expected_x, expected_y, "-", color=COLOR_EXPECTED, lw=2,
            label="expected (window)")
    ax.plot(expected_x[len(expected_x) // 2], expected_y[len(expected_y) // 2], "s",
            mfc="none", color=COLOR_EXPECTED, ms=8)
    if detection.ok:
        ax.plot(detection.x, detection.y, "+", color=COLOR_MEASURED, ms=14, mew=2,
                label="Gaussian fit" + (" (unsaturated wings)" if detection.n_saturated
                                        else ""))
    if detection.n_saturated:
        ax.plot(detection.sat_x, detection.sat_y, "x", color=COLOR_SATURATED, ms=10, mew=2,
                label=f"saturated-area centroid ({detection.n_saturated} px)")
    ax.set_xlim(x_lo - 0.5, x_hi - 0.5)
    ax.set_ylim(y_lo - 0.5, y_hi - 0.5)
    ax.set_xlabel("x [pix]")
    ax.set_ylabel("y [pix]")
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", help="folder containing the run directories")
    parser.add_argument("--run-pattern", default=DEFAULT_RUN_PATTERN,
                        help="glob for run directories inside data_dir (e.g. 'mars_*')")
    parser.add_argument("--image-subdir", default=DEFAULT_IMAGE_SUBDIR)
    parser.add_argument("--hk-subdir", default=DEFAULT_HK_SUBDIR)
    parser.add_argument("--fits-pattern", default=DEFAULT_FITS_PATTERN,
                        help="FITS file glob, searched recursively below --image-subdir")
    parser.add_argument("--camera", action="append", metavar="NAME",
                        help=f"only images whose header {KEY_INSTRUMENT} contains NAME "
                             "(case-insensitive, e.g. ASI585); repeat for several cameras; "
                             "default: all cameras, each processed separately")
    parser.add_argument("--hk-pattern", default=DEFAULT_HK_PATTERN)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--pdf", default=DEFAULT_PDF_NAME, help="PDF file name in --out-dir")

    parser.add_argument("--radec", nargs=2, type=float, metavar=("RA_DEG", "DEC_DEG"),
                        help=f"ICRS position of the source; required if the header {KEY_OBJECT} "
                             "is not a solar system body, ignored otherwise")
    parser.add_argument("--ephemeris", default="builtin",
                        help="astropy ephemeris: builtin, de440s, ... (JPL is more accurate)")

    parser.add_argument("--az-column", default=DEFAULT_AZ_COLUMN)
    parser.add_argument("--el-column", default=DEFAULT_EL_COLUMN)
    parser.add_argument("--az-cmd-column", default=DEFAULT_AZ_CMD_COLUMN)
    parser.add_argument("--el-cmd-column", default=DEFAULT_EL_CMD_COLUMN)
    parser.add_argument("--time-mode", choices=["auto", "timestamp", "doy"], default="auto",
                        help="how to get times from the pointing log")

    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--pixel-scale", type=float, default=DEFAULT_PIXEL_SCALE_ARCSEC,
                       help="[arcsec/pix] of the (binned) image")
    scale.add_argument("--focal-length", type=float,
                       help=f"[mm] compute pixel scale from {KEY_PIXEL_SIZE} x {KEY_BINNING}")
    parser.add_argument("--rotation", type=float, default=DEFAULT_ROTATION_DEG, help="[deg]")
    parser.add_argument("--flip-x", action="store_true", help="x pixel axis points to -Az")
    parser.add_argument("--flip-y", action="store_true", help="y pixel axis points to -El")
    parser.add_argument("--boresight", nargs=2, type=float, metavar=("X", "Y"),
                        help="boresight pixel (default: image centre)")
    parser.add_argument("--fit-plate", choices=PLATE_FIT_MODES, default="none",
                        help="camera model from the data: shift = boresight only (scale, "
                             "rotation, flips from options); similarity = scale, rotation, "
                             "boresight (mirror detected); affine = full 6-parameter fit")
    az_zero = parser.add_mutually_exclusive_group()
    az_zero.add_argument("--az-zero", type=float, default=0.0,
                         help="[deg] known azimuth zero error, logged - true azimuth (default 0)")
    az_zero.add_argument("--fit-az-zero", action="store_true",
                         help="fit the azimuth zero error together with --fit-plate; needs "
                              "detections at different elevations for a reliable result")
    parser.add_argument("--fit-scope",choices=("global", "run"), default="global",
                        help="one camera model per camera for all its runs (default) or one "
                             "per (run, camera)")

    parser.add_argument("--refraction", choices=REFRACTION_MODES, default="default",
                        help="default = typical weather (fyst_site.py); "
                             "hk = weather from housekeeping (not implemented yet); "
                             "none = no refraction. The wavelength is set by the camera "
                             f"(header {KEY_INSTRUMENT})")

    parser.add_argument("--snr-min", type=float, default=DETECTION_SNR_MIN)
    parser.add_argument("--background-sigma", type=float, default=BACKGROUND_SIGMA_PIX,
                        help="[pix] smoothing for the local background; clearly larger than "
                             "the source, smaller than the sky structure "
                             f"(default {BACKGROUND_SIGMA_PIX:g})")
    parser.add_argument("--fit-half-box", type=int, default=FIT_HALF_BOX_PIX,
                        help="[pix] half size of the fit cutout; enlarged automatically for "
                             "saturated sources")
    parser.add_argument("--saturation-level", type=float, metavar="ADU",
                        help="pixels at or above are saturated and left out of the fit "
                             f"(default: {SATURATION_THRESHOLD_FRACTION:g} x the full scale "
                             "of integer data, e.g. 250 for 8 bit; float data: not checked)")
    parser.add_argument("--cutouts", action="store_true",
                        help="also save a cutout PNG per image (out_dir/<run>/cutouts/)")
    parser.add_argument("--logfname", default=DEFAULT_LOGFNAME,
                        help=f"log file, appended (default {DEFAULT_LOGFNAME})")
    args = parser.parse_args()
    if args.fit_az_zero and args.fit_plate == "none":
        parser.error("--fit-az-zero needs --fit-plate shift, similarity or affine")
    if args.refraction == "hk":
        # TODO: read the weather once the format of the housekeeping file is known
        parser.error("--refraction hk is not implemented yet (weather file format unknown)")
    return args


def main():
    args = parse_args()
    log_script_start(args.logfname)
    os.makedirs(args.out_dir, exist_ok=True)
    runs = find_runs(args)
    cameras = list(dict.fromkeys(run.camera for run in runs))   # sorted, see find_runs

    # --- pass 1: measure all (run, camera) pairs ---
    run_datas, failed = {}, {}
    for run in runs:
        print(f"=== {run.run}  camera {run.camera} ===")
        try:
            run_datas[run.name] = measure_run(run, args, FYST_LOCATION)
        except Exception as error:  # noqa: BLE001 - keep going with the other runs
            traceback.print_exc()
            failed[run.name] = RunResult(run.name, error=f"{type(error).__name__}: {error}",
                                         run=run.run, camera=run.camera)

    # --radec is a single position: it cannot be right for several sources
    radec_sources = sorted({data.source_label for data in run_datas.values()
                            if data.body is None})
    if len(radec_sources) > 1:
        sys.exit(f"ERROR: --radec would be used for several sources: {radec_sources}. "
                 f"Select the runs of one source with --run-pattern")

    # --- camera model: one per camera for all its runs, unless per run is requested ---
    global_models = {}
    if args.fit_plate == "none" or args.fit_scope == "global":
        for camera in cameras:
            datas = [data for data in run_datas.values() if data.camera == camera]
            if not datas:
                continue
            points = [np.concatenate(arrays)
                      for arrays in zip(*(fit_points(data) for data in datas))]
            model = camera_model(args, datas[0].header, datas[0].image_shape, *points)
            global_models[camera] = model
            print(f"\nCamera {camera}: model {model.text}")
            print(f"  Azimuth zero (logged - true): {model.az_zero_text}")
            for note in model.notes:
                print(f"  NOTE: {note}")

    # --- pass 2: residuals, tables, PDF (runs grouped by camera) ---
    pdf_path = os.path.join(args.out_dir, args.pdf)
    csv_path = os.path.splitext(pdf_path)[0] + SUMMARY_CSV_SUFFIX
    run_results = []
    with PdfPages(pdf_path) as pdf:
        for camera in cameras:
            camera_results = []
            for run in (run for run in runs if run.camera == camera):
                print(f"=== {run.run}  camera {run.camera} ===")
                if run.name in failed:
                    run_result = failed[run.name]
                else:
                    run_data = run_datas[run.name]
                    model = global_models.get(camera)
                    if model is None:
                        model = camera_model(args, run_data.header, run_data.image_shape,
                                             *fit_points(run_data))
                    run_result = finalize_run(run_data, model, args)
                for note in run_result.notes:
                    print(f"  NOTE: {note}")
                if run_result.results is not None:
                    ok = np.asarray(run_result.results["detected"], dtype=bool)
                    print(f"  {np.sum(ok)}/{len(ok)} detected; camera model "
                          f"{run_result.camera_text}")
                    print(f"  residual dAz cosEl: "
                          f"{residual_summary(column(run_result.results, 'res_xi')[ok])}")
                    print(f"  residual dEl      : "
                          f"{residual_summary(column(run_result.results, 'res_eta')[ok])}")
                else:
                    print(f"  skipped: {run_result.error}")
                add_run_page(pdf, run_result)
                camera_results.append(run_result)
            if camera in global_models:
                add_summary_page(pdf, camera_results, global_models[camera], camera)
            run_results.extend(camera_results)
    write_summary_csv(run_results, csv_path)
    description_path = os.path.splitext(pdf_path)[0] + SUMMARY_DESCRIPTION_SUFFIX
    write_summary_descriptions(description_path)
    print(f"\nPDF: {pdf_path}\nSummary: {csv_path}\nSummary columns: {description_path}")


if __name__ == "__main__":
    main()
