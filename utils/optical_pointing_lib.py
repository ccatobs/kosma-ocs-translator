"""Shared code of the optical pointing camera scripts.

Used by optical_pointing_compare_source_position.py and optical_pointing_image_overview.py.

Sections:
    script log         command line of every call, appended to a log file
    directory layout  runs, recursive FITS search, grouping by camera (header INSTRUME)
    image I/O          FITS image + header, integer full scale, acquisition window
    saturation         saturated pixels and their connected areas
    source detection   local background, peak search, 2D Gaussian fit (saturated pixels
                       left out, saturated-area centroid as cross-check)
    ephemeris          solar system body lookup

Pixel convention: 0-based numpy indices, x = column, y = row.
"""

import fnmatch
import glob
import logging
import os
import re
import shlex
import sys
import time
from dataclasses import dataclass

import numpy as np
from astropy.coordinates import get_body, solar_system_ephemeris
from astropy.io import fits
from astropy.time import Time
from scipy.ndimage import gaussian_filter
from scipy.ndimage import label as label_regions
from scipy.optimize import curve_fit

# =============================================================================
# Constants
# =============================================================================

# --- Script log (command line only), as kosma-ocs-translator/utils/compare_data_timing.py ---
LOG_FORMAT_FILE = "%(asctime)s %(levelname)s : %(message)s"
LOG_FORMAT_STREAM = "%(levelname)s : %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

# --- Directory layout ---
DEFAULT_RUN_PATTERN = "*"          # run directories inside data_dir
DEFAULT_IMAGE_SUBDIR = "images"
DEFAULT_FITS_PATTERN = "*.fits"    # searched recursively below the image subdirectory
UNKNOWN_CAMERA = "unknown"         # camera name of images without INSTRUME
CAMERA_SLUG_PATTERN = r"[^A-Za-z0-9]+"  # replaced by "_" in output names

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
KEY_INSTRUMENT = "INSTRUME"        # camera model
KEY_GAIN = "GAIN"                  # camera gain setting (ZWO: units of 0.1 dB)
KEY_EXPTIME = "EXPTIME"            # [s] exposure time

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

# --- Saturated sources ---
SATURATION_THRESHOLD_FRACTION = 0.98  # of the integer full scale (250 of 255): pixels at or
                                      # above are excluded from the fit (non-linear near the top)
MIN_SATURATED_PIXELS = 4           # smaller saturated groups (hot pixels): still excluded from
                                   # the fit, but no saturated-area centroid
SATURATED_BOX_FACTOR = 3.0         # fit half box >= factor x radius of the saturated area
SATURATED_AMPLITUDE_GUESS = 2.0    # initial amplitude = factor x (threshold - background)
MAX_SATURATED_AREA_PIX = 20000     # larger saturated areas are sky, not a source: no fit
                                   # (Jupiter, radius ~15 px incl. seeing: ~700 px)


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


def camera_name(header):
    """Camera model from INSTRUME, UNKNOWN_CAMERA if missing."""
    return str(header.get(KEY_INSTRUMENT, "")).strip() or UNKNOWN_CAMERA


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


def run_directories(data_dir, run_pattern, image_subdir, exclude_patterns=None):
    """Run directories in data_dir; data_dir itself if it contains the image subdirectory.

    Runs whose directory name matches one of exclude_patterns (globs, e.g. 'mars_2026*')
    are left out and listed.
    """
    if os.path.isdir(os.path.join(data_dir, image_subdir)):
        return [data_dir]
    runs = []
    for run_dir in sorted(glob.glob(os.path.join(data_dir, run_pattern))):
        name = os.path.basename(os.path.normpath(run_dir))
        if any(fnmatch.fnmatch(name, pattern) for pattern in exclude_patterns or []):
            print(f"{name}: excluded (--exclude-run)")
            continue
        runs.append(run_dir)
    return runs


def find_fits_files(image_dir, fits_pattern):
    """All FITS files at any depth below image_dir (camera subfolders included)."""
    return glob.glob(os.path.join(image_dir, "**", fits_pattern), recursive=True)


# =============================================================================
# Image I/O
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


def robust_std(values):
    values = values[np.isfinite(values)]
    return MAD_TO_SIGMA * np.median(np.abs(values - np.median(values)))


# =============================================================================
# Saturation
# =============================================================================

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


# =============================================================================
# Source detection
# =============================================================================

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
    if area is not None and area[0].size > MAX_SATURATED_AREA_PIX:
        return Detection(snr=snr, fit_half_box=half_box, n_saturated=int(area[0].size))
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


def detect_source(data, smooth_sigma, background_sigma, half_box, snr_min, threshold,
                  saturation=None):
    """Most significant compact peak above the local background with a sane Gaussian fit.

    threshold [ADU]: saturation level (None: saturation not checked). A SaturationMap
    already computed for the same threshold can be passed to avoid computing it again.
    """
    if saturation is None:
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
# Ephemeris
# =============================================================================

def is_solar_system_body(name, obstime, location, ephemeris):
    """Whether astropy get_body knows the name (other errors, e.g. download, are raised)."""
    try:
        with solar_system_ephemeris.set(ephemeris):
            get_body(name, obstime, location)
    except KeyError:
        return False
    return True
