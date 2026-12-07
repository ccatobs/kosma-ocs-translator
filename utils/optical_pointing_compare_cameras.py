#!/usr/bin/env python3
"""Compare the two optical pointing cameras on the same source.

Directory layout as optical_pointing_compare_source_position.py:
    <data_dir>/<run>/images/**/*.fits   (searched recursively; camera = header INSTRUME)
No housekeeping data are needed. Every run must contain images of exactly two cameras
(select them with --camera if there are more). The images of the two cameras are paired
by time (closest window centres, at most --max-pair-dt apart).

For every pair:
  1. timing: the acquisition windows DATE-BEG..DATE-END of the two images are compared.
     The exposure itself (EXPTIME, ~1 ms) happens somewhere inside each window, so
       separated windows      -> the exposures are certainly not simultaneous
                                 (at least min_separation_s apart),
       overlapping windows    -> the exposures may or may not be simultaneous; only
                                 their largest possible separation (max_separation_s)
                                 is known.
  2. source detection as in the other optical pointing scripts
     (optical_pointing_lib.detect_source, saturated sources fitted on their wings).
  3. field of view: both images are drawn in sky offsets (dAz cos El, dEl) from the
     detected source, so the source is at (0, 0) in both. Pixel scale = header pixel
     size (XPIXSZ) x binning (XBINNING) / focal length; rotation and parity of each
     camera from CAMERA_ORIENTATION (plate fit of 2026-12-06), change with --orientation.
     The zoom panel overlays contours of the source of both cameras: with correct scales
     the two contours have the same size.

Output in --out-dir: a PDF (per run one timing page, then one page per image pair with
both sources detected) and <pdf name>_pairs.csv with one row per pair.
The command line of every call is appended to a log file (--logfname).

Example:
    python optical_pointing_compare_cameras.py data --out-dir camera_comparison
"""

import argparse
import os
import sys
import traceback
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.table import Table  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

from optical_pointing_lib import (  # noqa: E402
    BACKGROUND_SIGMA_PIX, DEFAULT_FITS_PATTERN, DEFAULT_IMAGE_SUBDIR, DEFAULT_RUN_PATTERN,
    DETECTION_SNR_MIN, FIT_HALF_BOX_PIX, KEY_BINNING, KEY_EXPTIME, KEY_PIXEL_SIZE,
    SATURATION_THRESHOLD_FRACTION, SMOOTH_SIGMA_PIX, camera_name, camera_selected,
    detect_source, find_fits_files, group_by_camera, log_script_start, read_image,
    read_image_header, read_time_window, run_directories, saturation_threshold)

# =============================================================================
# Constants
# =============================================================================

# --- Output ---
DEFAULT_OUT_DIR = "camera_comparison_results"
DEFAULT_PDF_NAME = "camera_comparison.pdf"
PAIRS_CSV_SUFFIX = "_pairs.csv"    # appended to the --pdf name without extension
DEFAULT_LOGFNAME = f"{os.path.splitext(os.path.basename(__file__))[0]}.log"

# --- Pairing of the images of the two cameras ---
N_CAMERAS = 2
MAX_PAIR_DT_S = 5.0                # [s] largest difference of the window centres of a pair

# --- Camera geometry ---
DEFAULT_FOCAL_LENGTH_MM = 660.0    # Pro APO AP 110/660, same optics for both cameras
# INSTRUME: (rotation [deg] = direction of the +x pixel axis on the sky from +Az towards
# +El, flipped = mirror image of the sky); plate fit of 2026-12-06 (bin 2, --fit-plate
# rotation, --fit-az-zero). Does not depend on the binning.
CAMERA_ORIENTATION = {
    "ZWO ASI585MM Pro": (173.2, True),
    "ZWO ASI294MM": (3.6, True),
}
ORIENTATION_SEPARATOR = "="        # --orientation CAMERA=ROTATION[,flipped|normal]
PARITY_SEPARATOR = ","
PARITY_FLIPPED = "flipped"
PARITY_NORMAL = "normal"

# --- Plotting ---
PAGE_SIZE_IN = (16.0, 10.0)        # [inch] landscape
FIGURE_DPI = 150
DISPLAY_PERCENTILES = (1.0, 99.9)  # [%] grey scale range of the full images
FULL_VIEW_MARGIN = 0.05            # fraction of the union of both fields added on each side
ZOOM_HALF_SIZE_ARCSEC = 150.0      # [arcsec] half size of the zoom panel around the source
CONTOUR_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)  # of (peak - background) in the zoom panel
IMAGE_CMAP = "gray"
OVERLAY_CMAP = "inferno"           # smaller field of view, drawn over the larger one
OVERLAY_ALPHA = 0.6
CAMERA_COLORS = ("#0072B2", "#D55E00")  # camera a, camera b (FOV outlines, contours, bars)
SOURCE_MARKER_COLOR = "#00FF00"
SOURCE_MARKER_GAP_FRACTION = 0.1   # inner end of the four bars, fraction of the axis span
                                   # (zoom: 30" from the source, outside Jupiter's disk)
SOURCE_MARKER_OUTER_FRACTION = 0.18  # outer end of the four bars, fraction of the axis span
SOURCE_MARKER_WIDTH = 1.5          # [pt] line width of the bars
BAR_HEIGHT = 0.35                  # timing page, per camera, in units of one pair
TIME_LABEL_FORMAT = "%H:%M:%S"

# --- Units ---
ARCSEC_PER_RAD = 206264.806
ARCSEC_PER_ARCMIN = 60.0
UM_PER_MM = 1000.0


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class ImageInfo:
    """One FITS file: header and acquisition window."""
    path: str
    camera: str
    header: object
    t_beg: float                   # [s] unix, DATE-BEG
    t_end: float                   # [s] unix, DATE-END

    @property
    def t_mid(self):
        return 0.5 * (self.t_beg + self.t_end)


@dataclass
class CameraGeometry:
    """Pixel -> sky offset of one camera, without the shift (source position)."""
    camera: str
    scale: float                   # [arcsec/pix] of the binned image
    rotation: float                # [deg]
    flipped: bool
    linear: np.ndarray             # 2x2, [dAz cos El, dEl] [arcsec] = linear @ [dx, dy] [pix]


@dataclass
class Measurement:
    """Image data, detection and geometry of one image."""
    info: ImageInfo
    data: np.ndarray
    detection: object              # optical_pointing_lib.Detection
    geometry: CameraGeometry


# =============================================================================
# Camera geometry
# =============================================================================

def parse_orientations(entries):
    """--orientation entries -> list of (camera selection, rotation [deg], flipped)."""
    orientations = []
    for entry in entries or []:
        camera, separator, value = entry.partition(ORIENTATION_SEPARATOR)
        if not separator:
            raise ValueError(f"--orientation {entry}: expected CAMERA{ORIENTATION_SEPARATOR}"
                             f"ROTATION[{PARITY_SEPARATOR}{PARITY_FLIPPED}]")
        rotation, _, parity = value.partition(PARITY_SEPARATOR)
        parity = parity.strip().lower() or PARITY_NORMAL
        if parity not in (PARITY_FLIPPED, PARITY_NORMAL):
            raise ValueError(f"--orientation {entry}: parity must be {PARITY_FLIPPED} or "
                             f"{PARITY_NORMAL}")
        orientations.append((camera, float(rotation), parity == PARITY_FLIPPED))
    return orientations


def orientation_for(camera, orientations):
    """(rotation [deg], flipped): first matching --orientation, else CAMERA_ORIENTATION."""
    for selection, rotation, flipped in orientations:
        if camera_selected(camera, [selection]):
            return rotation, flipped
    if camera in CAMERA_ORIENTATION:
        return CAMERA_ORIENTATION[camera]
    raise ValueError(f"no orientation for camera '{camera}': add it to CAMERA_ORIENTATION or "
                     f"give --orientation CAMERA{ORIENTATION_SEPARATOR}ROTATION"
                     f"{PARITY_SEPARATOR}{PARITY_FLIPPED}|{PARITY_NORMAL}")


def pixel_scale_from_header(header, focal_length_mm):
    """[arcsec/pix] from header pixel size x binning and the focal length."""
    pixel_size_um = float(header[KEY_PIXEL_SIZE]) * int(header.get(KEY_BINNING, 1))
    return ARCSEC_PER_RAD * pixel_size_um / (focal_length_mm * UM_PER_MM)


def linear_matrix(scale, rotation_deg, flipped):
    """scale x rotation x (mirror of the y axis if flipped); +x axis points to rotation_deg."""
    rot = np.deg2rad(rotation_deg)
    rotation = np.array([[np.cos(rot), -np.sin(rot)],
                         [np.sin(rot), np.cos(rot)]])
    return scale * rotation @ np.diag([1.0, -1.0 if flipped else 1.0])


def camera_geometry(header, args, orientations):
    camera = camera_name(header)
    scale = pixel_scale_from_header(header, args.focal_length)
    rotation, flipped = orientation_for(camera, orientations)
    return CameraGeometry(camera, scale, rotation, flipped,
                          linear_matrix(scale, rotation, flipped))


def affine_from_source(linear, x0, y0):
    """3x3 matrix: pixel (x, y) -> sky offset from the source at pixel (x0, y0)."""
    matrix = np.eye(3)
    matrix[:2, :2] = linear
    matrix[:2, 2] = -linear @ np.array([x0, y0])
    return matrix


def pixel_to_source_offset(linear, x0, y0, x, y):
    """Sky offset [units of linear] of pixel (x, y) from the source at (x0, y0)."""
    dx, dy = np.asarray(x) - x0, np.asarray(y) - y0
    return linear[0, 0] * dx + linear[0, 1] * dy, linear[1, 0] * dx + linear[1, 1] * dy


def fov_corners(linear, x0, y0, shape):
    """Sky offsets of the outer pixel corners (closed polygon, first corner = pixel 0,0)."""
    ny, nx = shape
    x = np.array([-0.5, nx - 0.5, nx - 0.5, -0.5, -0.5])
    y = np.array([-0.5, -0.5, ny - 0.5, ny - 0.5, -0.5])
    return pixel_to_source_offset(linear, x0, y0, x, y)


def fov_size_arcmin(geometry, shape):
    ny, nx = shape
    return (nx * geometry.scale / ARCSEC_PER_ARCMIN, ny * geometry.scale / ARCSEC_PER_ARCMIN)


# =============================================================================
# Images, pairing and timing
# =============================================================================

def read_image_info(path):
    header = read_image_header(path)
    t_beg, t_end = read_time_window(header)
    return ImageInfo(path, camera_name(header), header, t_beg.unix, t_end.unix)


def run_cameras(run_dir, args):
    """{camera: [ImageInfo sorted by time]} of the selected cameras of one run."""
    image_dir = os.path.join(run_dir, args.image_subdir)
    if not os.path.isdir(image_dir):
        return {}
    groups = group_by_camera(find_fits_files(image_dir, args.fits_pattern))
    cameras = {}
    for camera, paths in groups.items():
        if camera_selected(camera, args.camera):
            cameras[camera] = sorted((read_image_info(path) for path in paths),
                                     key=lambda info: info.t_mid)
    return cameras


def pair_images(images_a, images_b, max_dt):
    """Pairs (a, b): for every image a the b image with the closest window centre."""
    if not images_b:
        return []
    centres_b = np.array([info.t_mid for info in images_b])
    pairs = []
    for info_a in images_a:
        index = int(np.argmin(np.abs(centres_b - info_a.t_mid)))
        if abs(centres_b[index] - info_a.t_mid) <= max_dt:
            pairs.append((info_a, images_b[index]))
    return pairs


def pair_timing(info_a, info_b):
    """Timing of the two acquisition windows [s]; positive differences: b later than a."""
    overlap = min(info_a.t_end, info_b.t_end) - max(info_a.t_beg, info_b.t_beg)
    return {
        "start_diff_s": info_b.t_beg - info_a.t_beg,
        "end_diff_s": info_b.t_end - info_a.t_end,
        "window_a_s": info_a.t_end - info_a.t_beg,
        "window_b_s": info_b.t_end - info_b.t_beg,
        "overlap_s": overlap,
        "windows_overlap": bool(overlap > 0),
        "min_separation_s": max(0.0, -overlap),
        "max_separation_s": max(info_b.t_end - info_a.t_beg, info_a.t_end - info_b.t_beg),
    }


def utc_text(unix_time, time_format="%Y-%m-%dT%H:%M:%S.%f"):
    return np.datetime64(int(round(unix_time * 1e6)), "us").astype(object).strftime(time_format)


# =============================================================================
# Measurement
# =============================================================================

def measure_image(info, args, orientations):
    data, header, full_scale = read_image(info.path)
    threshold = saturation_threshold(args.saturation_level, full_scale)
    detection = detect_source(data, SMOOTH_SIGMA_PIX, args.background_sigma,
                              args.fit_half_box, args.snr_min, threshold)
    return Measurement(info, data, detection, camera_geometry(header, args, orientations))


def measurement_columns(measurement, suffix):
    """CSV columns of one image of a pair, names ending in _a or _b."""
    detection = measurement.detection
    geometry = measurement.geometry
    sigma_pix = np.sqrt(detection.sigma_x * detection.sigma_y)
    return {
        f"x_pix_{suffix}": detection.x,
        f"y_pix_{suffix}": detection.y,
        f"detected_{suffix}": bool(detection.ok),
        f"snr_{suffix}": detection.snr,
        f"n_saturated_pix_{suffix}": detection.n_saturated,
        f"sigma_arcsec_{suffix}": sigma_pix * geometry.scale,
        f"scale_arcsec_per_pix_{suffix}": geometry.scale,
    }


# =============================================================================
# Plotting
# =============================================================================

def display_range(data):
    return np.nanpercentile(data, DISPLAY_PERCENTILES)


def cutout(data, x0, y0, half_size_pix):
    """(cutout, x grid, y grid) around pixel (x0, y0), clipped at the image edges."""
    ny, nx = data.shape
    y_lo, y_hi = max(int(y0) - half_size_pix, 0), min(int(y0) + half_size_pix + 1, ny)
    x_lo, x_hi = max(int(x0) - half_size_pix, 0), min(int(x0) + half_size_pix + 1, nx)
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    return data[y_lo:y_hi, x_lo:x_hi], xx, yy


def zoom_half_size_pix(geometry):
    return int(np.ceil(ZOOM_HALF_SIZE_ARCSEC / geometry.scale)) + 2


def draw_image(ax, measurement, unit_arcsec, vmin, vmax, cmap, alpha):
    """Image in sky offsets from the source [unit_arcsec], source at (0, 0)."""
    detection = measurement.detection
    linear = measurement.geometry.linear / unit_arcsec
    transform = Affine2D(affine_from_source(linear, detection.x, detection.y)) + ax.transData
    ny, nx = measurement.data.shape
    ax.imshow(measurement.data, origin="lower", extent=(-0.5, nx - 0.5, -0.5, ny - 0.5),
              cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha, interpolation="nearest",
              transform=transform)


def draw_fov(ax, measurement, unit_arcsec, color):
    """Outline of the field of view; dot at the corner of pixel (0, 0)."""
    detection = measurement.detection
    linear = measurement.geometry.linear / unit_arcsec
    xi, eta = fov_corners(linear, detection.x, detection.y, measurement.data.shape)
    ax.plot(xi, eta, color=color, lw=1.5)
    ax.plot(xi[0], eta[0], "o", color=color, ms=6)


def full_view_limits(measurements):
    """Axis limits [arcmin] containing the fields of view of all measurements."""
    corners = [fov_corners(m.geometry.linear / ARCSEC_PER_ARCMIN, m.detection.x,
                           m.detection.y, m.data.shape) for m in measurements]
    xi = np.concatenate([c[0] for c in corners])
    eta = np.concatenate([c[1] for c in corners])
    margin = FULL_VIEW_MARGIN * max(np.ptp(xi), np.ptp(eta))
    return ((xi.min() - margin, xi.max() + margin), (eta.min() - margin, eta.max() + margin))


def style_sky_axes(ax, limits, unit_name):
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    ax.set_aspect("equal")
    ax.set_xlabel(f"dAz cos El from source [{unit_name}]")
    ax.set_ylabel(f"dEl from source [{unit_name}]")
    draw_source_marker(ax, limits)


def draw_source_marker(ax, limits):
    """Four bars pointing at the source at (0, 0), open in the centre so the source stays
    visible; sizes relative to the axis span."""
    span = max(np.ptp(limits[0]), np.ptp(limits[1]))
    inner, outer = SOURCE_MARKER_GAP_FRACTION * span, SOURCE_MARKER_OUTER_FRACTION * span
    for direction_x, direction_y in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.plot([direction_x * inner, direction_x * outer],
                [direction_y * inner, direction_y * outer],
                color=SOURCE_MARKER_COLOR, lw=SOURCE_MARKER_WIDTH, solid_capstyle="butt")


def camera_title(measurement):
    detection = measurement.detection
    geometry = measurement.geometry
    width, height = fov_size_arcmin(geometry, measurement.data.shape)
    parity = PARITY_FLIPPED if geometry.flipped else PARITY_NORMAL
    return (f"{geometry.camera}: {os.path.basename(measurement.info.path)}\n"
            f"{geometry.scale:.3f}\"/pix, rotation {geometry.rotation:.1f} deg ({parity}), "
            f"FOV {width:.1f}' x {height:.1f}'\n"
            f"source pixel ({detection.x:.1f}, {detection.y:.1f}), "
            f"sigma {np.sqrt(detection.sigma_x * detection.sigma_y) * geometry.scale:.1f}\"")


def draw_contours(ax, measurement, color):
    """Contours of the source at CONTOUR_FRACTIONS of (peak - background), in arcsec."""
    detection = measurement.detection
    linear = measurement.geometry.linear
    data, xx, yy = cutout(measurement.data, detection.x, detection.y,
                          zoom_half_size_pix(measurement.geometry))
    background, peak = np.nanmedian(data), np.nanmax(data)
    if not peak > background:
        return
    xi, eta = pixel_to_source_offset(linear, detection.x, detection.y, xx, yy)
    levels = background + np.array(CONTOUR_FRACTIONS) * (peak - background)
    ax.contour(xi, eta, data, levels=levels, colors=color, linewidths=1.0)


def add_pair_page(pdf, run, measurements, timing):
    """Both full fields, their overlay and a zoom with the source contours of both."""
    fig, axes = plt.subplots(2, 2, figsize=PAGE_SIZE_IN)
    limits = full_view_limits(measurements)

    for ax, measurement, color in zip(axes[0], measurements, CAMERA_COLORS):
        draw_image(ax, measurement, ARCSEC_PER_ARCMIN, *display_range(measurement.data),
                   IMAGE_CMAP, 1.0)
        draw_fov(ax, measurement, ARCSEC_PER_ARCMIN, color)
        style_sky_axes(ax, limits, "arcmin")
        ax.set_title(camera_title(measurement), fontsize=8, color=color)

    # overlay: larger field of view below, the smaller one on top
    ax = axes[1, 0]
    by_area = sorted(measurements, key=lambda m: -np.prod(fov_size_arcmin(m.geometry,
                                                                           m.data.shape)))
    for measurement, cmap, alpha in zip(by_area, (IMAGE_CMAP, OVERLAY_CMAP),
                                        (1.0, OVERLAY_ALPHA)):
        draw_image(ax, measurement, ARCSEC_PER_ARCMIN, *display_range(measurement.data),
                   cmap, alpha)
    for measurement, color in zip(measurements, CAMERA_COLORS):
        draw_fov(ax, measurement, ARCSEC_PER_ARCMIN, color)
    style_sky_axes(ax, limits, "arcmin")
    ax.set_title(f"overlay ({by_area[1].geometry.camera} in colour on top); "
                 f"dot = corner of pixel (0, 0)", fontsize=8)

    # zoom: first camera in grey, contours of both
    ax = axes[1, 1]
    first = measurements[0]
    data, _, _ = cutout(first.data, first.detection.x, first.detection.y,
                        zoom_half_size_pix(first.geometry))
    draw_image(ax, first, 1.0, np.nanmin(data), np.nanmax(data), IMAGE_CMAP, 1.0)
    for measurement, color in zip(measurements, CAMERA_COLORS):
        draw_contours(ax, measurement, color)
    zoom = (-ZOOM_HALF_SIZE_ARCSEC, ZOOM_HALF_SIZE_ARCSEC)
    style_sky_axes(ax, (zoom, zoom), "arcsec")
    handles = [Line2D([], [], color=color, label=m.geometry.camera)
               for m, color in zip(measurements, CAMERA_COLORS)]
    ax.legend(handles=handles, fontsize=8, loc="upper right")
    ax.set_title(f"zoom: contours at {', '.join(f'{f:g}' for f in CONTOUR_FRACTIONS)} of the "
                 f"peak above background\n(same size with correct pixel scales)", fontsize=8)

    overlap = (f"windows overlap {timing['overlap_s']:.3f} s" if timing["windows_overlap"]
               else f"windows separated by {timing['min_separation_s']:.3f} s")
    fig.suptitle(f"{run}   {utc_text(measurements[0].info.t_mid)} UTC   "
                 f"start difference {timing['start_diff_s']:+.3f} s, {overlap}, "
                 f"max separation {timing['max_separation_s']:.3f} s", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig, dpi=FIGURE_DPI)
    plt.close(fig)


def timing_summary_lines(cameras, rows):
    start_diff = np.array([row["start_diff_s"] for row in rows])
    max_separation = np.array([row["max_separation_s"] for row in rows])
    min_separation = np.array([row["min_separation_s"] for row in rows])
    n_overlap = sum(row["windows_overlap"] for row in rows)
    exptimes = {camera: sorted({row[f"exptime_s_{suffix}"] for row in rows})
                for camera, suffix in zip(cameras, ("a", "b"))}
    lines = [
        f"a = {cameras[0]}",
        f"b = {cameras[1]}",
        f"pairs: {len(rows)}",
        f"EXPTIME a: {exptimes[cameras[0]]} s",
        f"EXPTIME b: {exptimes[cameras[1]]} s",
        "",
        "DATE-BEG b - a [s]:",
        f"  mean {start_diff.mean():+.3f}, min {start_diff.min():+.3f}, "
        f"max {start_diff.max():+.3f}",
        f"windows overlap in {n_overlap} of {len(rows)} pairs",
        "  -> simultaneous exposure possible, not proven" if n_overlap else
        "  -> exposures never simultaneous",
        f"min. possible separation: {min_separation.min():.3f} .. {min_separation.max():.3f} s",
        f"max. possible separation: {max_separation.min():.3f} .. {max_separation.max():.3f} s",
    ]
    return lines


def add_timing_page(pdf, run, cameras, rows):
    """Acquisition windows of both cameras per pair, relative to DATE-BEG of camera a."""
    fig, (ax, ax_text) = plt.subplots(1, 2, figsize=PAGE_SIZE_IN,
                                      gridspec_kw={"width_ratios": (2, 1)})
    for index, row in enumerate(rows):
        for offset, suffix, color in ((-0.5 * BAR_HEIGHT, "a", CAMERA_COLORS[0]),
                                      (0.5 * BAR_HEIGHT, "b", CAMERA_COLORS[1])):
            start = row["start_diff_s"] if suffix == "b" else 0.0
            ax.barh(index + offset, row[f"window_{suffix}_s"], left=start, height=BAR_HEIGHT,
                    color=color, alpha=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([utc_text(row["t_beg_a_unix"], TIME_LABEL_FORMAT) for row in rows],
                       fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel(f"time since DATE-BEG of {cameras[0]} [s]")
    ax.set_ylabel("pair (DATE-BEG of a, UTC)")
    ax.legend(handles=[Line2D([], [], color=color, lw=6, label=f"{suffix}: {camera}")
                       for camera, suffix, color in zip(cameras, ("a", "b"), CAMERA_COLORS)],
              fontsize=8, loc="lower right")
    ax.set_title("acquisition windows DATE-BEG..DATE-END "
                 "(the ~1 ms exposure is somewhere inside)", fontsize=10)
    ax_text.axis("off")
    ax_text.text(0.0, 1.0, "\n".join(timing_summary_lines(cameras, rows)), va="top",
                 family="monospace", fontsize=9, transform=ax_text.transAxes)
    fig.suptitle(f"{run}: timing of the two cameras")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


# =============================================================================
# Processing of one run
# =============================================================================

def process_run(pdf, run_dir, args, orientations):
    """Timing page and pair pages of one run; returns the CSV rows."""
    run = os.path.basename(os.path.normpath(run_dir))
    images = run_cameras(run_dir, args)
    if len(images) != N_CAMERAS:
        print(f"WARNING: {run}: {len(images)} camera(s) {sorted(images)}, need {N_CAMERAS} "
              f"(select with --camera), skipped")
        return []
    cameras = sorted(images)
    pairs = pair_images(images[cameras[0]], images[cameras[1]], args.max_pair_dt)
    print(f"{run}: {len(pairs)} pair(s) of '{cameras[0]}' ({len(images[cameras[0]])} images) "
          f"and '{cameras[1]}' ({len(images[cameras[1]])} images)")
    if not pairs:
        return []

    # timing from the headers only, so the timing page comes first
    rows = [timing_row(run, cameras, info_a, info_b) for info_a, info_b in pairs]
    add_timing_page(pdf, run, cameras, rows)
    for line in timing_summary_lines(cameras, rows):
        print(f"  {line}")

    # one pair at a time in memory
    for (info_a, info_b), row in zip(pairs, rows):
        measurements = (measure_image(info_a, args, orientations),
                        measure_image(info_b, args, orientations))
        row.update(measurement_columns(measurements[0], "a"))
        row.update(measurement_columns(measurements[1], "b"))
        detected = all(m.detection.ok for m in measurements)
        print(f"  {row['file_a']} / {row['file_b']}: start b-a {row['start_diff_s']:+.3f} s, "
              f"overlap {row['overlap_s']:+.3f} s, "
              + (f"source a ({row['x_pix_a']:.1f}, {row['y_pix_a']:.1f}) "
                 f"{row['sigma_arcsec_a']:.1f}\", b ({row['x_pix_b']:.1f}, "
                 f"{row['y_pix_b']:.1f}) {row['sigma_arcsec_b']:.1f}\"" if detected
                 else "source not detected in both images: no FOV page"))
        if detected:
            add_pair_page(pdf, run, measurements, row)
    return rows


def timing_row(run, cameras, info_a, info_b):
    """CSV row of one pair with the header values and the timing."""
    return {"run": run, "camera_a": cameras[0], "camera_b": cameras[1],
            "file_a": os.path.basename(info_a.path), "file_b": os.path.basename(info_b.path),
            "date_beg_a": utc_text(info_a.t_beg), "date_end_a": utc_text(info_a.t_end),
            "date_beg_b": utc_text(info_b.t_beg), "date_end_b": utc_text(info_b.t_end),
            "t_beg_a_unix": info_a.t_beg,
            "exptime_s_a": float(info_a.header.get(KEY_EXPTIME, np.nan)),
            "exptime_s_b": float(info_b.header.get(KEY_EXPTIME, np.nan)),
            **pair_timing(info_a, info_b)}


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", help="folder containing the run directories")
    parser.add_argument("--run-pattern", default=DEFAULT_RUN_PATTERN,
                        help="glob for run directories inside data_dir (e.g. 'jupiter_*')")
    parser.add_argument("--exclude-run", action="extend", nargs="+", metavar="PATTERN",
                        help="leave out run directories whose name matches a PATTERN (glob)")
    parser.add_argument("--image-subdir", default=DEFAULT_IMAGE_SUBDIR)
    parser.add_argument("--fits-pattern", default=DEFAULT_FITS_PATTERN,
                        help="FITS file glob, searched recursively below --image-subdir")
    parser.add_argument("--camera", action="append", metavar="NAME",
                        help="only images whose header INSTRUME contains NAME "
                             "(case-insensitive); repeat for the two cameras")
    parser.add_argument("--max-pair-dt", type=float, default=MAX_PAIR_DT_S, metavar="S",
                        help=f"[s] largest time difference of a pair (default {MAX_PAIR_DT_S:g})")
    parser.add_argument("--focal-length", type=float, default=DEFAULT_FOCAL_LENGTH_MM,
                        metavar="MM", help="focal length of the camera optics "
                                           f"(default {DEFAULT_FOCAL_LENGTH_MM:g})")
    parser.add_argument("--orientation", action="append", metavar="CAMERA=DEG[,flipped]",
                        help="rotation of the +x pixel axis on the sky (from +Az towards +El) "
                             "and parity of a camera (CAMERA: part of INSTRUME), overrides "
                             "CAMERA_ORIENTATION; e.g. ASI585=173.2,flipped. Use "
                             "CAMERA=0,normal to draw the camera in its own pixel axes")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--pdf", default=DEFAULT_PDF_NAME, help="PDF file name in --out-dir")
    parser.add_argument("--saturation-level", type=float, metavar="ADU",
                        help="pixels at or above are saturated (default: "
                             f"{SATURATION_THRESHOLD_FRACTION:g} x the full scale of integer "
                             "data, e.g. 250 for 8 bit)")
    parser.add_argument("--snr-min", type=float, default=DETECTION_SNR_MIN)
    parser.add_argument("--background-sigma", type=float, default=BACKGROUND_SIGMA_PIX,
                        help="[pix] smoothing for the local background of the detection")
    parser.add_argument("--fit-half-box", type=int, default=FIT_HALF_BOX_PIX)
    parser.add_argument("--logfname", default=DEFAULT_LOGFNAME,
                        help=f"log file, appended (default {DEFAULT_LOGFNAME})")
    return parser.parse_args()


def main():
    args = parse_args()
    log_script_start(args.logfname)
    try:
        orientations = parse_orientations(args.orientation)
    except ValueError as error:
        sys.exit(f"ERROR: {error}")
    os.makedirs(args.out_dir, exist_ok=True)
    pdf_path = os.path.join(args.out_dir, args.pdf)

    rows = []
    with PdfPages(pdf_path) as pdf:
        for run_dir in run_directories(args.data_dir, args.run_pattern, args.image_subdir,
                                       args.exclude_run):
            try:
                rows.extend(process_run(pdf, run_dir, args, orientations))
            except Exception:  # noqa: BLE001 - keep going with the other runs
                print(f"ERROR in {run_dir}:")
                traceback.print_exc()
    if not rows:
        sys.exit(f"No image pairs found in {args.data_dir}")

    csv_path = os.path.splitext(pdf_path)[0] + PAIRS_CSV_SUFFIX
    Table(rows=rows, names=list(rows[0])).write(csv_path, format="ascii.csv", overwrite=True)
    print(f"\nPDF: {pdf_path}\nPairs: {csv_path}")


if __name__ == "__main__":
    main()
