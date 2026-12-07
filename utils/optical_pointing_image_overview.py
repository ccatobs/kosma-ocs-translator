#!/usr/bin/env python3
"""Overview of camera settings, sky brightness and detection for all optical pointing images.

Shows how gain, exposure time, source, number of saturated pixels and the detection
depend on the time relative to sunrise, to choose the gain and exposure time and to
see how long bright sources (Mars, Jupiter) can still be observed after sunrise.
No pointing log is needed: every FITS image is used, also of runs without hk/.

Directory layout as optical_pointing_compare_source_position.py:
    <data_dir>/<run>/images/**/*.fits   (searched recursively; camera = header INSTRUME)

Per image:
  - header: camera (INSTRUME), source (OBJECT), gain (GAIN), exposure time (EXPTIME)
  - sky background: median of the image [ADU and % of the integer full scale]
  - saturated pixels in the whole image (same level as the source fit, --saturation-level)
  - detection as in the source position script (Gaussian fit, saturated core left out).
    "detected" only means a compact source was found; without the pointing log it is
    not checked that it is the target.
  - sun altitude at the FYST site, twilight phase, minutes from the nearest sunrise and
    sunset (sunrise/sunset: geometric sun altitude -0.833 deg)
  - source elevation and angular distance to the sun (solar system bodies only)
  - effective exposure = EXPTIME x 10^(GAIN x GAIN_DB_PER_UNIT / 20), i.e. the exposure
    time at gain 0 with the same signal (ZWO gain: 0.1 dB per unit). The sky level per
    effective exposure compares the sky brightness independent of the settings
    (camera offset / dark level not subtracted).

Outcome per image (in this order):
    field saturated   >= FIELD_SATURATED_FRACTION of the pixels saturated
    saturated core    detected, the source core saturated (fit to the wings)
    detected          detected, not saturated
    not detected

Output (in --out-dir):
    <name>.pdf            per (camera, source): quantities vs minutes from sunrise,
                          settings vs time, gain vs exposure time; then the settings table
    <name>_images.csv     one row per image
    <name>_settings.csv   one row per (camera, source, phase, gain, exposure time)

Example:
    python optical_pointing_image_overview.py data --run-pattern 'jupiter_*' --out-dir overview
"""

import argparse
import os
import sys
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from astropy.coordinates import (AltAz, get_body, get_sun,  # noqa: E402
                                 solar_system_ephemeris)
from astropy.table import Table  # noqa: E402
from astropy.time import Time  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

# fyst_site.py is in the repository root, also found if the package is not installed
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fyst_site import FYST_LOCATION  # noqa: E402
from optical_pointing_lib import (  # noqa: E402
    BACKGROUND_SIGMA_PIX, DEFAULT_FITS_PATTERN, DEFAULT_IMAGE_SUBDIR, DEFAULT_RUN_PATTERN,
    DETECTION_SNR_MIN, FIT_HALF_BOX_PIX, KEY_EXPTIME, KEY_GAIN,
    SATURATION_THRESHOLD_FRACTION, SMOOTH_SIGMA_PIX, camera_name, camera_selected,
    detect_source, find_fits_files, is_solar_system_body, log_script_start, read_header_info,
    read_image, read_time_window, robust_std, run_directories, saturation_map,
    saturation_threshold)

# =============================================================================
# Constants (site location: fyst_site.py)
# =============================================================================

# --- Output ---
DEFAULT_OUT_DIR = "image_overview_results"
DEFAULT_PDF_NAME = "image_overview.pdf"
IMAGES_CSV_SUFFIX = "_images.csv"      # appended to the --pdf name without extension
SETTINGS_CSV_SUFFIX = "_settings.csv"
DEFAULT_LOGFNAME = f"{os.path.splitext(os.path.basename(__file__))[0]}.log"

# --- Camera settings ---
GAIN_DB_PER_UNIT = 0.1             # [dB] per GAIN unit (ZWO documentation: gain axis "unit 0.1dB")
MS_PER_S = 1000.0

# --- Outcome per image ---
FIELD_SATURATED_FRACTION = 0.5     # saturated pixel fraction above which the field is lost
OUTCOME_FIELD_SATURATED = "field saturated"
OUTCOME_SATURATED_CORE = "saturated core"
OUTCOME_DETECTED = "detected"
OUTCOME_NOT_DETECTED = "not detected"
USABLE_OUTCOMES = (OUTCOME_DETECTED, OUTCOME_SATURATED_CORE)   # position measurable
# (outcome, colour, marker): status colours, the marker also carries the outcome
OUTCOME_STYLES = (
    (OUTCOME_DETECTED, "#0aac23", "o"),
    (OUTCOME_SATURATED_CORE, "#fbb315", "D"),
    (OUTCOME_FIELD_SATURATED, "#f18a59", "s"),
    (OUTCOME_NOT_DETECTED, "#dc3c3d", "X"),
)

# --- Sun ---
SUNRISE_ALT_DEG = -0.833           # [deg] geometric sun altitude at sunrise/sunset
CIVIL_TWILIGHT_ALT_DEG = -6.0
NAUTICAL_TWILIGHT_ALT_DEG = -12.0
ASTRONOMICAL_TWILIGHT_ALT_DEG = -18.0
SUN_GRID_STEP_S = 120.0            # [s] sampling of the sun altitude to find sunrise/sunset
SUN_RATE_STEP_S = 60.0             # [s] step to decide whether the sun rises or sets
SUN_EVENT_MERGE_S = 3600.0         # [s] events closer than this are the same event
SECONDS_PER_DAY = 86400.0
SECONDS_PER_MINUTE = 60.0
# phases in the order of the settings table
PHASE_ORDER = ("night", "morning astronomical twilight", "morning nautical twilight",
               "morning civil twilight", "day", "evening civil twilight",
               "evening nautical twilight", "evening astronomical twilight")

# --- Plotting ---
PAGE_SIZE_IN = (16.0, 10.0)        # [inch] landscape
COLOR_INK = "#191919"
COLOR_INK_SECONDARY = "#666666"
COLOR_GRID = "#e7e7e7"
COLOR_AXIS = "#c2c2c2"
COLOR_SUNRISE = "#666666"
MARKER_SIZE = 6                    # [pt]
MARKER_EDGE_COLOR = "white"        # ring separating overlapping markers
MARKER_EDGE_WIDTH = 0.6
SYMLOG_LINTHRESH_PERCENT = 0.01    # [%] linear range of the saturated-pixel axis
# (images CSV column, y label, y scale) of the panels vs minutes from sunrise
TIME_PANELS = (
    ("background_percent", "sky background median [% of full scale]", "linear"),
    ("saturated_percent", "saturated pixels [% of image]", "symlog"),
    ("sky_rate", "sky level / effective exposure\n[ADU per ms at gain 0]", "log"),
    ("snr", "S/N of the most significant peak", "log"),
)
TABLE_ROWS_PER_PAGE = 28
TABLE_FONT_SIZE = 7
SETTINGS_TABLE_COLUMNS = (         # (settings CSV column, table heading)
    ("camera", "camera"), ("source", "source"), ("phase", "phase"),
    ("gain", "gain"), ("exptime_ms", "exp. time\n[ms]"), ("n_images", "images"),
    (OUTCOME_DETECTED, "detected"), (OUTCOME_SATURATED_CORE, "saturated\ncore"),
    (OUTCOME_FIELD_SATURATED, "field\nsaturated"), (OUTCOME_NOT_DETECTED, "not\ndetected"),
    ("background_percent_median", "background\nmedian [%]"),
    ("snr_median", "S/N\nmedian"),
    ("minutes_from_sunrise_min", "min from\nsunrise, first"),
    ("minutes_from_sunrise_max", "min from\nsunrise, last"),
)


# =============================================================================
# Camera settings
# =============================================================================

def header_float(header, key):
    """Header value as float, NaN if missing or not a number."""
    try:
        return float(header[key])
    except (KeyError, TypeError, ValueError):
        return np.nan


def effective_exposure_ms(exptime_s, gain):
    """[ms] exposure time at gain 0 giving the same signal."""
    return exptime_s * MS_PER_S * 10.0 ** (gain * GAIN_DB_PER_UNIT / 20.0)


def classify_outcome(saturated_fraction, detection):
    if saturated_fraction >= FIELD_SATURATED_FRACTION:
        return OUTCOME_FIELD_SATURATED
    if detection.ok and detection.n_saturated:
        return OUTCOME_SATURATED_CORE
    if detection.ok:
        return OUTCOME_DETECTED
    return OUTCOME_NOT_DETECTED


# =============================================================================
# Per image measurement
# =============================================================================

def measure_image(path, run, image_dir, args):
    """One row of the images table (without the sun and source position)."""
    data, header, full_scale = read_image(path)
    camera = camera_name(header)
    if not camera_selected(camera, args.camera):
        return None
    t_beg, t_end = read_time_window(header)
    threshold = saturation_threshold(args.saturation_level, full_scale)
    saturation = saturation_map(data, threshold)
    n_saturated = int(np.sum(saturation.mask)) if saturation is not None else 0
    saturated_fraction = n_saturated / data.size
    detection = detect_source(data, SMOOTH_SIGMA_PIX, args.background_sigma,
                              args.fit_half_box, args.snr_min, threshold, saturation)

    gain = header_float(header, KEY_GAIN)
    exptime_s = header_float(header, KEY_EXPTIME)
    effective_ms = effective_exposure_ms(exptime_s, gain)
    background = float(np.nanmedian(data))
    scale = full_scale if full_scale else np.nan
    info = read_header_info(header)
    return {
        "run": run,
        "camera": camera,
        "file": os.path.relpath(path, image_dir),
        "source": info["object"].lower(),
        "time_utc": Time((t_beg.unix + t_end.unix) / 2.0, format="unix", scale="utc").isot,
        "gain": gain,
        "exptime_ms": exptime_s * MS_PER_S,
        "effective_exposure_ms": effective_ms,
        "full_scale_adu": scale,
        "saturation_adu": np.nan if threshold is None else threshold,
        "background_adu": background,
        "background_percent": 100.0 * background / scale,
        "noise_adu": float(robust_std(data)),
        "saturated_pixels": n_saturated,
        "saturated_percent": 100.0 * saturated_fraction,
        "outcome": classify_outcome(saturated_fraction, detection),
        "snr": detection.snr,
        "x_pix": detection.x,
        "y_pix": detection.y,
        "source_saturated_pixels": detection.n_saturated,
        "source_amplitude_adu": detection.amplitude,
        "sky_rate": background / effective_ms,
        "source_rate": detection.amplitude / effective_ms,
        "header_warning": info["warning"],
    }


def collect_images(args):
    """Rows of all images (camera selection applied); unreadable images are reported."""
    rows = []
    for run_dir in run_directories(args.data_dir, args.run_pattern, args.image_subdir,
                                   args.exclude_run):
        image_dir = os.path.join(run_dir, args.image_subdir)
        if not os.path.isdir(image_dir):
            continue
        run = os.path.basename(os.path.normpath(run_dir))
        paths = sorted(find_fits_files(image_dir, args.fits_pattern))
        print(f"=== {run}: {len(paths)} image(s) ===")
        for path in paths:
            try:
                row = measure_image(path, run, image_dir, args)
            except Exception:  # noqa: BLE001 - keep going with the other images
                print(f"  {os.path.relpath(path, image_dir)}: cannot be processed")
                traceback.print_exc()
                continue
            if row is None:
                continue
            print(f"  {row['file']}: {row['camera']}  {row['source']}  gain {row['gain']:g}  "
                  f"exp {row['exptime_ms']:g} ms  background {row['background_percent']:.1f} %  "
                  f"saturated {row['saturated_percent']:.3g} %  -> {row['outcome']}")
            rows.append(row)
    if not rows:
        sys.exit(f"No images found below {args.data_dir}")
    return Table(rows=rows)


# =============================================================================
# Sun and source position
# =============================================================================

def sun_altitude(times, location):
    """[deg] geometric altitude of the sun."""
    return get_sun(times).transform_to(AltAz(obstime=times, location=location)).alt.deg


def merge_events(times):
    """Sorted event times with duplicates (from overlapping search grids) removed."""
    merged = []
    for value in sorted(times):
        if not merged or value - merged[-1] > SUN_EVENT_MERGE_S:
            merged.append(value)
    return np.array(merged)


def sun_events(unix_times, location):
    """(sunrises, sunsets) as unix times, for the day before to the day after each image."""
    rises, sets = [], []
    for day in np.unique(np.floor(unix_times / SECONDS_PER_DAY)):
        grid = np.arange((day - 1.0) * SECONDS_PER_DAY, (day + 2.0) * SECONDS_PER_DAY,
                         SUN_GRID_STEP_S)
        height = sun_altitude(Time(grid, format="unix", scale="utc"), location) - SUNRISE_ALT_DEG
        for idx in np.flatnonzero(np.sign(height[:-1]) != np.sign(height[1:])):
            crossing = grid[idx] - height[idx] * SUN_GRID_STEP_S / (height[idx + 1] - height[idx])
            (rises if height[idx + 1] > height[idx] else sets).append(crossing)
    return merge_events(rises), merge_events(sets)


def minutes_from_nearest(unix_times, events):
    """[min] time since the nearest event (negative: before it); NaN without events."""
    if events.size == 0:
        return np.full(unix_times.size, np.nan)
    nearest = events[np.argmin(np.abs(unix_times[:, None] - events[None, :]), axis=1)]
    return (unix_times - nearest) / SECONDS_PER_MINUTE


def twilight_phase(sun_alt_deg, rising):
    if sun_alt_deg >= SUNRISE_ALT_DEG:
        return "day"
    if sun_alt_deg < ASTRONOMICAL_TWILIGHT_ALT_DEG:
        return "night"
    if sun_alt_deg >= CIVIL_TWILIGHT_ALT_DEG:
        kind = "civil"
    elif sun_alt_deg >= NAUTICAL_TWILIGHT_ALT_DEG:
        kind = "nautical"
    else:
        kind = "astronomical"
    return f"{'morning' if rising else 'evening'} {kind} twilight"


def angular_distance_deg(az1, el1, az2, el2):
    """[deg] great-circle distance between two Az/El positions [deg]."""
    az1, el1, az2, el2 = (np.deg2rad(value) for value in (az1, el1, az2, el2))
    cos_d = np.sin(el1) * np.sin(el2) + np.cos(el1) * np.cos(el2) * np.cos(az1 - az2)
    return np.rad2deg(np.arccos(np.clip(cos_d, -1.0, 1.0)))


def add_sun_and_source(table, location, ephemeris):
    """Add sun altitude, phase, minutes from sunrise/sunset, source El and sun distance."""
    times = Time(list(table["time_utc"]), scale="utc")
    unix = times.unix
    frame = AltAz(obstime=times, location=location)
    sun = get_sun(times).transform_to(frame)
    later = Time(unix + SUN_RATE_STEP_S, format="unix", scale="utc")
    rising = sun_altitude(later, location) > sun.alt.deg
    sunrises, sunsets = sun_events(unix, location)

    table["sun_alt_deg"] = sun.alt.deg
    table["phase"] = [twilight_phase(alt, up) for alt, up in zip(sun.alt.deg, rising)]
    table["minutes_from_sunrise"] = minutes_from_nearest(unix, sunrises)
    table["minutes_from_sunset"] = minutes_from_nearest(unix, sunsets)

    source_el = np.full(len(table), np.nan)
    sun_distance = np.full(len(table), np.nan)
    for name in np.unique(table["source"]):
        rows = np.flatnonzero(table["source"] == name)
        if not name or not is_solar_system_body(name, times[rows[0]], location, ephemeris):
            continue
        with solar_system_ephemeris.set(ephemeris):
            body = get_body(name, times[rows], location).transform_to(
                AltAz(obstime=times[rows], location=location))
        source_el[rows] = body.alt.deg
        sun_distance[rows] = angular_distance_deg(body.az.deg, body.alt.deg,
                                                  sun.az.deg[rows], sun.alt.deg[rows])
    table["source_el_deg"] = source_el
    table["sun_distance_deg"] = sun_distance


# =============================================================================
# Settings table
# =============================================================================

def phase_rank(phase):
    return PHASE_ORDER.index(phase) if phase in PHASE_ORDER else len(PHASE_ORDER)


def nan_median(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else np.nan


def setting_key(value):
    """Grouping key of a header number: missing (NaN) values group together as inf."""
    value = float(value)
    return value if np.isfinite(value) else np.inf


def setting_value(key):
    return key if np.isfinite(key) else np.nan


def settings_table(table):
    """One row per (camera, source, phase, gain, exposure time) with outcome counts."""
    groups = {}
    for idx, row in enumerate(table):
        key = (row["camera"], row["source"], row["phase"], setting_key(row["gain"]),
               setting_key(row["exptime_ms"]))
        groups.setdefault(key, []).append(idx)
    rows = []
    for key in sorted(groups, key=lambda k: (k[0], k[1], phase_rank(k[2]), k[3], k[4])):
        members = table[groups[key]]
        outcomes = list(members["outcome"])
        minutes = np.asarray(members["minutes_from_sunrise"], dtype=float)
        rows.append({
            "camera": key[0], "source": key[1], "phase": key[2],
            "gain": setting_value(key[3]), "exptime_ms": setting_value(key[4]),
            "n_images": len(members),
            **{name: outcomes.count(name) for name, _, _ in OUTCOME_STYLES},
            "background_percent_median": nan_median(members["background_percent"]),
            "saturated_percent_median": nan_median(members["saturated_percent"]),
            "snr_median": nan_median(members["snr"]),
            "minutes_from_sunrise_min": np.nanmin(minutes) if np.any(np.isfinite(minutes))
            else np.nan,
            "minutes_from_sunrise_max": np.nanmax(minutes) if np.any(np.isfinite(minutes))
            else np.nan,
            "sun_alt_deg_median": nan_median(members["sun_alt_deg"]),
        })
    return Table(rows=rows)


# =============================================================================
# Plotting
# =============================================================================

def style_axes(ax):
    """Recessive grid and axes, ink text."""
    ax.grid(color=COLOR_GRID, lw=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(COLOR_AXIS)
    ax.tick_params(colors=COLOR_INK_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(COLOR_INK_SECONDARY)
    ax.yaxis.label.set_color(COLOR_INK_SECONDARY)


def draw_outcomes(ax, x, y, outcomes):
    """Scatter coloured and shaped by the outcome; returns legend handles."""
    handles = []
    for name, color, marker in OUTCOME_STYLES:
        selected = (outcomes == name) & np.isfinite(x) & np.isfinite(y)
        (handle,) = ax.plot(x[selected], y[selected], ls="none", marker=marker,
                            ms=MARKER_SIZE, color=color, mec=MARKER_EDGE_COLOR,
                            mew=MARKER_EDGE_WIDTH,
                            label=f"{name} ({int(np.sum(outcomes == name))})")
        handles.append(handle)
    return handles


def mark_sunrise(ax):
    ax.axvline(0.0, color=COLOR_SUNRISE, lw=1.0, ls="--")
    ax.text(0.0, 1.0, " sunrise", transform=ax.get_xaxis_transform(), va="top",
            fontsize=7, color=COLOR_INK_SECONDARY)


def page_title(fig, camera, source, members, subtitle):
    times = sorted(members["time_utc"])
    fig.suptitle(f"{camera}   source: {source or '(no OBJECT)'}   {len(members)} images, "
                 f"{times[0][:16]} .. {times[-1][:16]} UTC\n{subtitle}",
                 fontsize=10, color=COLOR_INK)


def add_time_page(pdf, camera, source, members):
    """Sky background, saturation, sky level and S/N vs minutes from sunrise."""
    fig, axes = plt.subplots(2, 2, figsize=PAGE_SIZE_IN, sharex=True)
    minutes = np.asarray(members["minutes_from_sunrise"], dtype=float)
    outcomes = np.asarray(members["outcome"])
    handles = None
    for ax, (key, label, scale) in zip(axes.ravel(), TIME_PANELS):
        values = np.asarray(members[key], dtype=float)
        if scale == "log":
            values = np.where(values > 0, values, np.nan)
        handles = draw_outcomes(ax, minutes, values, outcomes)
        if scale == "symlog":
            ax.set_yscale("symlog", linthresh=SYMLOG_LINTHRESH_PERCENT)
        elif scale == "log" and np.any(np.isfinite(values)):
            ax.set_yscale("log")
        ax.set_ylabel(label)
        mark_sunrise(ax)
        style_axes(ax)
    for ax in axes[1]:
        ax.set_xlabel("minutes from sunrise (negative: before)")
    fig.legend(handles=handles, loc="upper right", fontsize=8, title="outcome",
               title_fontsize=8, frameon=False)
    page_title(fig, camera, source, members,
               "vs time from sunrise (effective exposure = exposure time at gain 0 with the "
               f"same signal, {GAIN_DB_PER_UNIT:g} dB per gain unit)")
    fig.tight_layout(rect=(0, 0, 0.9, 0.94))
    pdf.savefig(fig)
    plt.close(fig)


def add_settings_page(pdf, camera, source, members):
    """Effective exposure vs time from sunrise, and gain vs exposure time."""
    fig, (ax_time, ax_grid) = plt.subplots(1, 2, figsize=PAGE_SIZE_IN)
    outcomes = np.asarray(members["outcome"])
    effective = np.asarray(members["effective_exposure_ms"], dtype=float)
    minutes = np.asarray(members["minutes_from_sunrise"], dtype=float)
    handles = draw_outcomes(ax_time, effective, minutes, outcomes)
    ax_time.axhline(0.0, color=COLOR_SUNRISE, lw=1.0, ls="--")
    ax_time.text(1.0, 0.0, "sunrise ", transform=ax_time.get_yaxis_transform(), ha="right",
                 va="bottom", fontsize=7, color=COLOR_INK_SECONDARY)
    if np.any(effective > 0):
        ax_time.set_xscale("log")
    ax_time.set_xlabel("effective exposure [ms at gain 0]")
    ax_time.set_ylabel("minutes from sunrise (negative: before)")
    ax_time.set_title("Which signal level works when", fontsize=10, color=COLOR_INK)
    style_axes(ax_time)

    # one marker per (gain, exposure time): majority outcome, text = usable / all
    gains = np.asarray(members["gain"], dtype=float)
    exptimes = np.asarray(members["exptime_ms"], dtype=float)
    styles = {name: (color, marker) for name, color, marker in OUTCOME_STYLES}
    settings = {(g, e) for g, e in zip(gains, exptimes) if np.isfinite(g) and np.isfinite(e)}
    for gain, exptime in sorted(settings):
        selected = (gains == gain) & (exptimes == exptime)
        names, counts = np.unique(outcomes[selected], return_counts=True)
        color, marker = styles[names[np.argmax(counts)]]
        ax_grid.plot(exptime, gain, ls="none", marker=marker, ms=MARKER_SIZE + 2, color=color,
                     mec=MARKER_EDGE_COLOR, mew=MARKER_EDGE_WIDTH)
        usable = int(np.sum(np.isin(outcomes[selected], USABLE_OUTCOMES)))
        ax_grid.annotate(f"{usable}/{int(np.sum(selected))}", (exptime, gain),
                         xytext=(5, 3), textcoords="offset points", fontsize=7,
                         color=COLOR_INK)
    if settings:
        ax_grid.set_xscale("log")
    ax_grid.set_xlabel("exposure time [ms]")
    ax_grid.set_ylabel("gain")
    ax_grid.set_title("Settings used: marker = most frequent outcome, "
                      "text = position measurable / images", fontsize=10, color=COLOR_INK)
    style_axes(ax_grid)
    fig.legend(handles=handles, loc="upper right", fontsize=8, title="outcome",
               title_fontsize=8, frameon=False)
    page_title(fig, camera, source, members, "camera settings")
    fig.tight_layout(rect=(0, 0, 0.9, 0.94))
    pdf.savefig(fig)
    plt.close(fig)


def format_cell(value):
    if isinstance(value, (float, np.floating)):
        return "-" if not np.isfinite(value) else f"{value:.4g}"
    return str(value)


def add_table_pages(pdf, settings):
    """Settings table, TABLE_ROWS_PER_PAGE rows per page."""
    headings = [heading for _, heading in SETTINGS_TABLE_COLUMNS]
    n_pages = max(1, int(np.ceil(len(settings) / TABLE_ROWS_PER_PAGE)))
    for page in range(n_pages):
        part = settings[page * TABLE_ROWS_PER_PAGE:(page + 1) * TABLE_ROWS_PER_PAGE]
        cells = [[format_cell(row[key]) for key, _ in SETTINGS_TABLE_COLUMNS] for row in part]
        fig, ax = plt.subplots(figsize=PAGE_SIZE_IN)
        ax.axis("off")
        if cells:
            table = ax.table(cellText=cells, colLabels=headings, loc="upper center",
                             cellLoc="center")
            table.auto_set_font_size(False)
            table.set_fontsize(TABLE_FONT_SIZE)
            table.scale(1.0, 1.4)
            for (row, _), cell in table.get_celld().items():
                cell.set_edgecolor(COLOR_GRID)
                if row == 0:
                    cell.set_text_props(weight="bold", color=COLOR_INK)
                    cell.set_height(cell.get_height() * 1.8)
        fig.suptitle(f"Images per camera, source, phase and setting   (page {page + 1}/"
                     f"{n_pages}; phase from the sun altitude: civil > "
                     f"{CIVIL_TWILIGHT_ALT_DEG:g} deg > nautical > "
                     f"{NAUTICAL_TWILIGHT_ALT_DEG:g} deg > astronomical > "
                     f"{ASTRONOMICAL_TWILIGHT_ALT_DEG:g} deg > night)",
                     fontsize=10, color=COLOR_INK)
        pdf.savefig(fig)
        plt.close(fig)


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
                        help="leave out run directories whose name matches a PATTERN (glob); "
                             "several patterns allowed")
    parser.add_argument("--image-subdir", default=DEFAULT_IMAGE_SUBDIR)
    parser.add_argument("--fits-pattern", default=DEFAULT_FITS_PATTERN,
                        help="FITS file glob, searched recursively below --image-subdir")
    parser.add_argument("--camera", action="append", metavar="NAME",
                        help="only images whose header INSTRUME contains NAME "
                             "(case-insensitive); repeat for several cameras")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--pdf", default=DEFAULT_PDF_NAME, help="PDF file name in --out-dir")
    parser.add_argument("--ephemeris", default="builtin",
                        help="astropy ephemeris for the source elevation: builtin, de440s, ...")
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
    os.makedirs(args.out_dir, exist_ok=True)

    images = collect_images(args)
    add_sun_and_source(images, FYST_LOCATION, args.ephemeris)
    images.sort(["camera", "source", "time_utc"])
    settings = settings_table(images)

    pdf_path = os.path.join(args.out_dir, args.pdf)
    base = os.path.splitext(pdf_path)[0]
    images.write(base + IMAGES_CSV_SUFFIX, format="ascii.csv", overwrite=True)
    settings.write(base + SETTINGS_CSV_SUFFIX, format="ascii.csv", overwrite=True)

    with PdfPages(pdf_path) as pdf:
        for camera in np.unique(images["camera"]):
            for source in np.unique(images["source"][images["camera"] == camera]):
                members = images[(images["camera"] == camera) & (images["source"] == source)]
                add_time_page(pdf, camera, source, members)
                add_settings_page(pdf, camera, source, members)
        add_table_pages(pdf, settings)

    print(f"\nPDF: {pdf_path}\nImages: {base + IMAGES_CSV_SUFFIX}\n"
          f"Settings: {base + SETTINGS_CSV_SUFFIX}")


if __name__ == "__main__":
    main()
