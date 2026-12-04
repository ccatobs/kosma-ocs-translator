#!/usr/bin/env python3
"""Set KOSMA_ccd.scale from the camera fit of optical_pointing_compare_source_position.py.

Reads <pdf>_summary.csv, converts the fitted camera model to the definition of
KOSMA_ccd.scale (see the comments below) and runs one Kset_ccd command per variable.
Run it before starpoint, which copies these values to its static output file at the start.

Examples:
    python set_ccd_scale.py source_positions_summary.csv --print-only
    python set_ccd_scale.py source_positions_summary.csv
    python set_ccd_scale.py source_positions_summary.csv --nref 960 540
"""

import argparse
import csv
import math
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone

from compare_data_timing import log_script_start

# =============================================================================
# Definitions: summary CSV <-> KOSMA_ccd.scale
# =============================================================================
#
# (xi, eta) = position of the source relative to the telescope pointing on the sky,
#             xi towards +Az (dAz cos El), eta towards +El
# (dx, dy)  = (x - x_ref, y - y_ref), source position in the image relative to the reference
#             (boresight) pixel; pixels are counted from 0 in both programs
#
# optical_pointing_compare_source_position.py (build_affine, affine_parameters),
# s = scale_arcsec_per_pix, rho = rotation_deg,
# p = +1 for parity "normal", -1 for "flipped" (mirror image):
#
#     xi  = s * (cos(rho) * dx - sin(rho) * p * dy)
#     eta = s * (sin(rho) * dx + cos(rho) * p * dy)
#
#     rho is the direction of the +x pixel axis on the sky, from +Az towards +El.
#
# starpointfit.c ("Converting pixel offsets in CCD-frame to angular offsets on the sky"),
# Sx = scale_ccd_x, Sy = scale_ccd_y [pix/rad], theta = angle_ccd [rad]:
#
#     a = -dx / Sx,   b = -dy / Sy
#     dAz =  cos(theta) * a + sin(theta) * b
#     dEl = -sin(theta) * a + cos(theta) * b
#
#     (dAz, dEl) is the offset of the telescope relative to the source, as in the scaling mode
#     (starpoint -s) and in the simulation (ccdsub.c): (dAz, dEl) = -(xi, eta). Therefore
#
#     xi  =  cos(theta) * dx / Sx + sin(theta) * dy / Sy
#     eta = -sin(theta) * dx / Sx + cos(theta) * dy / Sy
#
# Comparing the two:
#
#     angle_ccd   = -rotation_deg * pi / 180          opposite sign; same for both parities
#     scale_ccd_x = +ARCSEC_PER_RAD / scale_arcsec_per_pix
#     scale_ccd_y = +ARCSEC_PER_RAD / scale_arcsec_per_pix    parity "normal"
#                   -ARCSEC_PER_RAD / scale_arcsec_per_pix    parity "flipped"
#     nref_ccd_x  = boresight_x_pix
#     nref_ccd_y  = boresight_y_pix
#
# The values are valid only for the same camera, mounting and binning as in the CSV.
# nref defines the optical boresight. If another pixel than the fitted one is chosen (--nref),
# the difference goes into the pointing model.

ARCSEC_PER_RAD = 180.0 * 3600.0 / math.pi
PARITY_SIGN = {"normal": 1.0, "flipped": -1.0}
DEFAULT_IMAGE_SIZE_PIX = (1920, 1080)     # ASI585MM with binning 2, to check the boresight
KSET_COMMAND = "Kset_ccd"
# command line log (compare_data_timing.log_script_start)
DEFAULT_LOGFNAME = f"{os.path.splitext(os.path.basename(__file__))[0]}.log"

# columns of the summary CSV that define the camera model
CAMERA_COLUMNS = ("scale_arcsec_per_pix", "rotation_deg", "parity",
                  "boresight_x_pix", "boresight_y_pix")


def read_camera_row(path, run):
    """Row with the camera model: of the given run, or the common one of all runs."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["scale_arcsec_per_pix"]]
    if run is not None:
        rows = [row for row in rows if row["run"] == run]
    if not rows:
        sys.exit(f"ERROR: no camera model in {path}" + (f" for run {run}" if run else ""))
    if len({tuple(row[name] for name in CAMERA_COLUMNS) for row in rows}) > 1:
        sys.exit("ERROR: the runs have different camera models; select one with --run:\n  "
                 + "\n  ".join(row["run"] for row in rows))
    if rows[0]["fit_plate"] == "none":
        sys.exit("ERROR: the camera model in the CSV is not fitted (fit_plate = none)")
    return rows[0]


def ccd_scale_values(row):
    """Convert the camera model of the summary CSV to KOSMA_ccd.scale (see definitions above)."""
    scale = ARCSEC_PER_RAD / float(row["scale_arcsec_per_pix"])     # [pix/rad]
    return {
        "nref_ccd_x": float(row["boresight_x_pix"]),
        "nref_ccd_y": float(row["boresight_y_pix"]),
        "scale_ccd_x": scale,
        "scale_ccd_y": PARITY_SIGN[row["parity"]] * scale,
        "angle_ccd": -math.radians(float(row["rotation_deg"])),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("summary_csv", help="<pdf>_summary.csv of "
                                            "optical_pointing_compare_source_position.py")
    parser.add_argument("-n", "--print-only", action="store_true",
                        help="only print the commands, do not execute them")
    parser.add_argument("--run", help="use the camera model of this run (needed if the runs "
                                      "were fitted separately)")
    nref = parser.add_mutually_exclusive_group()
    nref.add_argument("--nref", nargs=2, type=float, metavar=("X", "Y"),
                      help="reference pixel (from 0) instead of the fitted boresight")
    nref.add_argument("--keep-nref", action="store_true",
                      help="do not change nref_ccd_x and nref_ccd_y")
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("NX", "NY"),
                        default=DEFAULT_IMAGE_SIZE_PIX,
                        help="[pix] to check that the reference pixel is inside the image "
                             "(default: %(default)s)")
    parser.add_argument("--logfname", default=DEFAULT_LOGFNAME,
                        help=f"log file, appended (default {DEFAULT_LOGFNAME})")
    return parser.parse_args()


def main():
    args = parse_args()
    log_script_start(args.logfname)
    row = read_camera_row(args.summary_csv, args.run)
    print("# camera model: " + ", ".join(f"{name} = {row[name]}" for name in CAMERA_COLUMNS))
    print(f"# fit: {row['fit_plate']}, {row['n_points_used']} points, "
          f"rms {row['fit_rms_arcsec']} arcsec, azimuth zero {row['az_zero_deg']} deg")
    if float(row["az_zero_deg"]) == 0.0:
        print("WARNING: the azimuth zero was not fitted or given; scale and rotation may be wrong",
              file=sys.stderr)

    values = ccd_scale_values(row)
    if args.keep_nref:
        del values["nref_ccd_x"], values["nref_ccd_y"]
    else:
        if args.nref is not None:
            values["nref_ccd_x"], values["nref_ccd_y"] = args.nref
        if not (0 <= values["nref_ccd_x"] <= args.image_size[0] - 1
                and 0 <= values["nref_ccd_y"] <= args.image_size[1] - 1):
            sys.exit(f"ERROR: reference pixel ({values['nref_ccd_x']:.1f}, "
                     f"{values['nref_ccd_y']:.1f}) is outside the image "
                     f"{args.image_size[0]} x {args.image_size[1]}: use --nref X Y or --keep-nref")

    commands = [[KSET_COMMAND, name, f"{value:.8g}"] for name, value in values.items()]
    commands.append([KSET_COMMAND, "ccdscale_date",
                     datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")])

    if not args.print_only and shutil.which(KSET_COMMAND) is None:
        sys.exit(f"ERROR: {KSET_COMMAND} not found; use --print-only to see the commands")
    for command in commands:
        print(shlex.join(command), flush=True)
        if not args.print_only:
            status = subprocess.run(command).returncode
            if status != 0:
                sys.exit(f"ERROR: the command failed (return code {status}); "
                         f"KOSMA_ccd.scale may be only partly updated")


if __name__ == "__main__":
    main()
