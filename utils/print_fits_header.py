#!/usr/bin/env python3
"""Print header values of all FITS files in the run directories matching an id string.

Examples:
    python print_fits_header.py 'mars_*' EXPTIME
    python print_fits_header.py 'mars_*' DATE-BEG AZ_OFF EL_OFF --data-dir /path/to/data
"""

import argparse
import sys
from pathlib import Path

from astropy.io import fits

DEFAULT_DATA_DIR = "data"
MISSING_TEXT = "(missing)"     # printed if the keyword is not in the header


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("idstring", help="run directory name or pattern, in quotes: 'mars_*'")
    parser.add_argument("keywords", nargs="+", help="header keyword(s), e.g. EXPTIME")
    parser.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA_DIR),
                        help="directory with the run directories (default: %(default)s)")
    args = parser.parse_args()

    # all FITS files at any depth below the run directories (e.g. <run>/images/*.fits)
    paths = sorted(args.data_dir.glob(f"{args.idstring}/**/*.fits"))
    if not paths:
        sys.exit(f"No FITS files found in {args.data_dir}/{args.idstring}")

    for path in paths:
        try:
            header = fits.getheader(path)
        except OSError as error:
            print(f"{path.relative_to(args.data_dir)}  cannot read: {error}")
            continue
        values = [str(header.get(keyword, MISSING_TEXT)) for keyword in args.keywords]
        print(f"{path.relative_to(args.data_dir)}  {'  '.join(values)}")


if __name__ == "__main__":
    main()
