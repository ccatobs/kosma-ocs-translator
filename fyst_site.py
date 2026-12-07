"""FYST site: location and default weather, shared by the scripts of this repository.

Same values as fystplan/lib/FYST.py (fyst-scheduler). Needs only astropy (not ocs), so that
the offline scripts in utils/ can use it.
A copy is in pointing-camera-control-system/tools/analysis/fyst_site.py; keep them in step.

The translator itself takes the location from the TCS (ocs.earth_location), not from here.
"""
from astropy import units as u
from astropy.coordinates import EarthLocation

# ---------------------------------------------------------------------------
# Location
# ---------------------------------------------------------------------------
FYST_LAT_DEG = -22.985639   # [deg] -22d59m08.30s
FYST_LON_DEG = -67.740278   # [deg] east positive, -67d44m25.00s
FYST_HEIGHT_M = 5611.8      # [m]

FYST_LOCATION = EarthLocation(
    lat=FYST_LAT_DEG * u.deg,
    lon=FYST_LON_DEG * u.deg,
    height=FYST_HEIGHT_M * u.m,
)

# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
# typical values for the refraction correction (keyword arguments of astropy AltAz),
# used if there are no measured weather parameters
DEFAULT_WEATHER = {
    "pressure": 0.518 * u.bar,
    "temperature": -5.9 * u.deg_C,
    "relative_humidity": 0.24,   # [0..1]
}
