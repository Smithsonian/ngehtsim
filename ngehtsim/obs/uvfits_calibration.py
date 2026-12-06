"""A priori flux-density scaling that preserves the original UVFITS layout."""

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
import ngehtsim.const_def as const
from ngehtsim.obs.obs_generator import obs_generator
from ngehtsim.obs.station_effects import StationCorruptionModel
from ngehtsim.obs.station_observation import station_terms_for_dataset
from ngehtsim.obs.visibility_dataset import (
    CorrelationProductTable, ReceptorTable, StationTable, VisibilityDataset,
)
from ngehtsim.weather.zarr_store import ZarrWeatherStore


_STATION_NAMES = dict(AA="ALMA", AX="APEX", AP="APEX", GL="GLT", LM="LMT",
                      MM="JCMT", JC="JCMT", PV="IRAM", SW="SMA", SM="SMA",
                      SR="SMA", KT="KP", MG="SMT", AZ="SMT", NN="NOEMA",
                      SP="SPT", SZ="SPT")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _band_setup(hdul, axes):
    header = hdul[0].header
    axis = axes["FREQ"]
    nchan = header[f"NAXIS{axis}"]
    step = header[f"CDELT{axis}"]
    center = header[f"CRVAL{axis}"] + ((nchan + 1) / 2 - header[f"CRPIX{axis}"]) * step
    if "AIPS FQ" in hdul:
        fq = hdul["AIPS FQ"].data
        if len(fq) != 1:
            raise ValueError("Expected one frequency setup in AIPS FQ.")
        return center + np.mean(fq["IF FREQ"][0]), np.sum(fq["TOTAL BANDWIDTH"][0], dtype=float)
    if "IF" in axes and header[f"NAXIS{axes['IF']}"] != 1:
        raise ValueError("Multiple IFs require an AIPS FQ table.")
    return center, nchan * abs(step)


def _resolve_sites(names, station_map):
    aliases = (_STATION_NAMES if station_map is None else
               {label.strip().upper(): site.strip().upper() for label, site in station_map.items()})
    labels = [str(name).strip().upper() for name in names]
    sites = tuple(aliases.get(label, label) for label in labels)
    unknown = {f"{label} -> {site}" for label, site in zip(labels, sites)
               if site not in const.known_stations}
    if unknown:
        raise ValueError(f"No ngehtsim station model for: {', '.join(sorted(unknown))}. "
                         "Add or correct these labels in station_map using canonical ngehtsim names.")
    return sites


def _baseline_scale(hdul, store, station_map):
    header, groups = hdul[0].header, hdul[0].data
    axes = {header[f"CTYPE{i}"].split("-")[0].strip().upper(): i
            for i in range(2, header["NAXIS"] + 1) if f"CTYPE{i}" in header}
    frequency, bandwidth = _band_setup(hdul, axes)
    ra_deg = header["OBSRA"] if "OBSRA" in header else header[f"CRVAL{axes['RA']}"]
    dec = header["OBSDEC"] if "OBSDEC" in header else header[f"CRVAL{axes['DEC']}"]
    if "SOURCE" in groups.parnames and np.unique(groups.par("SOURCE")).size > 1:
        raise ValueError("Expected a single-source UVFITS.")
    # Sum split dates in double precision before converting to MJD.
    jd = sum(np.asarray(groups.par(i), dtype=float) for i, name in enumerate(groups.parnames)
             if name in ("DATE", "_DATE"))
    mjd = jd - 2400000.5
    code = np.floor(groups.par("BASELINE")).astype(int)
    if np.any(code >= 65536) or sum(hdu.name == "AIPS AN" for hdu in hdul) != 1:
        raise ValueError("Expected standard baseline codes and a single AIPS AN table.")
    a1_number, a2_number = np.divmod(code, 256)
    antennas = hdul["AIPS AN"].data
    table_index = {int(number): i for i, number in enumerate(antennas["NOSTA"])}
    used = np.unique((a1_number, a2_number))
    rows = [table_index[number] for number in used]
    a1, a2 = np.searchsorted(used, a1_number), np.searchsorted(used, a2_number)
    sites = _resolve_sites(antennas["ANNAME"][rows], station_map)

    date = Time(float(np.min(mjd)), format="mjd", scale="utc").datetime
    settings = dict(source=header["OBJECT"], RA=ra_deg / 15, DEC=dec,
                    frequency=frequency / 1e9, bandwidth=bandwidth / 1e9,
                    day=str(date.day), month=_MONTHS[date.month - 1], year=str(date.year),
                    sites=sorted(sites), weather="exact", random_seed=0,
                    fringe_finder=["naive", 0.])
    band6 = const.receivers["Band6"]
    options = {name: getattr(const, f"known_array_{name}")["EHT2022"] for name in (
        "D_overrides", "surf_rms_overrides", "receiver_configuration_overrides",
        "bandwidth_overrides", "T_R_overrides", "sideband_ratio_overrides",
        "lo_freq_overrides", "hi_freq_overrides", "ap_eff_overrides",
    )} if band6["lo"] <= frequency / 1e9 <= band6["hi"] else {}
    gen = obs_generator(settings, weight=1, weather_store=store, weather_cadence="native", **options)
    if any(gen.bands[site] is None for site in sites):
        raise ValueError("One or more observed stations lack a receiver model at this frequency.")

    n = len(sites)
    z = np.zeros(n)
    count = len(groups)
    one = np.ones((count, 1, 1))
    # Only row geometry enters these scalar SEFDs; the output FITS is not rebuilt.
    stations = StationTable(sites, antennas["STABXYZ"][rows], z, z, z, z, z, z, z)
    receptors = ReceptorTable.from_station_labels(n, ("R",), "CIRCULAR")
    pairs, inverse = np.unique(np.column_stack((a1, a2)), axis=0, return_inverse=True)
    dataset = VisibilityDataset(
        stations, receptors, CorrelationProductTable(pairs[:, 0], pairs[:, 1]),
        mjd, np.ones(count), a1, a2, np.zeros((count, 3)), np.zeros(count), np.zeros(count),
        [frequency], [bandwidth], [0], inverse[:, None], one, one, np.zeros_like(one, dtype=bool),
        header["OBJECT"], ra_deg / 15, dec,
    )
    effects = StationCorruptionModel(thermal_noise=False, station_gain=None, feed_rotation=False,
                                     flag_wind=False, flag_daylight=False, flag_sun=False)
    context = gen.station_context((mjd - gen.mjd) * 24)
    terms, _ = station_terms_for_dataset(dataset, 1., context, np.random.default_rng(0),
                                        effects, reference_mjd=gen.mjd)
    if np.any(terms["el1"] <= 0) or np.any(terms["el2"] <= 0):
        raise ValueError("A recorded line of sight is at or below the horizon.")
    factor = np.sqrt((terms["SEFD1"] * np.exp(terms["tau1"]))
                     * (terms["SEFD2"] * np.exp(terms["tau2"])))
    if not np.all(np.isfinite(factor) & (factor > 0)):
        raise ValueError("Invalid ngehtsim flux scale.")
    return factor


def apriori_calibrate_uvfits(input_path, output_path, *, weather_store, station_map=None):
    """Convert relative, single-source random-groups UVFITS to Jy in a new file.

    Compute a scalar per visibility row at the mean band frequency, using
    exact MERRA-2 weather, an opacity-adjusted SEFD for each antenna, and
    the EHT2022 receiver preset for Band 6. The weather_store argument is
    a local Zarr store path. The default ``station_map`` uses EHT aliases;
    pass a dictionary of UVFITS labels to canonical ngehtsim names to
    replace it. Unmapped canonical names are accepted. Times, coordinates,
    flags, and receptor and other FITS metadata are preserved, without
    re-averaging. An already Jy-calibrated input or an existing output is
    rejected.
    """
    input_path = Path(input_path).expanduser()
    output_path = Path(output_path).expanduser()
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    with fits.open(input_path, memmap=False) as hdul:
        primary = hdul[0]
        unit = str(primary.header.get("BUNIT", "")).strip().upper()
        if unit.startswith(("JY", "JANSK")) or primary.header.get("FRIMAPRI", False):
            raise ValueError("Input is already in Jy; supply relative-correlation UVFITS instead.")
        if not isinstance(primary, fits.GroupsHDU) or not len(primary.data):
            raise ValueError("Expected a nonempty random-groups UVFITS.")
        data = primary.data.data
        if primary.header.get("CTYPE2") != "COMPLEX" or data.shape[-1] != 3:
            raise ValueError("Expected real, imaginary and weight values along the COMPLEX axis.")
        store = ZarrWeatherStore(str(Path(weather_store).expanduser()))
        with iers.conf.set_temp("auto_download", False):
            factor = _baseline_scale(hdul, store, station_map)
        scale = factor.reshape((len(data),) + (1,) * (data.ndim - 2))
        data[..., 0] *= scale
        data[..., 1] *= scale
        data[..., 2] /= scale * scale
        primary.header["BUNIT"] = "JY"
        primary.header.add_history("ngehtsim a priori flux scale: exact MERRA-2, mean-band SEFD.")
        hdul.writeto(output_path, checksum=True)
