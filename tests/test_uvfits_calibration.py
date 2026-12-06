import numpy as np
import pytest
from astropy.io import fits
from astropy.utils import iers

from ngehtsim.obs import uvfits_calibration as calibration


@pytest.fixture
def relative_uvfits(tmp_path):
    path = tmp_path / "relative.uvfits"
    values = np.ones((2, 1, 1, 1, 2, 2, 3), dtype=np.float32)
    values[..., 0] = 0.125
    values[..., 1] = -0.5
    values[..., 2] = 16.0
    values[0, 0, 0, 0, :, 0, 2] = (0.0, -16.0)
    primary = fits.GroupsHDU(fits.GroupData(
        values, parnames=["BASELINE", "DATE"],
        pardata=[[258, 258], [2459960.5, 2459960.625]], bitpix=-32,
    ))
    primary.header["CTYPE2"] = "COMPLEX"
    antenna = fits.BinTableHDU.from_columns([
        fits.Column(name="ANNAME", format="2A", array=["AA", "PV"]),
        fits.Column(name="POLTYA", format="1A", array=["X", "R"]),
        fits.Column(name="POLTYB", format="1A", array=["Y", "L"]),
        fits.Column(name="MNTSTA", format="1J", array=[0, 5]),
    ], name="AIPS AN")
    fits.HDUList([primary, antenna]).writeto(path)
    return path


def test_apriori_scales_rows_without_rebuilding_uvfits(relative_uvfits, tmp_path, monkeypatch):
    aliases = {"AA": "ALMA", "PV": "IRAM"}

    def scale(hdul, store, station_map):
        assert store == str(tmp_path)
        assert not iers.conf.auto_download
        assert station_map == aliases
        return np.array([4.0, 8.0])

    monkeypatch.setattr(calibration, "_baseline_scale", scale)
    monkeypatch.setattr(calibration, "ZarrWeatherStore", lambda path: path)
    output = tmp_path / "scaled.uvfits"
    original = relative_uvfits.read_bytes()
    with iers.conf.set_temp("auto_download", True):
        calibration.apriori_calibrate_uvfits(relative_uvfits, output, weather_store=tmp_path,
                                              station_map=aliases)
        assert iers.conf.auto_download
    assert relative_uvfits.read_bytes() == original
    with fits.open(relative_uvfits) as raw, fits.open(output, checksum=True) as scaled:
        assert scaled[0].header["BUNIT"] == "JY"
        assert scaled[0].verify_checksum() == 1
        for i in range(len(raw[0].data.parnames)):
            np.testing.assert_array_equal(raw[0].data.par(i), scaled[0].data.par(i))
        assert scaled["AIPS AN"].data.tobytes() == raw["AIPS AN"].data.tobytes()
        factor = np.array([4.0, 8.0])[:, None, None, None, None, None]
        np.testing.assert_array_equal(scaled[0].data.data[..., 0], raw[0].data.data[..., 0] * factor)
        np.testing.assert_array_equal(scaled[0].data.data[..., 1], raw[0].data.data[..., 1] * factor)
        np.testing.assert_array_equal(scaled[0].data.data[..., 2], raw[0].data.data[..., 2] / factor**2)


def test_apriori_rejects_jy_input_and_existing_output(relative_uvfits, tmp_path):
    output = tmp_path / "scaled.uvfits"
    with fits.open(relative_uvfits, mode="update") as hdul:
        hdul[0].header["BUNIT"] = "JY"
    with pytest.raises(ValueError, match="already in Jy"):
        calibration.apriori_calibrate_uvfits(relative_uvfits, output, weather_store=tmp_path)
    assert not output.exists()
    with pytest.raises(FileExistsError, match="Output already exists"):
        calibration.apriori_calibrate_uvfits(relative_uvfits, relative_uvfits, weather_store=tmp_path)


def test_station_map_replaces_defaults_and_accepts_canonical_names():
    assert calibration._resolve_sites(["AA", "PV", "NOEMA"], None) == ("ALMA", "IRAM", "NOEMA")
    assert calibration._resolve_sites(
        [" AA ", "XY", "NOEMA"], {"aa": "apex", "xy": " iram "}
    ) == ("APEX", "IRAM", "NOEMA")
    with pytest.raises(ValueError, match=r"PV -> PV.*station_map"):
        calibration._resolve_sites(["PV"], {})
