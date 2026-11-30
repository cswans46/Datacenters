"""Tests for the GTAP-Power split of the ICIO electricity sector."""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import electricity_split as es  # noqa: E402

COUNTRIES = ["CAN", "USA", "ROW"]
SECTORS = ["01", "06", "35", "62T63"]


def make_icio():
    keys = [f"{c}_{s}" for c in COUNTRIES for s in SECTORS]
    rng = np.random.default_rng(7)
    A = pd.DataFrame(rng.uniform(0.0, 0.05, (len(keys), len(keys))), index=keys, columns=keys)
    A.loc["CAN_35", "CAN_62T63"] = 0.02
    A.loc["CAN_06", "CAN_35"] = 0.12
    X = pd.Series(np.linspace(200, 900, len(keys)), index=keys)
    Z = A.to_numpy() * X.to_numpy()[None, :]
    fd_total = X.to_numpy() - Z.sum(axis=1)
    assert (fd_total > 0).all()
    FD = pd.DataFrame({f"{c}_HFCE": fd_total / len(COUNTRIES) for c in COUNTRIES}, index=keys)
    return A, X, FD


def records():
    vdfb, vmfb, evfb = [], [], []
    for reg, scale in (("CAN", 1.0), ("USA", 2.0), ("XOT", 1.5)):
        def add(lst, comm, act, v):
            lst.append({"COMM": comm, "ACTS": act, "REG": reg, "value": v * scale})
        # Generation sold to TnD; TnD and GDT sold to users; some direct sales.
        add(vdfb, "GasBL", "TnD", 30); add(vdfb, "GasP", "TnD", 10); add(vdfb, "HydroBL", "TnD", 60)
        for user, v in (("PDR", 20), ("GAS", 15), ("CMN", 25)):
            add(vdfb, "TnD", user, v)
            add(vdfb, "GDT", user, v / 5)
        add(vdfb, "GasBL", "GAS", 3)
        # Inputs of the technologies.
        add(vdfb, "GAS", "GasBL", 12); add(vdfb, "GAS", "GasP", 6); add(vdfb, "CMN", "TnD", 8)
        add(vdfb, "PDR", "HydroBL", 1); add(vdfb, "GAS", "GDT", 4); add(vdfb, "CMN", "HydroBL", 2)
        add(vmfb, "OIL", "GasP", 2); add(vmfb, "CMN", "TnD", 1); add(vmfb, "GasBL", "TnD", 1)
        for act, v in (("TnD", 40), ("GasBL", 10), ("GasP", 4), ("HydroBL", 50), ("GDT", 6)):
            evfb.append({"ENDW": "Capital", "ACTS": act, "REG": reg, "value": v * scale})
    return pd.DataFrame(vdfb), pd.DataFrame(vmfb), pd.DataFrame(evfb)


@pytest.fixture()
def gtap(tmp_path):
    vdfb, vmfb, evfb = records()
    vdfb.to_csv(tmp_path / "VDFB.csv", index=False)
    vmfb.to_csv(tmp_path / "VMFB.csv", index=False)
    evfb.to_csv(tmp_path / "EVFB.csv", index=False)
    return es.load_gtap_power(tmp_path)


def test_region_mapping(gtap):
    m = es.gtap_regions_for(["CAN", "USA", "ROW", "CN1"], gtap.regions)
    assert m["CAN"] == ["CAN"] and m["USA"] == ["USA"]
    assert m["ROW"] == ["XOT"]
    assert m["CN1"] == ["XOT"]          # no CHN in the data: rest of world


def test_split_keeps_table_balanced(gtap):
    A, X, FD = make_icio()
    A2, X2, FD2, split, diag = es.split_icio_electricity(A, X, FD, gtap)
    assert set(split.parent_keys) == set(COUNTRIES)
    assert "CAN_35" not in A2.index
    can = split.tech_keys["CAN"]
    assert set(can) == {f"CAN_35_{t}" for t in ["TnD", "GasBL", "HydroBL", "GasP", "GDT"]}

    Z2 = A2.to_numpy() * X2.to_numpy()[None, :]
    # Row identity everywhere.
    np.testing.assert_allclose(Z2.sum(axis=1) + FD2.sum(axis=1).to_numpy(), X2.to_numpy(), rtol=1e-8)
    # External flows are kept; internal flows are GTAP's, so technology output
    # is the parent's output less its own purchases, plus the GTAP internal block.
    Z0 = A.to_numpy() * X.to_numpy()[None, :]
    i = list(A.index).index("CAN_35")
    internal = Z2[np.ix_([list(A2.index).index(k) for k in can], [list(A2.index).index(k) for k in can])].sum()
    assert X2[can].sum() == pytest.approx(X["CAN_35"] - Z0[i, i] + internal)
    # Value added of the technologies adds up to the parent's; none negative.
    va2 = X2.to_numpy() - Z2.sum(axis=0)
    va_can = sum(va2[list(A2.index).index(k)] for k in can)
    assert va_can == pytest.approx(X["CAN_35"] - Z0[:, i].sum())
    assert (va2 > -1e-8).all()
    # Output shares follow GTAP output shares.
    s = split.shares["CAN"]
    np.testing.assert_allclose(X2[can].to_numpy() / X2[can].sum(), s.output / s.output.sum(), rtol=1e-8)
    # Purchases of every input by the technologies add up to the parent column.
    Z = A.to_numpy() * X.to_numpy()[None, :]
    orig = pd.DataFrame(Z, index=A.index, columns=A.columns)
    new = pd.DataFrame(Z2, index=A2.index, columns=A2.columns)
    for row in ["CAN_06", "USA_62T63", "CAN_01"]:
        assert new.loc[row, can].sum() == pytest.approx(orig.loc[row, "CAN_35"])
    # Sales of the technologies to a purchaser add up to the parent's sales.
    assert new.loc[can, "CAN_62T63"].sum() == pytest.approx(orig.loc["CAN_35", "CAN_62T63"])
    # Untouched cells are unchanged.
    assert new.loc["CAN_06", "USA_01"] == pytest.approx(orig.loc["CAN_06", "USA_01"])
    # Users buy through TnD (GTAP), not directly from the plants.
    assert new.loc["CAN_35_TnD", "CAN_62T63"] > new.loc["CAN_35_HydroBL", "CAN_62T63"]
    assert not diag.empty


def test_gas_weights_and_emissions(gtap):
    A, X, FD = make_icio()
    _, _, _, split, _ = es.split_icio_electricity(A, X, FD, gtap)
    w = split.gas_keys("CAN")
    # Incumbent sales: GasBL 30 + 3, GasP 10.
    assert w["CAN_35_GasBL"] == pytest.approx(33 / 43)
    assert sum(w.values()) == pytest.approx(1.0)

    ext = pd.DataFrame({"io_key": list(A.index), "ghg_tonnes_co2e": 100.0, "source": "T"})
    out = es.split_emissions_frame(ext, split)
    can = out[out.io_key.str.startswith("CAN_35_")]
    assert can.ghg_tonnes_co2e.sum() == pytest.approx(100.0)
    # Fossil-fuel purchases: hydro and TnD emit nothing.
    assert can.set_index("io_key").loc["CAN_35_HydroBL", "ghg_tonnes_co2e"] == 0
    assert out.ghg_tonnes_co2e.sum() == pytest.approx(100.0 * len(A))


@pytest.fixture()
def model(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyreadr", types.ModuleType("pyreadr"))
    import importlib
    return importlib.import_module("global_datacentre_icio_model_v2")


def test_btm_gas_wired_to_gas_generation(model, gtap, tmp_path):
    A, X, FD = make_icio()
    A2, X2, FD2, split, _ = es.split_icio_electricity(A, X, FD, gtap)
    sector_map = pd.DataFrame({
        "io_key": A2.index,
        "country": [k.split("_", 1)[0] for k in A2.index],
        "sector_code": [k.split("_", 1)[1] for k in A2.index],
        "sector_label": [k.split("_", 1)[1] for k in A2.index],
    })
    sector_map["is_electricity_sector"] = sector_map.sector_code.str.startswith("35")
    dc_map = pd.DataFrame({
        "country": ["CAN"], "dc_proxy_io_key": ["CAN_62T63"], "electricity_io_key": ["CAN_35"],
        "dc_targets": [[("CAN_62T63", 1.0)]], "dc_proxy_label": ["CAN_62T63"],
    })
    sc = pd.DataFrame({
        "country": "CAN", "year": [2029, 2030],
        "dc_output_usd_mn": [100.0, 300.0], "dc_output_yoy_usd_mn": [0.0, 200.0],
        "dc_output_cumulative_usd_mn": [0.0, 200.0], "dc_output_shock_usd_mn": [0.0, 300.0],
        "facility_electricity_gwh": [400.0, 1200.0], "facility_gwh_yoy": [0.0, 800.0],
        "facility_gwh_cumulative": [0.0, 800.0], "price_2022_usd_mwh": 60.0,
        "kgco2_per_kwh": 0.04, "kgco2_per_kwh_natgas": 0.36,
        "us_customer_share": 0.0, "us_parent_operator_share": np.nan,
    })
    sc["us_customer_output_shock_usd_mn"] = 0.0
    sc["us_parent_output_shock_usd_mn"] = np.nan
    emissions = pd.DataFrame({
        "io_key": list(A.index),
        "ghg_tonnes_co2e": [X[k] * (2000 if k.endswith("_35") else 50) for k in A.index],
        "source": "TEST",
    })
    emissions = es.split_emissions_frame(emissions, split)
    path = tmp_path / "ext.csv"
    emissions.to_csv(path, index=False)
    ext, _ = model.load_emissions_extension(path, X2, sector_map)

    _, summary, *_ = model.run_leontief(A2, X2, sector_map, ext, dc_map, sc, electricity_split=split)
    keys = dict(year=2030, shock_basis="cumulative_vs_first_year", attribution="all_expansion",
                electricity_demand_sensitivity="physical_facility_demand")
    row = lambda g: summary.loc[(summary[list(keys)] == pd.Series(keys)).all(axis=1)  # noqa: E731
                                & (summary.grid_emissions_sensitivity == g)].iloc[0]
    btm, grid = row("btm_natgas"), row("projected_grid")

    # Direct on-site emissions: 0.92 x 800 GWh x 0.36 kg/kWh.
    assert btm.onsite_btm_generation_ghg_tonnes_co2e == pytest.approx(0.92 * 800 * 1000 * 0.36)
    assert btm.direct_ghg_tonnes_co2e == pytest.approx(
        btm.direct_datacentre_industry_ghg_tonnes_co2e + btm.onsite_btm_generation_ghg_tonnes_co2e)
    # Gas plants' supply chain (gas extraction) is now endogenous.
    assert btm.upstream_excl_direct_ghg_tonnes_co2e != pytest.approx(grid.upstream_excl_direct_ghg_tonnes_co2e)
    assert btm.btm_wired_to_gas_generation and not grid.btm_wired_to_gas_generation
    # The extra gas demand raises the gas share and intensity of the generation mix.
    assert btm.generation_gas_share_after_pct > btm.generation_gas_share_before_pct
    assert btm.generation_mix_intensity_after_kg_per_kwh > btm.generation_mix_intensity_before_kg_per_kwh
    assert btm.global_upstream_ghg_tonnes_co2e == pytest.approx(
        btm.direct_ghg_tonnes_co2e + btm.upstream_excl_direct_ghg_tonnes_co2e)
