#!/usr/bin/env python3
"""
Split the ICIO electricity sector (35) of every country into the GTAP-Power
generating technologies, using GTAP 12 Power data only.

The method follows cswans46/baltic (``GTAP 12 2023 Shares/application.py``,
``disaggregate_electricity``), applied to all regions of the OECD ICIO at
once instead of one national table at a time:

Activities (13 new sectors per country, ``<CTY>_35_<tech>``)
    TnD (transmission and distribution), NuclearBL, CoalBL, GasBL, WindBL,
    HydroBL, OilBL, OtherBL, GasP, HydroP, OilP, SolarP (the 11 generating
    technologies plus TnD) and GDT (gas manufacture and distribution, steam
    and air conditioning, the rest of ICIO 35). Technologies with no GTAP
    output in a region are dropped for that country.

Sales (rows)
    Each domestic purchasing industry buys the technologies in the mix it
    buys them in GTAP (VDFB, purchasing GTAP activities mapped to ICIO
    sectors; one-to-many mappings weighted by the country's ICIO output).
    Purchases by electricity itself follow the GTAP technology-to-technology
    block. Foreign purchasers, final demand and industries without GTAP
    purchases buy the economy-wide mix (purchasing-industry weighted).

Costs (columns)
    Domestic inputs are shared by each technology's GTAP purchases of that
    commodity (VDFB), imported inputs by its GTAP imports (VMFB), value added
    by its GTAP factor payments (EVFB).

Balance
    The GTAP-share seeds are reconciled with one RAS of the full ICIO
    (intermediates, final demand and value added, all countries together):
    every industry's row and column sum to its output, each country's value
    added to its GDP and each final-demand column to its total.

Emissions
    The ICIO electricity row of the emissions extension is split by GTAP
    fuel-combustion CO2 by technology (MDF + MMF, if an emissions GDX is
    given) or, otherwise, by each technology's purchases of fossil fuels
    (COA, OIL, GAS, P_C, GDT).

Behind-the-meter gas
    ``btm_gas_weights`` gives the base-load / peak split of additional gas
    generation from incumbent gas generation sales (GasBL vs GasP) in GTAP.

GTAP data: VDFB(COMM, ACTS, REG), VMFB(COMM, ACTS, REG), EVFB(ENDW, ACTS,
REG) from GDX12aPower23/GSDFDAT.GDX (read with gams.transfer), or the same
records as CSV files (VDFB.csv, VMFB.csv, EVFB.csv with columns COMM/ENDW,
ACTS, REG, value) in a directory.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

LOG = logging.getLogger("datacentre_icio.electricity_split")

ACTIVITIES = [
    "TnD", "NuclearBL", "CoalBL", "GasBL", "WindBL", "HydroBL", "OilBL",
    "OtherBL", "GasP", "HydroP", "OilP", "SolarP", "GDT",
]
GENERATING = [a for a in ACTIVITIES if a not in ("TnD", "GDT")]
GAS_GENERATION = ["GasBL", "GasP"]
FOSSIL_FUELS = ["COA", "OIL", "GAS", "P_C", "GDT"]
FACTOR_INPUTS = [
    "tech_aspros", "clerks", "service_shop", "off_mgr_pros", "ag_othlowsk",
    "Capital", "NatlRes", "Land",
]
ELECTRICITY_SECTOR = "35"

# GTAP 12 commodities/activities -> OECD ICIO 2025 sectors. Converted from the
# GTAP-to-OECD mapping in cswans46/baltic (mapping.py; Chepeliev 2023,
# Table A3). Lists are allocated by the country's ICIO output shares.
GTAP_TO_ICIO = {
    **{c: "01" for c in ["PDR", "WHT", "GRO", "V_F", "OSD", "C_B", "PFB", "OCR",
                         "CTL", "OAP", "RMK", "WOL"]},
    "FRS": "02", "FSH": "03", "COA": "05", "OIL": "06", "GAS": "06",
    "OXT": ["07", "08", "09"],
    **{c: "10T12" for c in ["CMT", "OMT", "VOL", "MIL", "PCR", "SGR", "OFD", "B_T"]},
    "TEX": "13T15", "WAP": "13T15", "LEA": "13T15",
    "LUM": "16", "PPP": "17T18", "P_C": "19", "CHM": "20", "BPH": "21",
    "RPP": "22", "NMM": "23", "I_S": "24A", "NFM": "24B", "FMP": "25",
    "ELE": "26", "EEQ": "27", "OME": "28", "MVH": "29",
    "OTN": ["301", "302T309"], "OMF": "31T33",
    **{a: ELECTRICITY_SECTOR for a in ACTIVITIES},
    "WTR": "36T39", "CNS": "41T43", "TRD": "45T47",
    "OTP": "49", "WTP": "50", "ATP": "51", "WHS": "52",
    "AFS": "55T56", "CMN": ["53", "58T60", "61", "62T63"],
    "OFI": "64T66", "INS": "64T66", "RSA": "68",
    "OBS": ["69T75", "77T82", "94T96"], "ROS": ["90T93", "97T98"],
    "OSG": "84", "EDU": "85", "HHT": "86T88",
    "DWE": None,  # dwellings: no ICIO industry
}

# ICIO regions that use another GTAP region's data (as in
# build_hybrid_emissions_extension.GTAP_TO_ICIO_REGION_MAP).
ICIO_TO_GTAP_REGION = {"CN1": ["CHN"], "CN2": ["CHN"], "MX1": ["MEX"], "MX2": ["MEX"], "MMR": ["XSE"]}


def base_sector(sector_code: str) -> str:
    """ICIO sector of a (possibly split) code: D35 -> 35, 62T63_CLD -> 62T63, 35_GasBL -> 35."""
    code = re.sub(r"^[A-U](?=\d)", "", str(sector_code).strip())
    two_part = re.match(r"^(\d+)_(\d+)(?:_|$)", code)       # 2023 labels: 62_63 -> 62T63
    if two_part:
        return f"{two_part.group(1)}T{two_part.group(2)}"
    return code.split("_", 1)[0]


def _key_parts(key: str) -> tuple[str, str]:
    country, sector = str(key).split("_", 1)
    return country, sector


# ---------------------------------------------------------------------------
# GTAP data
# ---------------------------------------------------------------------------

def _normalise_records(df: pd.DataFrame, first: str) -> pd.DataFrame:
    df = df.copy()
    cols = list(df.columns)
    rename = {cols[0]: first}
    for c in cols:
        lc = str(c).lower()
        if lc in ("acts", "activity"):
            rename[c] = "ACTS"
        elif lc in ("reg", "region"):
            rename[c] = "REG"
        elif lc in ("value", "level"):
            rename[c] = "value"
    df = df.rename(columns=rename)
    if not {"ACTS", "REG", "value"}.issubset(df.columns):
        # Positional records (e.g. GamsWorkspace d1, d2, d3, value; or
        # gams.transfer domain names with suffixes): COMM/ENDW, ACTS, REG.
        positional = list(df.columns)
        df = df.rename(columns={positional[0]: first, positional[1]: "ACTS",
                                positional[2]: "REG", positional[-1]: "value"})
    df = df[[first, "ACTS", "REG", "value"]]
    for c in (first, "ACTS", "REG"):
        df[c] = df[c].astype(str).str.strip()
    df["REG"] = df["REG"].str.upper()
    # GTAP set elements are case-sensitive in some aggregations; match the
    # activity names used here (TnD, GasBL, ...) case-insensitively.
    canon = {a.upper(): a for a in ACTIVITIES + FACTOR_INPUTS}
    for c in (first, "ACTS"):
        upper = df[c].str.upper()
        df[c] = [canon.get(u, u) for u in upper]
    df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0.0)
    return df


@dataclass
class GtapPower:
    vdfb: pd.DataFrame          # COMM, ACTS, REG, value
    vmfb: pd.DataFrame
    evfb: pd.DataFrame          # ENDW, ACTS, REG, value
    emissions: Optional[pd.DataFrame] = None   # ACTS, REG, value (CO2)

    @property
    def regions(self) -> set[str]:
        return set(self.vdfb["REG"]) | set(self.evfb["REG"])


def _read_gdx(path: Path, symbols, gams_system_dir: Optional[str] = None, optional: bool = False) -> dict:
    """Parameter records (keys..., value) with gams.transfer, else GamsWorkspace."""
    try:
        import gams.transfer as gt
        c = gt.Container(str(path), system_directory=gams_system_dir) if gams_system_dir else gt.Container(str(path))
        return {s: c[s].records.copy() for s in symbols if (s in c or not optional)}
    except ImportError:
        pass
    try:
        from gams import GamsWorkspace
    except ImportError as exc:  # pragma: no cover - depends on a GAMS install
        raise ImportError(
            "Reading the GTAP Power GDX needs the GAMS Python API (gamsapi). Install it, "
            "or export VDFB, VMFB and EVFB to CSV and pass the directory."
        ) from exc
    ws = GamsWorkspace(system_directory=gams_system_dir) if gams_system_dir else GamsWorkspace()
    db = ws.add_database_from_gdx(str(Path(path).resolve()))
    names = {s.name for s in db}
    out = {}
    for s in symbols:
        if s not in names:
            if optional:
                continue
            raise KeyError(f"{path} does not contain {s}.")
        rows = [[str(k).strip() for k in rec.keys] + [float(rec.value)] for rec in db[s]]
        dims = len(rows[0]) - 1 if rows else 3
        out[s] = pd.DataFrame(rows, columns=[f"d{i + 1}" for i in range(dims)] + ["value"])
    return out


def load_gtap_power(source: Path, emissions_gdx: Optional[Path] = None,
                    gams_system_dir: Optional[str] = None) -> GtapPower:
    """Read VDFB, VMFB and EVFB from the GTAP Power GDX or a CSV directory."""
    source = Path(source)
    if source.is_dir():
        read = {name: pd.read_csv(source / f"{name}.csv") for name in ("VDFB", "VMFB", "EVFB")}
        emis = None
        if (source / "MDF.csv").exists():
            frames = [pd.read_csv(source / f"{s}.csv") for s in ("MDF", "MMF") if (source / f"{s}.csv").exists()]
            emis = pd.concat(frames, ignore_index=True)
    else:
        read = _read_gdx(source, ("VDFB", "VMFB", "EVFB"), gams_system_dir)
        emis = None
        if emissions_gdx is not None:
            e = _read_gdx(Path(emissions_gdx), ("MDF", "MMF"), gams_system_dir, optional=True)
            emis = pd.concat(list(e.values()), ignore_index=True) if e else None

    gtap = GtapPower(
        vdfb=_normalise_records(read["VDFB"], "COMM"),
        vmfb=_normalise_records(read["VMFB"], "COMM"),
        evfb=_normalise_records(read["EVFB"], "ENDW"),
    )
    if emis is not None and len(emis):
        emis = _normalise_records(emis, "COMM")
        gtap.emissions = emis.groupby(["ACTS", "REG"], as_index=False)["value"].sum()
    return gtap


# ---------------------------------------------------------------------------
# Region mapping and per-country GTAP shares
# ---------------------------------------------------------------------------

def gtap_regions_for(countries: Iterable[str], gtap_regions: set[str],
                     overrides: Optional[dict[str, list[str]]] = None) -> dict[str, list[str]]:
    """GTAP region(s) supplying the shares of each ICIO country. ROW takes every
    GTAP region not used by another ICIO country."""
    overrides = {k.upper(): [r.upper() for r in v] for k, v in (overrides or {}).items()}
    countries = [c.upper() for c in countries]
    mapping: dict[str, list[str]] = {}
    for c in countries:
        if c == "ROW":
            continue
        regs = overrides.get(c) or ICIO_TO_GTAP_REGION.get(c) or [c]
        regs = [r for r in regs if r in gtap_regions]
        if regs:
            mapping[c] = regs
    used = {r for regs in mapping.values() for r in regs}
    rest = sorted(gtap_regions - used)
    if "ROW" in countries:
        mapping["ROW"] = overrides.get("ROW") or rest
    for c in countries:
        if c not in mapping:
            LOG.warning("%s: no GTAP region; using the rest-of-world GTAP regions.", c)
            mapping[c] = rest
    return mapping


@dataclass
class CountryShares:
    country: str
    techs: list[str]
    sales_by_sector: dict[str, np.ndarray]     # ICIO purchasing sector -> tech shares
    elec_block: np.ndarray                     # tech x tech (supplier x buyer) values
    dom_inputs: dict[str, np.ndarray]          # ICIO input sector -> tech levels (domestic)
    imp_inputs: dict[str, np.ndarray]          # ICIO input sector -> tech levels (imported)
    factor: np.ndarray                         # tech factor payments
    output: np.ndarray                         # tech output (cost side)
    emission_weights: np.ndarray               # tech shares of electricity emissions
    gas_weights: dict[str, float] = field(default_factory=dict)

    @property
    def va_share(self) -> np.ndarray:
        return np.divide(self.factor, self.output, out=np.zeros_like(self.factor), where=self.output > 0)


def _allocate(values: pd.Series, weights: dict[str, pd.Series]) -> pd.Series:
    """Map GTAP-coded values to ICIO sectors, splitting one-to-many codes."""
    out: dict[str, float] = {}
    for code, v in values.items():
        target = GTAP_TO_ICIO.get(code)
        if target is None:
            continue
        if isinstance(target, list):
            w = weights.get(code)
            if w is None or w.sum() <= 0:
                w = pd.Series(1.0 / len(target), index=target)
            for s in target:
                out[s] = out.get(s, 0.0) + float(v) * float(w.get(s, 0.0))
        else:
            out[target] = out.get(target, 0.0) + float(v)
    return pd.Series(out, dtype=float)


def _icio_output_weights(country: str, X: pd.Series) -> dict[str, pd.Series]:
    out = {}
    sector_x = {}
    for key, x in X.items():
        c, s = _key_parts(key)
        if c == country:
            b = base_sector(s)
            sector_x[b] = sector_x.get(b, 0.0) + float(x)
    for code, target in GTAP_TO_ICIO.items():
        if isinstance(target, list):
            w = pd.Series({s: sector_x.get(s, 0.0) for s in target})
            out[code] = w / w.sum() if w.sum() > 0 else pd.Series(1.0 / len(target), index=target)
    return out


def country_shares(gtap: GtapPower, country: str, regions: list[str], X: pd.Series) -> Optional[CountryShares]:
    def sub(df):
        return df[df["REG"].isin(regions)]

    vdfb, vmfb, evfb = sub(gtap.vdfb), sub(gtap.vmfb), sub(gtap.evfb)
    weights = _icio_output_weights(country, X)

    cost = lambda df: df[df["ACTS"].isin(ACTIVITIES)].groupby("ACTS")["value"].sum()  # noqa: E731
    output = (cost(vdfb).add(cost(vmfb), fill_value=0).add(
        evfb[evfb["ACTS"].isin(ACTIVITIES)].groupby("ACTS")["value"].sum(), fill_value=0))
    output = output.reindex(ACTIVITIES).fillna(0.0)
    techs = [t for t in ACTIVITIES if output[t] > 0]
    if not techs:
        return None
    idx = {t: i for i, t in enumerate(techs)}
    k = len(techs)

    # Sales: electricity commodities bought by each purchasing activity.
    elec_sales = vdfb[vdfb["COMM"].isin(techs)]
    by_sector: dict[str, np.ndarray] = {}
    for comm, grp in elec_sales[~elec_sales["ACTS"].isin(ACTIVITIES)].groupby("COMM"):
        alloc = _allocate(grp.groupby("ACTS")["value"].sum(), weights)
        for s, v in alloc.items():
            by_sector.setdefault(s, np.zeros(k))[idx[comm]] += v
    sales_by_sector = {s: v / v.sum() for s, v in by_sector.items() if v.sum() > 0}

    block = np.zeros((k, k))
    eb = elec_sales[elec_sales["ACTS"].isin(techs)].groupby(["COMM", "ACTS"])["value"].sum()
    for (comm, act), v in eb.items():
        block[idx[comm], idx[act]] += v

    def inputs(df):
        res: dict[str, np.ndarray] = {}
        rows = df[df["ACTS"].isin(techs)]
        for act, grp in rows.groupby("ACTS"):
            g = grp.groupby("COMM")["value"].sum()
            alloc = _allocate(g.drop(labels=[c for c in g.index if c in ACTIVITIES], errors="ignore"), weights)
            elec = float(g.reindex(ACTIVITIES).fillna(0.0).sum())
            if elec:
                alloc[ELECTRICITY_SECTOR] = alloc.get(ELECTRICITY_SECTOR, 0.0) + elec
            for s, v in alloc.items():
                res.setdefault(s, np.zeros(k))[idx[act]] += v
        return res

    dom_inputs = inputs(vdfb)
    imp_inputs = inputs(vmfb)
    factor = (evfb[evfb["ACTS"].isin(techs)].groupby("ACTS")["value"].sum()
              .reindex(techs).fillna(0.0).to_numpy())

    # Emission weights: GTAP CO2 by activity, else fossil-fuel purchases.
    emis = None
    if gtap.emissions is not None:
        e = gtap.emissions[gtap.emissions["REG"].isin(regions) & gtap.emissions["ACTS"].isin(techs)]
        emis = e.groupby("ACTS")["value"].sum().reindex(techs).fillna(0.0).to_numpy()
    if emis is None or emis.sum() <= 0:
        fuel = pd.concat([vdfb, vmfb])
        fuel = fuel[fuel["COMM"].isin(FOSSIL_FUELS) & fuel["ACTS"].isin(techs)]
        emis = fuel.groupby("ACTS")["value"].sum().reindex(techs).fillna(0.0).to_numpy()
    out_arr = output.reindex(techs).to_numpy()
    emission_weights = emis / emis.sum() if emis.sum() > 0 else out_arr / out_arr.sum()

    # Base-load / peak split of additional gas generation: incumbent sales.
    gas = {}
    gas_sales = vdfb[vdfb["COMM"].isin([g for g in GAS_GENERATION if g in techs])].groupby("COMM")["value"].sum()
    if gas_sales.sum() <= 0:
        gas_sales = output.reindex([g for g in GAS_GENERATION if g in techs])
    if gas_sales.sum() > 0:
        gas = {g: float(v / gas_sales.sum()) for g, v in gas_sales.items() if v > 0}

    return CountryShares(
        country=country, techs=techs, sales_by_sector=sales_by_sector,
        elec_block=block, dom_inputs=dom_inputs, imp_inputs=imp_inputs,
        factor=factor, output=out_arr, emission_weights=emission_weights,
        gas_weights=gas,
    )


# ---------------------------------------------------------------------------
# ICIO split
# ---------------------------------------------------------------------------

@dataclass
class ElectricitySplit:
    parent_keys: dict[str, str]                 # country -> parent io_key
    tech_keys: dict[str, list[str]]             # country -> new io_keys (ordered as shares.techs)
    shares: dict[str, CountryShares]
    regions: dict[str, list[str]]

    def tech_of(self, key: str) -> str:
        return key.rsplit("_", 1)[1]

    def gas_keys(self, country: str, purchaser_sector: str = "62T63") -> dict[str, float]:
        """
        New io_keys and weights for additional gas generation (base load /
        peak): the purchaser sector's GTAP demand for GasBL and GasP (CMN,
        which contains ICIO 62T63, for data centres) if it buys both,
        otherwise incumbent sales of each.
        """
        s = self.shares.get(country)
        if s is None:
            return {}
        weights = s.gas_weights
        demand = s.sales_by_sector.get(purchaser_sector)
        if demand is not None:
            own = {g: float(demand[s.techs.index(g)]) for g in GAS_GENERATION if g in s.techs}
            if own and sum(own.values()) > 0 and all(v > 0 for v in own.values()):
                total = sum(own.values())
                weights = {g: v / total for g, v in own.items()}
        return {f"{self.parent_keys[country]}_{g}": w for g, w in weights.items()}


def _parent_key(country: str, keys: set[str]) -> Optional[str]:
    for code in (ELECTRICITY_SECTOR, "D35"):
        k = f"{country}_{code}"
        if k in keys:
            return k
    return None


def ras_full_table(P, N, row_targets, col_targets, max_iter=20000, tol=1e-9, label="ICIO"):
    """
    Biproportional (RAS) balance of a whole table, negative cells held fixed
    (the signed routine of cswans46/baltic, ``icio_projection.ras``).

    ``P`` is the non-negative part of the seed (dense), ``N`` the negative
    part (dense or scipy sparse, values <= 0). Finds row and column factors
    r, s with  r_i (P s)_i + (N 1)_i = u_i  and  s_j (P' r)_j + (1'N)_j = v_j,
    using matrix-vector products only, so the full ICIO (some 5,000 x 5,500
    cells) balances in seconds. Returns the factors and convergence info;
    the balanced positive part is diag(r) P diag(s).
    """
    u = np.asarray(row_targets, float) - np.asarray(N.sum(axis=1)).ravel()
    v = np.asarray(col_targets, float) - np.asarray(N.sum(axis=0)).ravel()
    u, v = np.maximum(u, 0.0), np.maximum(v, 0.0)
    if v.sum() > 0:
        v *= u.sum() / v.sum()
    r = np.ones(P.shape[0])
    s = np.ones(P.shape[1])
    no_row = (u > 0) & (P.sum(axis=1) <= 0)
    no_col = (v > 0) & (P.sum(axis=0) <= 0)
    if no_row.any() or no_col.any():
        LOG.warning("%s: %d rows / %d columns have a target but no seed support.",
                    label, int(no_row.sum()), int(no_col.sum()))
    scale = np.maximum(np.abs(u), 1.0), np.maximum(np.abs(v), 1.0)
    err = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        ps = P @ s
        r = np.divide(u, ps, out=np.ones_like(u), where=ps > 0)
        pr = P.T @ r
        s = np.divide(v, pr, out=np.ones_like(v), where=pr > 0)
        row_err = np.abs(r * (P @ s) - u)
        row_err[no_row] = 0.0
        err = float((row_err / scale[0]).max())
        if err < tol:
            break
    col_err = np.abs(s * (P.T @ r) - v)
    col_err[no_col] = 0.0
    err = max(err, float((col_err / scale[1]).max()))
    if err > 1e-6:
        LOG.warning("%s: RAS did not fully converge after %d iterations (max relative error %.3e).",
                    label, it, err)
    return r, s, {"iterations": it, "max_error": err}


def split_icio_electricity(
    A: pd.DataFrame,
    X: pd.Series,
    FD: pd.DataFrame,
    gtap: GtapPower,
    countries: Optional[Iterable[str]] = None,
    region_overrides: Optional[dict[str, list[str]]] = None,
    max_iter: int = 20000,
    tol: float = 1e-9,
):
    """
    Split <country>_35 into GTAP-Power technologies for every country, then
    balance the whole ICIO at once.

    Seeds: every block of the ICIO electricity sector is shared out with the
    GTAP shares of the same block: output by technology output shares, value
    added by factor-payment shares, each intermediate input by the
    technologies' purchases of it (domestic VDFB, imported VMFB), the
    electricity-to-electricity block by the GTAP technology block, and sales
    by purchasers' technology mix. Electricity traded between countries is
    seeded with the seller's sales mix times the buyer's input mix.

    Balance: one RAS of the full table (intermediates, final demand and
    value added, all countries together):

        [ Z   F ]   rows:    every industry sums to its output x;
        [ V   0 ]            value added of each country sums to its GDP
                    columns: every industry sums to its output x;
                             every final-demand column keeps its total

    Every industry keeps its output (technologies at their GTAP output
    shares), every country keeps its value added and every final-demand
    column its total. No cell is pinned: an input row such as gas to
    electricity can move between the electricity technologies and other
    buyers, which is what lets GTAP's technology structure and ICIO's
    totals be reconciled without an ad hoc blend. Negative cells
    (inventories, net taxes) are held fixed.

    The ICIO flows into and out of the electricity sector are kept in the
    seeds; its purchases from itself are replaced by the GTAP
    technology-to-technology flows (mostly generation sold to TnD), which
    GTAP-Power records separately. With g the GTAP share of internal flows in
    technology output, total technology output is (x_p - Z_pp) / (1 - g),
    shared by GTAP output shares.
    """
    from scipy import sparse

    keys = list(A.index)
    key_set = set(keys)
    n = len(keys)
    all_countries = list(dict.fromkeys(_key_parts(k)[0] for k in keys))
    countries = [c.upper() for c in (countries or all_countries)]
    regions = gtap_regions_for(all_countries, gtap.regions, region_overrides)

    x = X.reindex(keys).to_numpy(dtype=float)
    Z = A.to_numpy(dtype=float) * x[None, :]
    F = FD.reindex(keys).to_numpy(dtype=float)
    nf = F.shape[1]
    va = x - Z.sum(axis=0)
    pos = {k: i for i, k in enumerate(keys)}
    country_of = np.array([_key_parts(k)[0] for k in keys])
    sector_of = np.array([base_sector(_key_parts(k)[1]) for k in keys])

    parents: dict[str, str] = {}
    shares: dict[str, CountryShares] = {}
    for c in countries:
        p = _parent_key(c, key_set)
        if p is None or x[pos[p]] <= 0:
            continue
        s = country_shares(gtap, c, regions.get(c, []), X)
        if s is None:
            LOG.warning("%s: no GTAP electricity activity; %s not split.", c, p)
            continue
        parents[c], shares[c] = p, s
    if not parents:
        raise ValueError("No electricity sector could be split.")
    parent_idx = {pos[p]: c for c, p in parents.items()}

    def normalise(w):
        w = np.asarray(w, float)
        return w / w.sum() if w.sum() > 0 else None

    # ---- 1. GTAP-share seeds for each country's electricity block --------
    def seed(c, p):
        s, i = shares[c], pos[p]
        kk = len(s.techs)
        out_share = s.output / s.output.sum()
        E = s.elec_block
        g = min(E.sum() / s.output.sum(), 0.95) if E.sum() > 0 else Z[i, i] / x[i]
        x_t = (x[i] - Z[i, i]) / (1.0 - g) * out_share
        other = np.array([j for j in range(n) if j != i])
        internal = x_t.sum() - (x[i] - Z[i, i])
        TL = (E / E.sum() if E.sum() > 0 else np.outer(out_share, out_share)) * internal

        R = np.zeros((kk, n))
        mix = np.zeros(kk)
        for j in other:
            if country_of[j] == c:
                w = s.sales_by_sector.get(sector_of[j])
                if w is not None:
                    R[:, j] = w
                    mix += w * Z[i, j]
        mix = normalise(mix)
        if mix is None:
            mix = out_share
        for j in other:
            if not R[:, j].any():
                R[:, j] = mix
        TR = R[:, other] * Z[i, other][None, :]
        TF = mix[:, None] * F[i, :][None, :]

        tot = sum(s.dom_inputs.values(), np.zeros(kk)) + sum(s.imp_inputs.values(), np.zeros(kk))
        fallback = normalise(tot)
        if fallback is None:
            fallback = out_share
        BL = np.zeros((len(other), kk))
        for r, j in enumerate(other):
            if Z[j, i] == 0:
                continue
            if country_of[j] == c:
                w = normalise(s.dom_inputs.get(sector_of[j], np.zeros(kk)))
            else:
                w = normalise(s.imp_inputs.get(sector_of[j], np.zeros(kk)))
                if w is None:
                    w = normalise(s.dom_inputs.get(sector_of[j], np.zeros(kk)))
            BL[r] = Z[j, i] * (w if w is not None else fallback)
        factor = normalise(s.factor)
        VA = va[i] * (factor if factor is not None else out_share)
        return {"other": other, "TL": TL, "TR": TR, "TF": TF, "BL": BL, "VA": VA, "x": x_t}

    blocks = {c: seed(c, p) for c, p in parents.items()}

    # ---- 2. Assemble the seed table ---------------------------------------
    order: list[tuple[str, object]] = []
    for k in keys:
        i = pos[k]
        if i in parent_idx:
            c = parent_idx[i]
            order += [("tech", (c, t)) for t in range(len(shares[c].techs))]
        else:
            order.append(("orig", i))
    n2 = len(order)
    new_index = {(kind, ref): r for r, (kind, ref) in enumerate(order)}
    orig_rows = [ref for kind, ref in order if kind == "orig"]
    orig_pos = np.array([new_index[("orig", j)] for j in orig_rows])
    tech_pos = {c: np.array([new_index[("tech", (c, t))] for t in range(len(shares[c].techs))])
                for c in parents}

    Z2 = np.zeros((n2, n2))
    F2 = np.zeros((n2, nf))
    va2 = np.zeros(n2)
    x2 = np.zeros(n2)
    Z2[np.ix_(orig_pos, orig_pos)] = Z[np.ix_(orig_rows, orig_rows)]
    F2[orig_pos] = F[orig_rows]
    va2[orig_pos] = va[orig_rows]
    x2[orig_pos] = x[orig_rows]
    for c, b in blocks.items():
        tp = tech_pos[c]
        Z2[np.ix_(tp, tp)] = b["TL"]
        F2[tp] = b["TF"]
        va2[tp] = b["VA"]
        x2[tp] = b["x"]
        for k, j in enumerate(b["other"]):
            if j in parent_idx:
                continue                                 # cross-country electricity: below
            Z2[tp, new_index[("orig", j)]] = b["TR"][:, k]
            Z2[new_index[("orig", j)], tp] = b["BL"][k]
    for c, b in blocks.items():
        other_c = {j: k for k, j in enumerate(b["other"])}
        for d, bd in blocks.items():
            if d == c:
                continue
            cell = Z[pos[parents[c]], pos[parents[d]]]
            if cell == 0:
                continue
            sales = b["TR"][:, other_c[pos[parents[d]]]]
            other_d = {j: k for k, j in enumerate(bd["other"])}
            inputs = bd["BL"][other_d[pos[parents[c]]]]
            Z2[np.ix_(tech_pos[c], tech_pos[d])] = np.outer(sales, inputs) / cell

    # ---- 3. One RAS of the full table ------------------------------------
    col_country = np.empty(n2, dtype=object)
    for r, (kind, ref) in enumerate(order):
        col_country[r] = country_of[ref] if kind == "orig" else ref[0]
    country_list = list(dict.fromkeys(col_country))
    cidx = {c: k for k, c in enumerate(country_list)}
    nc = len(country_list)
    V = np.zeros((nc, n2))
    V[[cidx[c] for c in col_country], np.arange(n2)] = va2

    seed_full = np.block([[Z2, F2], [V, np.zeros((nc, nf))]])
    row_t = np.concatenate([x2, V.sum(axis=1)])
    col_t = np.concatenate([x2, F2.sum(axis=0)])
    gap = row_t.sum() - col_t.sum()
    if abs(gap) > 1e-6 * max(1.0, abs(row_t.sum())):
        LOG.warning("ICIO totals differ by %.4g (value added vs final demand); "
                    "final-demand targets scaled to match.", gap)
    N = sparse.csr_matrix(np.minimum(seed_full, 0.0))
    P = np.maximum(seed_full, 0.0)
    del seed_full
    rr, ss, info = ras_full_table(P, N, row_t, col_t, max_iter=max_iter, tol=tol, label="Full ICIO")
    P *= rr[:, None]
    P *= ss[None, :]
    balanced = P + N.toarray()
    del P
    LOG.info("Full-table RAS: %d iterations, max relative error %.3e.", info["iterations"], info["max_error"])

    Z_seed_orig = Z2[np.ix_(orig_pos, orig_pos)]
    Z2 = balanced[:n2, :n2]
    F2 = balanced[:n2, n2:]
    va2 = balanced[n2:, :n2].sum(axis=0)
    moved = np.abs(Z2[np.ix_(orig_pos, orig_pos)] - Z_seed_orig).sum() / max(np.abs(Z_seed_orig).sum(), 1e-12)
    LOG.info("Full-table RAS moved %.3f%% of the original intermediate flows.", 100 * moved)

    # ---- 4. Outputs and diagnostics --------------------------------------
    new_keys = [None] * n2
    tech_keys: dict[str, list[str]] = {}
    for j, r in zip(orig_rows, orig_pos):
        new_keys[r] = keys[j]
    for c in parents:
        tech_keys[c] = [f"{parents[c]}_{t}" for t in shares[c].techs]
        for r, key in zip(tech_pos[c], tech_keys[c]):
            new_keys[r] = key

    diagnostics = []
    for c in parents:
        s, tp = shares[c], tech_pos[c]
        kk = len(s.techs)
        out_share = s.output / s.output.sum()
        gtap_va_share = np.divide(s.factor, s.output, out=np.zeros(kk), where=s.output > 0)
        for t, tech in enumerate(s.techs):
            r = tp[t]
            diagnostics.append({
                "country": c, "gtap_regions": " ".join(regions.get(c, [])), "technology": tech,
                "io_key": tech_keys[c][t], "output_usd_mn": x2[r], "output_share": out_share[t],
                "value_added_usd_mn": va2[r],
                "value_added_share_of_output": va2[r] / x2[r] if x2[r] else np.nan,
                "gtap_value_added_share_of_output": gtap_va_share[t],
                "seed_value_added_usd_mn": blocks[c]["VA"][t],
                "gtap_output": s.output[t], "emission_share": s.emission_weights[t],
                "gas_weight": s.gas_weights.get(tech, 0.0),
                "ras_iterations": info["iterations"], "ras_max_error": info["max_error"],
                "original_flows_moved_pct": 100 * moved,
            })

    A2 = np.divide(Z2, x2[None, :], out=np.zeros_like(Z2), where=x2[None, :] > 0)
    A_new = pd.DataFrame(A2, index=new_keys, columns=new_keys)
    X_new = pd.Series(x2, index=new_keys, name=X.name)
    FD_new = pd.DataFrame(F2, index=new_keys, columns=FD.columns)

    split = ElectricitySplit(parent_keys=parents, tech_keys=tech_keys, shares=shares, regions=regions)
    LOG.info("Split electricity into GTAP-Power technologies for %d countries (%d -> %d industries).",
             len(parents), n, len(new_keys))
    return A_new, X_new, FD_new, split, pd.DataFrame(diagnostics)


def split_emissions_frame(emissions: pd.DataFrame, split: ElectricitySplit) -> pd.DataFrame:
    """Split each country's electricity emissions row across its technologies."""
    frames = []
    drop = set()
    for c, parent in split.parent_keys.items():
        row = emissions.loc[emissions["io_key"].eq(parent)]
        if row.empty:
            continue
        if len(row) != 1:
            raise ValueError(f"Emissions extension must contain one row for {parent}.")
        drop.add(parent)
        base = row.iloc[0]
        for key, w in zip(split.tech_keys[c], split.shares[c].emission_weights):
            new = base.copy()
            new["io_key"] = key
            new["ghg_tonnes_co2e"] = float(base["ghg_tonnes_co2e"]) * float(w)
            if "source" in new.index:
                new["source"] = f"{base['source']}; gtap_power_split"
            frames.append(new)
    rest = emissions.loc[~emissions["io_key"].isin(drop)]
    return pd.concat([rest, pd.DataFrame(frames)], ignore_index=True)


def write_diagnostics(out_dir: Path, diagnostics: pd.DataFrame, split: ElectricitySplit) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diagnostics.to_csv(out_dir / "electricity_split_technologies.csv", index=False)
    pd.DataFrame(
        [{"icio_country": c, "gtap_regions": " ".join(r)} for c, r in split.regions.items()]
    ).to_csv(out_dir / "electricity_split_regions.csv", index=False)
