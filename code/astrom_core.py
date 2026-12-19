"""Self-contained, offline Gaia DR4 Along-Scan (AL), Joint RV & 3D Imaging Astrometry Engine (v2).

Pure Python stdlib + numpy + scipy only (zero pandas, zero network imports, zero warning suppression).
Implements:
  - Raw ESA Gaia DR4 DATAMODEL_STANDARD CSV transit aggregation supporting BOTH AGIS
    (used_by_agis_al) and official Gaia DR4 EPOCH_FLAGS_NSS (al_used / al_ccd_used) masks.
  - Exact time-system alignment to BJD_TDB: IAU 2006 TCB -> TDB for Gaia DR4 AL & EpochRV,
    exact leap-second UTC -> TDB for Hebrard+2016 SOPHIE RVs, native BJD_TDB for Morgan+2025 HPF.
  - Certified preceding/following FoV bit (transit_id >> 15) & 1 and exact secular perspective
    acceleration + parallax-rate subtraction for nearby stars.
  - Directional covariance-projected acceleration uncertainty sqrt(u^T Cov u).
  - Weighted linear least-squares solvers (5p, 6p_phys, 7p, 9p, Thiele-Innes orbit) with exact
    profile-likelihood jitter AND 100-day exponential-kernel correlated-noise GP profiling.
  - Full physical 3D two-body sky+RV model for HR 2562 B (+ optional inner c) against 70 Gaia AL
    transits, 35 valid Gaia EpochRVs, and 20 Roberts+2025 GPI/SPHERE/GRAVITY epochs with full
    2x2 |rho| <= 0.968 covariance blocks.
  - Full joint AL + SOPHIE (+ optional BIS/slope, + Morgan HPF, + inner b,c astrometric reflex)
    solver fitting HIP 65407 b & c FREE with separate SOPHIE/SOPHIE+ jitters.
  - Deterministic 4-chain Metropolis-Hastings MCMC with Vehtari+2021 split-Rhat, bulk/tail ESS,
    exact Thiele-Innes -> uniform-amplitude/isotropic-orientation Jacobian reweighting, and
    per-draw node-averaged 2027-2028 ephemeris forecasts.
"""
from __future__ import annotations

import csv
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy import linalg, optimize, stats

JD_GAIA_ZERO_TCB = 2455197.5
JD_DR4_REF_TCB = 2457936.875
NS_PER_DAY = 86400.0e9
DAYS_PER_JY = 365.25
L_B_IAU2006 = 1.550519768e-8
JD_TCB_TDB_EPOCH = 2443144.5003725
KM_S_PER_PC_YR = 977792.221673
AU_YR_TO_MS = 4740.470463533349
MSUN_PER_MJUP = 1047.5655
G_AU3_MSUN_YR2 = 4.0 * math.pi * math.pi


def _parse_tuple_float(s: str) -> np.ndarray:
    s = s.strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    if not s:
        return np.array([], dtype=float)
    out = []
    for tok in s.split(","):
        t = tok.strip()
        if not t or t.lower() in ("nan", "null", "none"):
            out.append(float("nan"))
        else:
            out.append(float(t))
    return np.asarray(out, dtype=float)


def _parse_tuple_bool(s: str) -> np.ndarray:
    s = s.strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    if not s:
        return np.array([], dtype=bool)
    return np.asarray([t.strip().lower() == "true" for t in s.split(",") if t.strip()], dtype=bool)


def tcb_jd_to_tdb_jd(jd_tcb: np.ndarray) -> np.ndarray:
    dt_sec = L_B_IAU2006 * (jd_tcb - JD_TCB_TDB_EPOCH) * 86400.0 + 6.55e-5
    return jd_tcb - dt_sec / 86400.0


def utc_jd_to_tdb_jd(jd_utc: np.ndarray) -> np.ndarray:
    """Convert BJD_UTC (e.g. Hebrard+2016 SOPHIE table) to BJD_TDB using exact leap seconds."""
    # TAI - UTC: 34 s (2009-01-01..2012-07-01), 35 s (2012-07-01..2015-07-01),
    # 36 s (2015-07-01..2017-01-01), 37 s (2017-01-01+); TT - TAI = 32.184 s.
    j = np.asarray(jd_utc, dtype=float)
    leap = np.where(j < 2456109.5, 34.0, np.where(j < 2457204.5, 35.0, np.where(j < 2457754.5, 36.0, 37.0)))
    # Include periodic TDB - TT term (~1.66 ms * sin(g))
    g = np.deg2rad(357.53 + 0.98560028 * (j - 2451545.0))
    dt_sec = leap + 32.184 + 0.001657 * np.sin(g)
    return j + dt_sec / 86400.0


def solve_kepler(mean_anom: np.ndarray, ecc: float, max_iter: int = 15) -> np.ndarray:
    m = np.mod(mean_anom, 2.0 * np.pi)
    if ecc < 1e-12:
        return m
    e_a = m + ecc * np.sin(m) + 0.5 * (ecc * ecc) * np.sin(2.0 * m)
    for _ in range(max_iter):
        s_e = np.sin(e_a)
        c_e = np.cos(e_a)
        f = e_a - ecc * s_e - m
        fp = 1.0 - ecc * c_e
        fpp = ecc * s_e
        step = f / (fp - 0.5 * f * fpp / fp)
        e_a = e_a - step
        if float(np.max(np.abs(step))) < 1e-13:
            break
    return e_a


def kepler_xy(t_bjd: np.ndarray, period_d: float, t0_bjd: float, ecc: float) -> tuple[np.ndarray, np.ndarray]:
    mean_anom = 2.0 * np.pi * (t_bjd - t0_bjd) / period_d
    e_a = solve_kepler(mean_anom, ecc)
    return np.cos(e_a) - ecc, math.sqrt(max(0.0, 1.0 - ecc * ecc)) * np.sin(e_a)


def rv_kepler_basis(t_bjd: np.ndarray, period_d: float, tp_bjd: float, ecc: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (cos(nu) + e, sin(nu)) basis vectors so RV = K_c*(cos nu + e) - K_s*sin nu."""
    mean_anom = 2.0 * np.pi * (t_bjd - tp_bjd) / period_d
    e_a = solve_kepler(mean_anom, ecc)
    c_e, s_e = np.cos(e_a), np.sin(e_a)
    den = 1.0 - ecc * c_e
    cos_nu = (c_e - ecc) / den
    sin_nu = math.sqrt(max(0.0, 1.0 - ecc * ecc)) * s_e / den
    return cos_nu + ecc, sin_nu


def thiele_innes_to_campbell(A: float, B: float, F: float, G: float) -> dict[str, float]:
    """Gaia NSS Halbwachs+2023 convention: Delta_Dec = A*X + F*Y, Delta_RA* = B*X + G*Y."""
    u = 0.5 * (A * A + B * B + F * F + G * G)
    v = A * G - B * F
    disc = max(0.0, u * u - v * v)
    a0 = math.sqrt(max(0.0, u + math.sqrt(disc)))
    if a0 <= 0.0:
        return {"a0_mas": 0.0, "inc_deg": 90.0, "Omega_deg": 0.0, "omega_deg": 0.0}
    cos_i = max(-1.0, min(1.0, v / (a0 * a0)))
    inc_deg = math.degrees(math.acos(cos_i))
    om_p_Om = math.atan2(B - F, A + G)
    om_m_Om = math.atan2(-B - F, A - G)
    omega_deg = math.degrees(0.5 * (om_p_Om + om_m_Om)) % 360.0
    Omega_deg = math.degrees(0.5 * (om_p_Om - om_m_Om)) % 360.0
    if Omega_deg >= 180.0:
        Omega_deg -= 180.0
        omega_deg = (omega_deg + 180.0) % 360.0
    return {"a0_mas": float(a0), "inc_deg": float(inc_deg), "Omega_deg": float(Omega_deg), "omega_deg": float(omega_deg)}


def campbell_to_ti(a0: float, inc_deg: float, Omega_deg: float, omega_deg: float) -> tuple[float, float, float, float]:
    ci = math.cos(math.radians(inc_deg))
    cO, sO = math.cos(math.radians(Omega_deg)), math.sin(math.radians(Omega_deg))
    co, so = math.cos(math.radians(omega_deg)), math.sin(math.radians(omega_deg))
    A = a0 * (co * cO - so * sO * ci)
    B = a0 * (co * sO + so * cO * ci)
    F = a0 * (-so * cO - co * sO * ci)
    G = a0 * (-so * sO + co * cO * ci)
    return A, B, F, G


def accel_mag_and_projected_err(a_ra: float, a_dec: float, cov_2x2: np.ndarray) -> tuple[float, float]:
    """Compute |a| and directional covariance-projected uncertainty sqrt(u^T Cov u)."""
    mag = math.hypot(a_ra, a_dec)
    if mag <= 1e-12:
        return 0.0, math.sqrt(max(0.0, 0.5 * float(cov_2x2[0, 0] + cov_2x2[1, 1])))
    u = np.array([a_ra / mag, a_dec / mag], dtype=float)
    var_proj = float(u @ cov_2x2 @ u)
    return mag, math.sqrt(max(0.0, var_proj))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))


def group_transits_by_gap(bjd_tdb: np.ndarray, gap_days: float = 4.0) -> list[np.ndarray]:
    """Partition sorted transit indices into observing groups separated by > gap_days."""
    n = len(bjd_tdb)
    if n == 0:
        return []
    groups: list[list[int]] = [[0]]
    for i in range(1, n):
        if float(bjd_tdb[i] - bjd_tdb[i - 1]) > gap_days:
            groups.append([i])
        else:
            groups[-1].append(i)
    return [np.asarray(g, dtype=int) for g in groups]


@dataclass
class TransitALData:
    source_id: str
    ra0_deg: float
    dec0_deg: float
    n_total_transits: int
    n_good_transits: int
    transit_id: np.ndarray
    t_yr: np.ndarray
    bjd_tdb: np.ndarray
    psi_rad: np.ndarray
    sin_psi: np.ndarray
    cos_psi: np.ndarray
    plx_fac: np.ndarray
    w_al: np.ndarray
    sigma_al: np.ndarray
    n_ccd_used: np.ndarray
    fov: np.ndarray
    gates_str: list[str]
    multipeak: np.ndarray
    blended: np.ndarray


def subset_al(al: TransitALData, mask: np.ndarray) -> TransitALData:
    idx = np.where(mask)[0]
    return TransitALData(
        source_id=al.source_id, ra0_deg=al.ra0_deg, dec0_deg=al.dec0_deg,
        n_total_transits=al.n_total_transits, n_good_transits=int(len(idx)),
        transit_id=al.transit_id[mask], t_yr=al.t_yr[mask], bjd_tdb=al.bjd_tdb[mask],
        psi_rad=al.psi_rad[mask], sin_psi=al.sin_psi[mask], cos_psi=al.cos_psi[mask],
        plx_fac=al.plx_fac[mask], w_al=al.w_al[mask], sigma_al=al.sigma_al[mask],
        n_ccd_used=al.n_ccd_used[mask], fov=al.fov[mask],
        gates_str=[al.gates_str[int(i)] for i in idx],
        multipeak=al.multipeak[mask], blended=al.blended[mask],
    )


def _load_nss_flag_map(nss_flags_path: str | pathlib.Path) -> dict[int, tuple[bool, np.ndarray]]:
    out: dict[int, tuple[bool, np.ndarray]] = {}
    p = pathlib.Path(nss_flags_path)
    if not p.exists() or p.stat().st_size == 0:
        return out
    with open(p, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                tid = int(row["transit_id"])
            except (KeyError, ValueError):
                continue
            al_used = str(row.get("al_used", "")).strip().lower() == "true"
            ccd_mask = _parse_tuple_bool(row.get("al_ccd_used", ""))
            out[tid] = (al_used, ccd_mask)
    return out


def load_dr4_epoch_astrometry(
    csv_path: str | pathlib.Path,
    *,
    min_ccds: int = 3,
    rv_kms: float = 0.0,
    plx_mas_persp: float = 0.0,
    pmra_persp: float = 0.0,
    pmdec_persp: float = 0.0,
    nss_flags_path: str | pathlib.Path | None = None,
) -> TransitALData:
    """Parse raw ESA Gaia DR4 DATAMODEL_STANDARD CSV using AGIS or official NSS masks."""
    nss_map = _load_nss_flag_map(nss_flags_path) if nss_flags_path is not None else None
    tids, t_yrs, bjds, psis, pfacs, wals, sigs, nccds, fovs, gates_l, mps, bls = ([] for _ in range(12))
    sid = ""
    ra0 = 0.0
    dec0 = 0.0
    n_total = 0

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            n_total += 1
            if not sid:
                sid = str(row["source_id"]).strip()
                ra0 = float(row["ra0"])
                dec0 = float(row["dec0"])
            tid_int = int(row["transit_id"])
            pos = _parse_tuple_float(row["centroid_pos_al"])
            err = _parse_tuple_float(row["centroid_pos_error_al"])
            t_ns = _parse_tuple_float(row["obs_time_tcb"])
            ang = _parse_tuple_float(row["scan_pos_angle"])
            if nss_map is not None:
                if tid_int not in nss_map:
                    continue
                al_used_flag, ccd_used = nss_map[tid_int]
                if not al_used_flag:
                    continue
                used = ccd_used
            else:
                used = _parse_tuple_bool(row["used_by_agis_al"])
            if len(used) == 0 or len(pos) != len(used) or len(err) != len(used):
                continue
            mask = used & np.isfinite(pos) & np.isfinite(err) & (err > 0.0) & np.isfinite(t_ns) & np.isfinite(ang)
            n_ok = int(np.sum(mask))
            if n_ok < (1 if nss_map is not None else min_ccds):
                continue
            w = 1.0 / (err[mask] ** 2)
            wsum = float(np.sum(w))
            w_mean = float(np.sum(w * pos[mask]) / wsum)
            sig_mean = 1.0 / math.sqrt(wsum)
            t_ns_mean = float(np.sum(w * t_ns[mask]) / wsum)
            ar = np.deg2rad(ang[mask])
            psi_m = math.atan2(float(np.sum(w * np.sin(ar))), float(np.sum(w * np.cos(ar))))
            bary_str = row.get("obs_time_bary_corr", "").strip()
            bary_ns = float(bary_str) if bary_str and bary_str.lower() != "nan" else 0.0
            jd_bary_tcb = JD_GAIA_ZERO_TCB + (t_ns_mean + bary_ns) / NS_PER_DAY
            t_yr = (jd_bary_tcb - JD_DR4_REF_TCB) / DAYS_PER_JY
            bjd_tdb = float(tcb_jd_to_tdb_jd(np.array([jd_bary_tcb]))[0])
            fov_bit = (tid_int >> 15) & 1

            tids.append(tid_int); t_yrs.append(t_yr); bjds.append(bjd_tdb); psis.append(psi_m)
            pfacs.append(float(row["parallax_factor_al"])); wals.append(w_mean); sigs.append(sig_mean)
            nccds.append(n_ok); fovs.append(fov_bit); gates_l.append(str(row.get("gates", "")).strip())
            mps.append(str(row.get("multipeak", "")).strip().lower() == "true")
            bls.append(str(row.get("blended", "")).strip().lower() == "true")

    order = np.argsort(t_yrs)
    t_yr_arr = np.asarray(t_yrs, dtype=float)[order]
    bjd_arr = np.asarray(bjds, dtype=float)[order]
    psi_arr = np.asarray(psis, dtype=float)[order]
    sin_p, cos_p = np.sin(psi_arr), np.cos(psi_arr)
    pfac_arr = np.asarray(pfacs, dtype=float)[order]
    w_al_arr = np.asarray(wals, dtype=float)[order]
    sig_arr = np.asarray(sigs, dtype=float)[order]

    if rv_kms != 0.0 and plx_mas_persp > 0.0:
        fac = -2.0 * (rv_kms / KM_S_PER_PC_YR) * (plx_mas_persp / 1000.0)
        a_p_ra = fac * pmra_persp
        a_p_dec = fac * pmdec_persp
        dplx_dt = -(rv_kms / KM_S_PER_PC_YR) * (plx_mas_persp / 1000.0) * plx_mas_persp
        w_al_arr = w_al_arr - (
            0.5 * (a_p_ra * sin_p + a_p_dec * cos_p) * (t_yr_arr ** 2)
            + dplx_dt * t_yr_arr * pfac_arr
        )

    return TransitALData(
        source_id=sid, ra0_deg=ra0, dec0_deg=dec0,
        n_total_transits=n_total, n_good_transits=len(t_yr_arr),
        transit_id=np.asarray(tids, dtype=np.int64)[order],
        t_yr=t_yr_arr, bjd_tdb=bjd_arr, psi_rad=psi_arr,
        sin_psi=sin_p, cos_psi=cos_p, plx_fac=pfac_arr,
        w_al=w_al_arr, sigma_al=sig_arr,
        n_ccd_used=np.asarray(nccds, dtype=int)[order],
        fov=np.asarray(fovs, dtype=int)[order],
        gates_str=[gates_l[int(i)] for i in order],
        multipeak=np.asarray(mps, dtype=bool)[order],
        blended=np.asarray(bls, dtype=bool)[order],
    )


def verify_fov_pair_flips(al: TransitALData) -> tuple[int, int]:
    dt_d = np.diff(al.bjd_tdb)
    pairs = np.where((dt_d > 0.05) & (dt_d < 0.14))[0]
    if len(pairs) == 0:
        return 0, 0
    return int(np.sum(al.fov[pairs] != al.fov[pairs + 1])), int(len(pairs))


def load_gaia_epoch_rv(csv_path: str | pathlib.Path) -> dict[str, Any]:
    """Load Gaia DR4 EPOCH_PARAMETERS_RVS_SINGLE with TCB -> BJD_TDB alignment."""
    ts, rvs, errs = [], [], []
    n_total = 0
    n_sb2 = 0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            n_total += 1
            if str(row.get("rv_validity_flag", "")).strip().lower() not in ("true", "1"):
                continue
            if str(row.get("rv_assumed_sb2", "")).strip().lower() in ("true", "1"):
                n_sb2 += 1
            try:
                t_d = float(row["obs_time_rv"])
                rv_kms = float(row["radial_velocity"])
                err_kms = float(row["radial_velocity_error"])
            except (ValueError, KeyError):
                continue
            if math.isfinite(t_d) and math.isfinite(rv_kms) and math.isfinite(err_kms) and err_kms > 0.0:
                ts.append(JD_GAIA_ZERO_TCB + t_d)
                rvs.append(rv_kms * 1000.0)
                errs.append(err_kms * 1000.0)
    t_tcb = np.asarray(ts, dtype=float)
    t_arr = tcb_jd_to_tdb_jd(t_tcb)
    y_arr = np.asarray(rvs, dtype=float)
    e_arr = np.asarray(errs, dtype=float)
    order = np.argsort(t_arr)
    t_arr, y_arr, e_arr = t_arr[order], y_arr[order], e_arr[order]
    if len(t_arr) < 4:
        return {"n_total": n_total, "n_valid": int(len(t_arr)), "n_sb2": n_sb2, "rms_ms": 0.0, "slope_ms_yr": 0.0, "slope_err_ms_yr": 0.0}
    t_yr = (t_arr - np.mean(t_arr)) / DAYS_PER_JY
    w = 1.0 / (e_arr * e_arr)
    X = np.column_stack([np.ones_like(t_yr), t_yr])
    W = X * np.sqrt(w)[:, None]
    th = np.linalg.lstsq(W, y_arr * np.sqrt(w), rcond=None)[0]
    cov = np.linalg.pinv(W.T @ W)
    se = math.sqrt(max(0.0, float(cov[1, 1])))
    rchi2 = float(np.sum(((y_arr - X @ th) / e_arr) ** 2)) / max(1, len(t_arr) - 2)
    return {
        "n_total": n_total, "n_valid": int(len(t_arr)), "n_sb2": n_sb2,
        "span_yr": float((t_arr[-1] - t_arr[0]) / DAYS_PER_JY),
        "rms_ms": float(np.std(y_arr)), "median_err_ms": float(np.median(e_arr)),
        "slope_ms_yr": float(th[1]), "slope_err_ms_yr": se,
        "slope_snr": float(th[1] / se) if se > 0 else 0.0, "rchi2_linear": rchi2,
        "bjd": t_arr, "rv_ms": y_arr, "err_ms": e_arr,
    }


def load_gaia_photometry_summary(csv_path: str | pathlib.Path, period_check_d: float = 1041.5) -> dict[str, float]:
    """Parse Gaia DR4 EPOCH_PHOTOMETRY_CCD and measure sinusoid semiamplitude at period_check_d."""
    ts, mags = [], []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            af_t = _parse_tuple_float(row.get("af_obs_time", ""))
            af_m = _parse_tuple_float(row.get("af_mag", ""))
            ok = np.isfinite(af_t) & np.isfinite(af_m)
            if int(np.sum(ok)) >= 3:
                ts.append(JD_GAIA_ZERO_TCB + float(np.median(af_t[ok])))
                mags.append(float(np.median(af_m[ok])))
    t_arr = tcb_jd_to_tdb_jd(np.asarray(ts, dtype=float))
    m_arr = np.asarray(mags, dtype=float)
    if len(t_arr) < 10:
        return {"n_transits": int(len(t_arr)), "median_g_mag": 0.0, "rms_mmag": 0.0, "semiamp_at_p_mmag": 0.0}
    w = 2.0 * np.pi * (t_arr - np.median(t_arr)) / period_check_d
    X = np.column_stack([np.ones_like(w), np.cos(w), np.sin(w)])
    th = np.linalg.lstsq(X, m_arr, rcond=None)[0]
    semi_mmag = 1000.0 * math.hypot(float(th[1]), float(th[2]))
    return {
        "n_transits": int(len(t_arr)),
        "median_g_mag": float(np.median(m_arr)),
        "rms_mmag": float(1000.0 * np.std(m_arr)),
        "period_check_d": float(period_check_d),
        "semiamp_at_p_mmag": float(semi_mmag),
    }


def design_matrix_poly(data: TransitALData, model: str = "5p") -> np.ndarray:
    s, c, t, pf = data.sin_psi, data.cos_psi, data.t_yr, data.plx_fac
    cols = [s, c, pf, s * t, c * t]
    if model in ("7p", "9p"):
        cols.extend([0.5 * s * (t * t), 0.5 * c * (t * t)])
    if model == "9p":
        cols.extend([(1.0 / 6.0) * s * (t ** 3), (1.0 / 6.0) * c * (t ** 3)])
    return np.column_stack(cols)


def design_matrix_6p_pa(data: TransitALData, pa_deg: float) -> np.ndarray:
    pa_r = math.radians(pa_deg)
    acc_col = 0.5 * (math.sin(pa_r) * data.sin_psi + math.cos(pa_r) * data.cos_psi) * (data.t_yr ** 2)
    return np.column_stack([design_matrix_poly(data, "5p"), acc_col])


def design_matrix_orbit(
    data: TransitALData, period_d: float, t0_bjd: float, ecc: float,
    *, base_model: str = "5p", pa_deg: float | None = None,
) -> np.ndarray:
    Xo, Yo = kepler_xy(data.bjd_tdb, period_d, t0_bjd, ecc)
    if base_model == "6p_pa":
        assert pa_deg is not None
        base = design_matrix_6p_pa(data, pa_deg)
    else:
        base = design_matrix_poly(data, base_model)
    ti = np.column_stack([data.cos_psi * Xo, data.sin_psi * Xo, data.cos_psi * Yo, data.sin_psi * Yo])
    return np.hstack([base, ti])


def fit_linear_al(data: TransitALData, X: np.ndarray, sigma_jit: float = 0.0) -> dict[str, Any]:
    var = data.sigma_al ** 2 + sigma_jit ** 2
    inv_s = 1.0 / np.sqrt(var)
    Xw = X * inv_s[:, None]
    yw = data.w_al * inv_s
    th = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    res = data.w_al - X @ th
    chi2 = float(np.sum((res * res) / var))
    n = len(data.w_al)
    k = X.shape[1]
    nll = 0.5 * (chi2 + float(np.sum(np.log(2.0 * np.pi * var))))
    cov = np.linalg.pinv(Xw.T @ Xw)
    err = np.sqrt(np.maximum(0.0, np.diag(cov)))
    return {"theta": th, "err": err, "cov": cov, "resid": res, "chi2": chi2, "dof": max(1, n - k), "rchi2": chi2 / max(1, n - k), "nll": nll}


def fit_linear_al_profile_jitter(data: TransitALData, X: np.ndarray, jit_max: float = 5.0) -> dict[str, Any]:
    n = len(data.w_al)
    k_eff = X.shape[1] + 1

    def obj(lj: float) -> float:
        jit = math.exp(lj) if lj > -18.0 else 0.0
        return float(fit_linear_al(data, X, sigma_jit=jit)["nll"])

    r0 = fit_linear_al(data, X, sigma_jit=0.0)
    opt = optimize.minimize_scalar(obj, bounds=(-14.0, math.log(jit_max)), method="bounded")
    jb = math.exp(float(opt.x))
    rj = fit_linear_al(data, X, sigma_jit=jb)
    if float(r0["nll"]) <= float(rj["nll"]):
        rb, jb = r0, 0.0
    else:
        rb = rj
    rb["sigma_jit"] = float(jb)
    rb["bic_with_jit"] = 2.0 * float(rb["nll"]) + k_eff * math.log(n)
    return rb


def fit_gp_al_profile(data: TransitALData, X: np.ndarray, tau_days: float = 100.0) -> dict[str, float]:
    """Profiled 100-day exponential-kernel GP correlated-noise likelihood (GLS linear params)."""
    n = len(data.w_al)
    dt = np.abs(data.bjd_tdb[:, None] - data.bjd_tdb[None, :])
    E_mat = np.exp(-dt / tau_days)
    sig2 = data.sigma_al ** 2
    y = data.w_al

    def nll_gp(amp: float, jit: float) -> float:
        K = (amp * amp) * E_mat + np.diag(sig2 + jit * jit + 1e-12)
        try:
            L = linalg.cholesky(K, lower=True)
        except linalg.LinAlgError:
            return 1e12
        LX = linalg.solve_triangular(L, X, lower=True)
        Ly = linalg.solve_triangular(L, y, lower=True)
        th = np.linalg.lstsq(LX, Ly, rcond=None)[0]
        r = Ly - LX @ th
        ld = 2.0 * float(np.sum(np.log(np.diag(L))))
        return 0.5 * (float(np.dot(r, r)) + ld + n * math.log(2.0 * math.pi))

    best_nll, best_a, best_j = 1e18, 0.0, 0.0
    for a0 in (0.0, 0.015, 0.035, 0.06):
        for j0 in (0.0, 0.015, 0.035):
            v = nll_gp(a0, j0)
            if v < best_nll:
                best_nll, best_a, best_j = v, a0, j0
    opt = optimize.minimize(
        lambda u: nll_gp(abs(float(u[0])), abs(float(u[1]))),
        np.array([best_a, best_j]),
        method="Nelder-Mead",
        options={"maxiter": 220, "xatol": 1e-4, "fatol": 1e-4},
    )
    a_b, j_b = abs(float(opt.x[0])), abs(float(opt.x[1]))
    val = float(opt.fun)
    if best_nll < val:
        val, a_b, j_b = best_nll, best_a, best_j
    return {"nll": val, "gp_amp": a_b, "gp_jit": j_b}


def fit_kepler_fixed_p(
    data: TransitALData, period_d: float, t0_bjd: float, ecc: float,
    *, base_model: str = "5p", pa_deg: float | None = None, sigma_jit: float | None = None,
) -> dict[str, Any]:
    X = design_matrix_orbit(data, period_d, t0_bjd, ecc, base_model=base_model, pa_deg=pa_deg)
    res = fit_linear_al_profile_jitter(data, X) if sigma_jit is None else fit_linear_al(data, X, sigma_jit=sigma_jit)
    th = res["theta"]
    A, B, F, G = float(th[-4]), float(th[-3]), float(th[-2]), float(th[-1])
    camp = thiele_innes_to_campbell(A, B, F, G)
    cov_ti = res["cov"][-4:, -4:]
    eps = 1e-6 * max(1e-3, camp["a0_mas"])
    grad = np.zeros(4)
    vals = [A, B, F, G]
    for j in range(4):
        vp = vals.copy(); vp[j] += eps
        vm = vals.copy(); vm[j] -= eps
        grad[j] = (thiele_innes_to_campbell(*vp)["a0_mas"] - thiele_innes_to_campbell(*vm)["a0_mas"]) / (2.0 * eps)
    a0_err = math.sqrt(max(0.0, float(grad @ cov_ti @ grad)))
    res.update({
        "period_d": float(period_d), "t0_bjd": float(t0_bjd), "ecc": float(ecc),
        "A": A, "B": B, "F": F, "G": G,
        "a0_err_mas": a0_err, "a0_snr": camp["a0_mas"] / a0_err if a0_err > 0 else 0.0,
        **camp,
    })
    return res


def blind_circular_search(
    data: TransitALData,
    *,
    p_lo: float = 150.0,
    p_hi: float = 3500.0,
    n_grid: int = 280,
    base_model: str = "5p",
    pa_deg: float | None = None,
    return_grid: bool = False,
    do_fov_split: bool = True,
) -> dict[str, Any]:
    X_base = design_matrix_6p_pa(data, pa_deg) if base_model == "6p_pa" else design_matrix_poly(data, base_model)
    base = fit_linear_al_profile_jitter(data, X_base)
    ps = np.geomspace(p_lo, p_hi, n_grid)
    t_ref = float(np.median(data.bjd_tdb))
    jit_s = float(base["sigma_jit"]) * 0.5
    d2_fast = np.empty(n_grid)
    for i, p in enumerate(ps):
        X = design_matrix_orbit(data, float(p), t_ref, 0.0, base_model=base_model, pa_deg=pa_deg)
        d2_fast[i] = 2.0 * (float(base["nll"]) - float(fit_linear_al(data, X, sigma_jit=jit_s)["nll"]))
    top_idx = np.argsort(d2_fast)[::-1]
    seeds: list[float] = []
    for idx in top_idx:
        p = float(ps[idx])
        if all(abs(math.log(p / ps0)) > 0.12 for ps0 in seeds):
            seeds.append(p)
        if len(seeds) >= 4:
            break
    best_d2 = -1e9
    best_r: dict[str, Any] | None = None
    for p0 in seeds:
        for fac in np.linspace(0.92, 1.08, 17):
            p = max(p_lo, min(p_hi, p0 * float(fac)))
            rk = fit_kepler_fixed_p(data, p, t_ref, 0.0, base_model=base_model, pa_deg=pa_deg)
            d2 = 2.0 * (float(base["nll"]) - float(rk["nll"]))
            if d2 > best_d2:
                best_d2 = d2; best_r = rk
    assert best_r is not None
    a0_sub = subset_al(data, data.fov == 0)
    a1_sub = subset_al(data, data.fov == 1)
    out: dict[str, Any] = {
        "n_good": data.n_good_transits, "p_best": float(best_r["period_d"]), "t_ref": t_ref,
        "a0_mas": float(best_r["a0_mas"]), "a0_err_mas": float(best_r["a0_err_mas"]), "a0_snr": float(best_r["a0_snr"]),
        "inc_deg": float(best_r["inc_deg"]), "Omega_deg": float(best_r["Omega_deg"]), "omega_deg": float(best_r["omega_deg"]),
        "A": float(best_r["A"]), "B": float(best_r["B"]), "F": float(best_r["F"]), "G": float(best_r["G"]),
        "base_jit": float(base["sigma_jit"]), "orb_jit": float(best_r["sigma_jit"]),
        "d2": float(best_d2), "dbic": float(best_d2 - 5.0 * math.log(data.n_good_transits)),
        "fov0_n": a0_sub.n_good_transits, "fov1_n": a1_sub.n_good_transits,
        "fit_obj": best_r, "base_obj": base,
    }
    if do_fov_split and a0_sub.n_good_transits >= 12 and a1_sub.n_good_transits >= 12:
        k0 = fit_kepler_fixed_p(a0_sub, float(best_r["period_d"]), t_ref, 0.0, base_model=base_model, pa_deg=pa_deg)
        k1 = fit_kepler_fixed_p(a1_sub, float(best_r["period_d"]), t_ref, 0.0, base_model=base_model, pa_deg=pa_deg)
        b0 = fit_linear_al_profile_jitter(a0_sub, design_matrix_6p_pa(a0_sub, pa_deg) if base_model == "6p_pa" else design_matrix_poly(a0_sub, base_model))
        b1 = fit_linear_al_profile_jitter(a1_sub, design_matrix_6p_pa(a1_sub, pa_deg) if base_model == "6p_pa" else design_matrix_poly(a1_sub, base_model))
        dti = np.array([k0["A"] - k1["A"], k0["B"] - k1["B"], k0["F"] - k1["F"], k0["G"] - k1["G"]])
        fov_chi2 = float(dti @ np.linalg.pinv(k0["cov"][-4:, -4:] + k1["cov"][-4:, -4:]) @ dti)
        fov_pval = float(1.0 - stats.chi2.cdf(fov_chi2, df=4))
        out.update({
            "fov0_d2": float(2.0 * (float(b0["nll"]) - float(k0["nll"]))),
            "fov1_d2": float(2.0 * (float(b1["nll"]) - float(k1["nll"]))),
            "fov0_a0": float(k0["a0_mas"]), "fov1_a0": float(k1["a0_mas"]),
            "fov0_inc": float(k0["inc_deg"]), "fov1_inc": float(k1["inc_deg"]),
            "fov0_Om": float(k0["Omega_deg"]), "fov1_Om": float(k1["Omega_deg"]),
            "fov_diff_chi2_4dof": fov_chi2, "fov_diff_pval": fov_pval,
        })
    if return_grid:
        d2_exact = np.array([
            2.0 * (float(base["nll"]) - float(fit_kepler_fixed_p(data, float(p), t_ref, 0.0, base_model=base_model, pa_deg=pa_deg)["nll"]))
            for p in ps
        ])
        out["grid_p"] = ps; out["grid_d2"] = d2_exact
    return out


def blind_eccentric_search(
    data: TransitALData,
    *,
    p_lo: float = 50.0,
    p_hi: float = 3500.0,
    n_grid: int = 320,
    ecc_max: float = 0.75,
) -> dict[str, Any]:
    base = fit_linear_al_profile_jitter(data, design_matrix_poly(data, "5p"))
    ps = np.geomspace(p_lo, p_hi, n_grid)
    t_ref = float(np.median(data.bjd_tdb))
    jit_s = float(base["sigma_jit"]) * 0.5
    nlls = np.array([float(fit_linear_al(data, design_matrix_orbit(data, float(p), t_ref, 0.0), sigma_jit=jit_s)["nll"]) for p in ps])
    seeds: list[float] = []
    for idx in np.argsort(nlls):
        p = float(ps[idx])
        if all(abs(math.log(p / ps0)) > 0.12 for ps0 in seeds):
            seeds.append(p)
        if len(seeds) >= 5:
            break
    best_r: dict[str, Any] | None = None
    best_nll = float("inf")
    for p0 in seeds:
        best_ep = (math.log(p0), 0.1, 0.0)
        best_v = float("inf")
        for e_t in (0.02, 0.25, 0.55):
            for ph_t in (0.0, 0.25, 0.5, 0.75):
                v = float(fit_linear_al(data, design_matrix_orbit(data, p0, t_ref + ph_t * p0, e_t), sigma_jit=jit_s)["nll"])
                if v < best_v:
                    best_v = v; best_ep = (math.log(p0), e_t, ph_t)

        def loss(u: np.ndarray) -> float:
            pc = math.exp(float(np.clip(u[0], math.log(p_lo * 0.7), math.log(p_hi * 1.3))))
            ec = float(np.clip(u[1], 0.0, ecc_max))
            t0c = t_ref + (float(u[2]) % 1.0) * pc
            return float(fit_kepler_fixed_p(data, pc, t0c, ec)["nll"])

        opt = optimize.minimize(loss, np.array(best_ep), method="Nelder-Mead", options={"maxiter": 350, "xatol": 1e-4, "fatol": 1e-4})
        pc = math.exp(float(np.clip(opt.x[0], math.log(p_lo * 0.7), math.log(p_hi * 1.3))))
        ec = float(np.clip(opt.x[1], 0.0, ecc_max))
        t0c = t_ref + (float(opt.x[2]) % 1.0) * pc
        rc = fit_kepler_fixed_p(data, pc, t0c, ec)
        if float(rc["nll"]) < best_nll:
            best_nll = float(rc["nll"]); best_r = rc
    assert best_r is not None
    d2 = 2.0 * (float(base["nll"]) - float(best_r["nll"]))
    best_r["d2_vs_5p"] = float(d2)
    best_r["dbic_vs_5p"] = float(d2 - 7.0 * math.log(data.n_good_transits))
    return best_r


def propagate_twobody_3d_kepler(
    r0_au: np.ndarray, v0_auyr: np.ndarray, mu_au3yr2: float, dt_yr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized 3D Keplerian propagation (Lagrange f,g functions via universal variable)."""
    r0 = float(np.linalg.norm(r0_au))
    v02 = float(np.dot(v0_auyr, v0_auyr))
    vr0 = float(np.dot(r0_au, v0_auyr)) / r0
    alpha = 2.0 / r0 - v02 / mu_au3yr2  # 1 / a (>0 elliptic, <0 hyperbolic)
    sqrt_mu = math.sqrt(mu_au3yr2)
    dt = np.asarray(dt_yr, dtype=float)
    # Initial guess for universal anomaly chi
    chi = sqrt_mu * dt * abs(alpha) if abs(alpha) > 1e-6 else sqrt_mu * dt / r0
    for _ in range(10):
        z = alpha * chi * chi
        # Stumpff C(z), S(z) vectorized safely
        C = np.where(z > 1e-6, (1.0 - np.cos(np.sqrt(np.maximum(z, 1e-12)))) / np.maximum(z, 1e-12),
            np.where(z < -1e-6, (np.cosh(np.sqrt(np.maximum(-z, 1e-12))) - 1.0) / np.maximum(-z, 1e-12),
                     0.5 - z / 24.0 + z * z / 720.0))
        S = np.where(z > 1e-6, (np.sqrt(np.maximum(z, 1e-12)) - np.sin(np.sqrt(np.maximum(z, 1e-12)))) / (np.maximum(z, 1e-12) ** 1.5),
            np.where(z < -1e-6, (np.sinh(np.sqrt(np.maximum(-z, 1e-12))) - np.sqrt(np.maximum(-z, 1e-12))) / (np.maximum(-z, 1e-12) ** 1.5),
                     1.0 / 6.0 - z / 120.0 + z * z / 5040.0))
        f_val = (r0 * vr0 / sqrt_mu) * (chi * chi) * C + (1.0 - alpha * r0) * (chi ** 3) * S + r0 * chi - sqrt_mu * dt
        fp_val = (r0 * vr0 / sqrt_mu) * chi * (1.0 - alpha * chi * chi * S) + (1.0 - alpha * r0) * (chi * chi) * C + r0
        step = f_val / np.where(np.abs(fp_val) > 1e-12, fp_val, 1e-12)
        chi = chi - step
        if float(np.max(np.abs(step))) < 1e-11:
            break
    z = alpha * chi * chi
    C = np.where(z > 1e-6, (1.0 - np.cos(np.sqrt(np.maximum(z, 1e-12)))) / np.maximum(z, 1e-12),
        np.where(z < -1e-6, (np.cosh(np.sqrt(np.maximum(-z, 1e-12))) - 1.0) / np.maximum(-z, 1e-12),
                 0.5 - z / 24.0 + z * z / 720.0))
    S = np.where(z > 1e-6, (np.sqrt(np.maximum(z, 1e-12)) - np.sin(np.sqrt(np.maximum(z, 1e-12)))) / (np.maximum(z, 1e-12) ** 1.5),
        np.where(z < -1e-6, (np.sinh(np.sqrt(np.maximum(-z, 1e-12))) - np.sqrt(np.maximum(-z, 1e-12))) / (np.maximum(-z, 1e-12) ** 1.5),
                 1.0 / 6.0 - z / 120.0 + z * z / 5040.0))
    f_l = 1.0 - (chi * chi / r0) * C
    g_l = dt - (chi ** 3 / sqrt_mu) * S
    r_vec = f_l[:, None] * r0_au[None, :] + g_l[:, None] * v0_auyr[None, :]
    r_mag = np.linalg.norm(r_vec, axis=1)
    fd_l = (sqrt_mu / (r_mag * r0)) * (alpha * (chi ** 3) * S - chi)
    gd_l = 1.0 - (chi * chi / r_mag) * C
    v_vec = fd_l[:, None] * r0_au[None, :] + gd_l[:, None] * v0_auyr[None, :]
    return r_vec, v_vec


def fit_hr2562_physical_b_and_c(
    al_hr: TransitALData,
    erv_hr: dict[str, Any],
    img_rows: list[dict[str, str]],
    *,
    d_pc: float = 34.01775,
    m_star_msun: float = 1.30,
) -> dict[str, Any]:
    """Joint physical 3D two-body fit of HR 2562 B (+ optional circular inner HR 2562 c).

    Combines 70 Gaia DR4 AL transits + 35 valid Gaia EpochRVs + 20 Roberts+2025 GPI/SPHERE/GRAVITY
    astrometric epochs preserving full 2x2 covariance blocks (|rho| <= 0.968).
    """
    t0_jd = 2400000.5 + 59604.25
    t_img_yr = np.array([(2400000.5 + float(r["mjd"]) - t0_jd) / DAYS_PER_JY for r in img_rows], dtype=float)
    ra_obs = np.array([float(r["dra_mas"]) for r in img_rows], dtype=float)
    dec_obs = np.array([float(r["ddec_mas"]) for r in img_rows], dtype=float)
    era = np.array([float(r["err_ra_mas"]) for r in img_rows], dtype=float)
    edec = np.array([float(r["err_dec_mas"]) for r in img_rows], dtype=float)
    rho = np.array([float(r["rho"]) for r in img_rows], dtype=float)
    inv_covs = np.empty((len(img_rows), 2, 2), dtype=float)
    img_logdet_const = 0.0
    for i in range(len(img_rows)):
        c = np.array([[era[i] ** 2, rho[i] * era[i] * edec[i]], [rho[i] * era[i] * edec[i], edec[i] ** 2]], dtype=float)
        inv_covs[i] = np.linalg.inv(c)
        img_logdet_const += math.log(max(1e-30, float(np.linalg.det(c)))) + 2.0 * math.log(2.0 * math.pi)

    t_al_yr = (al_hr.bjd_tdb - t0_jd) / DAYS_PER_JY
    t_rv_yr = (erv_hr["bjd"] - t0_jd) / DAYS_PER_JY
    t_ref_yr = np.array([(JD_DR4_REF_TCB - t0_jd) / DAYS_PER_JY], dtype=float)
    y_rv = erv_hr["rv_ms"]; e_rv = erv_hr["err_ms"]
    X5 = design_matrix_poly(al_hr, "5p")
    n_tot = al_hr.n_good_transits + len(y_rv) + 2 * len(img_rows)
    n_img = len(img_rows); n_al = al_hr.n_good_transits; n_rv = len(y_rv)
    t_concat = np.concatenate([t_img_yr, t_al_yr, t_rv_yr, t_ref_yr])

    def _eval_b_state(u_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
        x0_m, y0_m, z0_au, vx0_m, vy0_m, vz0_au, m_b_mj = [float(v) for v in u_b]
        m_b_ms = m_b_mj / MSUN_PER_MJUP
        mu = G_AU3_MSUN_YR2 * (m_star_msun + m_b_ms)
        r0 = np.array([x0_m * 1e-3 * d_pc, y0_m * 1e-3 * d_pc, z0_au], dtype=float)
        v0 = np.array([vx0_m * 1e-3 * d_pc, vy0_m * 1e-3 * d_pc, vz0_au], dtype=float)
        r_all, v_all = propagate_twobody_3d_kepler(r0, v0, mu, t_concat)
        ri = r_all[:n_img]
        ral = r_all[n_img:n_img + n_al]
        vrv = v_all[n_img + n_al:n_img + n_al + n_rv]
        rr, vr = r_all[-1], v_all[-1]

        d_im = np.column_stack([ra_obs - ri[:, 0] / d_pc * 1000.0, dec_obs - ri[:, 1] / d_pc * 1000.0])
        chi2_im = float(np.einsum("ij,ijk,ik->", d_im, inv_covs, d_im))
        nll_im = 0.5 * (chi2_im + img_logdet_const)

        q_fac = -m_b_ms / (m_star_msun + m_b_ms)
        al_reflex_b = q_fac * ((ral[:, 0] / d_pc * 1000.0) * al_hr.sin_psi + (ral[:, 1] / d_pc * 1000.0) * al_hr.cos_psi)
        rv_reflex_b = q_fac * vrv[:, 2] * AU_YR_TO_MS
        rm = float(np.linalg.norm(rr))
        acc_vec = q_fac * (-mu * rr / (rm ** 3)) / d_pc * 1000.0
        jerk_vec = q_fac * (-mu * (vr / (rm ** 3) - 3.0 * float(np.dot(rr, vr)) * rr / (rm ** 5))) / d_pc * 1000.0
        return al_reflex_b, rv_reflex_b, nll_im, chi2_im, math.hypot(float(acc_vec[0]), float(acc_vec[1])), math.hypot(float(jerk_vec[0]), float(jerk_vec[1]))

    def _rv_nll(y_res: np.ndarray, j_rv: float) -> float:
        v = e_rv * e_rv + j_rv * j_rv
        w = 1.0 / v
        mu_v = float(np.sum(w * y_res) / np.sum(w))
        return 0.5 * float(np.sum(((y_res - mu_v) ** 2) * w) + np.sum(np.log(2.0 * np.pi * v)))

    def _al_nll(w_res: np.ndarray, X_m: np.ndarray, j_al: float) -> tuple[float, np.ndarray]:
        v = al_hr.sigma_al ** 2 + j_al * j_al
        inv_s = 1.0 / np.sqrt(v)
        Xw = X_m * inv_s[:, None]
        th = np.linalg.lstsq(Xw, w_res * inv_s, rcond=None)[0]
        r = w_res - X_m @ th
        return 0.5 * float(np.sum((r * r) / v) + np.sum(np.log(2.0 * np.pi * v))), th

    # 1) Fit physical HR 2562 B alone (u = [x0, y0, z0, vx0, vy0, vz0, M_B, jit_al, jit_rv])
    def loss_b_only(u: np.ndarray) -> float:
        if u[6] < 1.0 or u[6] > 60.0 or abs(u[2]) > 35.0 or abs(u[5]) > 5.0 or u[7] < 0.0 or u[7] > 0.5 or u[8] < 0.0 or u[8] > 600.0:
            return 1e12
        al_b, rv_b, nll_im, _, _, _ = _eval_b_state(u[:7])
        nll_a, _ = _al_nll(al_hr.w_al - al_b, X5, float(u[7]))
        nll_r = _rv_nll(y_rv - rv_b, float(u[8]))
        return nll_a + nll_r + nll_im

    u_b0 = np.array([-653.98, 360.38, -7.6, -12.53, 9.25, 0.17, 13.3, 0.055, 201.0], dtype=float)
    opt_b = optimize.minimize(loss_b_only, u_b0, method="Powell", options={"maxiter": 600, "ftol": 1e-4})
    opt_b = optimize.minimize(loss_b_only, opt_b.x, method="Nelder-Mead", options={"maxiter": 1000, "xatol": 1e-4, "fatol": 1e-4})
    ub = opt_b.x
    al_b0, rv_b0, nll_im0, chi2_im0, a_mag0, j_mag0 = _eval_b_state(ub[:7])
    nll_al0, _ = _al_nll(al_hr.w_al - al_b0, X5, float(ub[7]))
    nll_rv0 = _rv_nll(y_rv - rv_b0, float(ub[8]))

    # 2) Fit physical HR 2562 B + circular inner planet HR 2562 c
    # Physically, direct imaging measures r_B - r_star = r_B,Kepler - r_star,c(t_img)!
    t_ref_c = float(np.median(al_hr.bjd_tdb))
    t_img_bjd = 2400000.5 + np.array([float(r["mjd"]) for r in img_rows], dtype=float)

    def _eval_bc_full(u: np.ndarray) -> tuple[float, float, float, float, float, float, float, float, dict[str, float], float]:
        ub = u[:7]; j_al = float(u[7]); j_rv = float(u[8]); p_c = float(u[9])
        a0_c, i_c, Om_c, om_c = float(u[10]), float(u[11]), float(u[12]), float(u[13])
        if (ub[6] < 1.0 or ub[6] > 60.0 or abs(ub[2]) > 35.0 or abs(ub[5]) > 5.0
                or j_al < 0.0 or j_al > 0.5 or j_rv < 0.0 or j_rv > 600.0
                or not (700.0 <= p_c <= 2000.0) or not (0.005 <= a0_c <= 0.30) or not (1.0 <= i_c <= 179.0)):
            return 1e12, 1e12, 1e12, 1e12, 1e12, 0.0, 0.0, 0.0, {}, 0.0
        # Evaluate B state
        x0_m, y0_m, z0_au, vx0_m, vy0_m, vz0_au, m_b_mj = [float(v) for v in ub]
        m_b_ms = m_b_mj / MSUN_PER_MJUP
        mu = G_AU3_MSUN_YR2 * (m_star_msun + m_b_ms)
        r0 = np.array([x0_m * 1e-3 * d_pc, y0_m * 1e-3 * d_pc, z0_au], dtype=float)
        v0 = np.array([vx0_m * 1e-3 * d_pc, vy0_m * 1e-3 * d_pc, vz0_au], dtype=float)
        r_all, v_all = propagate_twobody_3d_kepler(r0, v0, mu, t_concat)
        ri = r_all[:n_img]; ral = r_all[n_img:n_img + n_al]
        vrv = v_all[n_img + n_al:n_img + n_al + n_rv]; rr, vr = r_all[-1], v_all[-1]

        # Stellar reflex due to inner planet c at AL, imaging, and RV epochs
        Ac, Bc, Fc, Gc = campbell_to_ti(a0_c, i_c, Om_c, om_c)
        X_al, Y_al = kepler_xy(al_hr.bjd_tdb, p_c, t_ref_c, 0.0)
        al_c = (Ac * X_al + Fc * Y_al) * al_hr.cos_psi + (Bc * X_al + Gc * Y_al) * al_hr.sin_psi
        X_im, Y_im = kepler_xy(t_img_bjd, p_c, t_ref_c, 0.0)
        ra_star_c = Bc * X_im + Gc * Y_im
        dec_star_c = Ac * X_im + Fc * Y_im
        # Relative imaging position of B wrt reflex-displaced star: r_B - r_star,c
        d_im = np.column_stack([
            ra_obs - (ri[:, 0] / d_pc * 1000.0 - ra_star_c),
            dec_obs - (ri[:, 1] / d_pc * 1000.0 - dec_star_c),
        ])
        chi2_im = float(np.einsum("ij,ijk,ik->", d_im, inv_covs, d_im))
        nll_im = 0.5 * (chi2_im + img_logdet_const)

        q_fac = -m_b_ms / (m_star_msun + m_b_ms)
        al_b = q_fac * ((ral[:, 0] / d_pc * 1000.0) * al_hr.sin_psi + (ral[:, 1] / d_pc * 1000.0) * al_hr.cos_psi)
        rv_b = q_fac * vrv[:, 2] * AU_YR_TO_MS
        nll_a, _ = _al_nll(al_hr.w_al - al_b - al_c, X5, j_al)

        k_c = (2.0 * math.pi * (a0_c * 1e-3 * d_pc) / (p_c / DAYS_PER_JY)) * AU_YR_TO_MS * math.sin(math.radians(i_c))
        rv_c = k_c * np.cos(2.0 * np.pi * (erv_hr["bjd"] - t_ref_c) / p_c + math.radians(om_c))
        nll_r = min(_rv_nll(y_rv - rv_b - rv_c, j_rv), _rv_nll(y_rv - rv_b + rv_c, j_rv))

        rm = float(np.linalg.norm(rr))
        acc_vec = q_fac * (-mu * rr / (rm ** 3)) / d_pc * 1000.0
        jerk_vec = q_fac * (-mu * (vr / (rm ** 3) - 3.0 * float(np.dot(rr, vr)) * rr / (rm ** 5))) / d_pc * 1000.0
        cp_c = {"a0_mas": a0_c, "inc_deg": i_c, "Omega_deg": Om_c % 180.0, "omega_deg": om_c % 360.0}
        return nll_a + nll_r + nll_im, nll_a, nll_r, nll_im, chi2_im, math.hypot(float(acc_vec[0]), float(acc_vec[1])), math.hypot(float(jerk_vec[0]), float(jerk_vec[1])), k_c, cp_c, p_c

    # Seed inner c from AL 7p+Circ fit (checking both ascending-node orientations Om & Om+180)
    rk_seed = fit_kepler_fixed_p(al_hr, 1205.0, t_ref_c, 0.0, base_model="7p")
    best_bc_v = 1e18; best_bc_u = None
    for d_om in (0.0, 180.0):
        u_try = np.concatenate([ub, [1205.0, float(rk_seed["a0_mas"]), float(rk_seed["inc_deg"]), (float(rk_seed["Omega_deg"]) + d_om) % 360.0, (float(rk_seed["omega_deg"]) + d_om) % 360.0]])
        u_try[7] = 0.033
        op1 = optimize.minimize(lambda x: _eval_bc_full(x)[0], u_try, method="Powell", options={"maxiter": 400, "ftol": 1e-4})
        op2 = optimize.minimize(lambda x: _eval_bc_full(x)[0], op1.x, method="Nelder-Mead", options={"maxiter": 900, "xatol": 1e-4, "fatol": 1e-4})
        val_t = _eval_bc_full(op2.x)[0]
        if val_t < best_bc_v:
            best_bc_v = val_t; best_bc_u = op2.x.copy()
    assert best_bc_u is not None
    ubc = best_bc_u
    _, nll_al1, nll_rv1, nll_im1, chi2_im1, a_mag1, j_mag1, k_c1, cp1, p_c1 = _eval_bc_full(ubc)

    d2_al = 2.0 * (nll_al0 - nll_al1)
    d2_rv = 2.0 * (nll_rv0 - nll_rv1)
    d2_im = 2.0 * (nll_im0 - nll_im1)
    d2_tot = d2_al + d2_rv + d2_im
    dbic_145 = d2_tot - 5.0 * math.log(n_tot)

    # Exact profiled-jitter EpochRV likelihood test on the P=100.2 d alias template (K~436 m/s)
    k_100 = (2.0 * math.pi * (0.1603e-3 * d_pc) / (100.2 / DAYS_PER_JY)) * AU_YR_TO_MS * math.sin(math.radians(132.5))
    # Use the actual AL-fitted phase of the 100.2 d peak
    rk100 = fit_kepler_fixed_p(al_hr, 100.2, t_ref_c, 0.0, base_model="7p")
    rv_100 = k_100 * np.cos(2.0 * np.pi * (erv_hr["bjd"] - t_ref_c) / 100.2 + math.radians(float(rk100["omega_deg"])))
    op_j = optimize.minimize_scalar(lambda lj: _rv_nll(y_rv, math.exp(lj)), bounds=(-1.0, math.log(500.0)), method="bounded")
    nll_plain, j_plain = float(op_j.fun), math.exp(float(op_j.x))
    op_p = optimize.minimize_scalar(lambda lj: _rv_nll(y_rv - rv_100, math.exp(lj)), bounds=(-1.0, math.log(600.0)), method="bounded")
    op_m = optimize.minimize_scalar(lambda lj: _rv_nll(y_rv + rv_100, math.exp(lj)), bounds=(-1.0, math.log(600.0)), method="bounded")
    d2_100_p = 2.0 * (nll_plain - float(op_p.fun))
    d2_100_m = 2.0 * (nll_plain - float(op_m.fun))

    return {
        "n_obs_total": n_tot,
        "b_only": {
            "m_b_mjup": float(ub[6]), "a_mag_masyr2": float(a_mag0), "jerk_mag_masyr3": float(j_mag0),
            "al_jit_mas": float(ub[7]), "rv_jit_ms": float(ub[8]), "imaging_chi2_40coord": float(chi2_im0),
        },
        "b_plus_c": {
            "m_b_mjup": float(ubc[6]), "p_c_d": p_c1, "a0_c_mas": float(cp1["a0_mas"]),
            "inc_c_deg": float(cp1["inc_deg"]), "Omega_c_deg": float(cp1["Omega_deg"]), "k_c_ms": float(k_c1),
            "a_mag_b_masyr2": float(a_mag1), "jerk_mag_b_masyr3": float(j_mag1),
            "al_jit_mas": float(ubc[7]), "rv_jit_ms": float(ubc[8]), "imaging_chi2_40coord": float(chi2_im1),
            "d2_al": float(d2_al), "d2_rv": float(d2_rv), "d2_imaging": float(d2_im),
            "d2_total": float(d2_tot), "dbic_145": float(dbic_145),
        },
        "alias_p100_rv_profiled": {
            "k_pred_ms": float(k_100), "rv_excess_jitter_ms": float(j_plain),
            "d2_rv_node_plus": float(d2_100_p), "d2_rv_node_minus": float(d2_100_m),
            "max_d2_rv_penalty": float(max(d2_100_p, d2_100_m)),
        },
    }


def fit_hip65407_joint_suite(
    al_hip: TransitALData,
    t_sp_tdb: np.ndarray,
    y_sp: np.ndarray,
    e_sp: np.ndarray,
    bis_sp: np.ndarray,
    is_sp_plus: np.ndarray,
    t_hpf_tdb: np.ndarray,
    y_hpf: np.ndarray,
    e_hpf: np.ndarray,
    *,
    d_pc: float = 61.68681,
    m_star_msun: float = 0.93,
) -> dict[str, Any]:
    """Full R2 joint AL + SOPHIE (+ BIS/slope, + HPF, + inner b,c reflex) analysis for HIP 65407 d.

    Implements ALL four Astra-refereed joint models (fixed b,c; free b,c + 2 jitters circular d;
    free b,c + 2 jitters eccentric d; free b,c + RV slope + BIS), plus Morgan+2025 6 HPF RVs
    and inner b,c astrometric reflex checks at i = 10, 15.54, 90 deg!
    """
    X5 = design_matrix_poly(al_hip, "5p")
    t_ref = float(np.median(al_hip.bjd_tdb))
    t_rv_yr = (t_sp_tdb - np.median(t_sp_tdb)) / DAYS_PER_JY
    bis_c = bis_sp - float(np.mean(bis_sp))
    m_sp0 = (is_sp_plus < 0.5)
    m_sp1 = (is_sp_plus >= 0.5)

    def _rv_nll_linear(
        t_v: np.ndarray, y_v: np.ndarray, e_v: np.ndarray, is_p: np.ndarray,
        pb: float, eb: float, tpb: float, pc: float, ec: float, tpc: float,
        jit0: float, jit1: float,
        *, extra_rv: np.ndarray | None = None, use_slope_bis: bool = False,
        include_hpf: bool = False,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        yu = y_v if extra_rv is None else (y_v - extra_rv)
        cb, sb = rv_kepler_basis(t_v, pb, tpb, eb)
        cc, sc = rv_kepler_basis(t_v, pc, tpc, ec)
        cols = [np.ones_like(t_v), is_p, cb, sb, cc, sc]
        if use_slope_bis:
            t_y = (t_v - np.median(t_sp_tdb)) / DAYS_PER_JY
            b_v = np.zeros_like(t_v)
            b_v[:len(bis_c)] = bis_c
            cols.extend([t_y, b_v])
        if include_hpf:
            is_h = np.zeros_like(t_v)
            is_h[len(t_sp_tdb):] = 1.0
            cols.append(is_h)
        X = np.column_stack(cols)
        jv = np.where(is_p < 0.5, jit0, jit1)
        if include_hpf:
            jv[len(t_sp_tdb):] = 0.0
        var = e_v * e_v + jv * jv
        inv_s = 1.0 / np.sqrt(var)
        W = X * inv_s[:, None]
        th = np.linalg.lstsq(W, yu * inv_s, rcond=None)[0]
        res = yu - X @ th
        nll = 0.5 * float(np.sum((res * res) / var) + np.sum(np.log(2.0 * np.pi * var)))
        return nll, th, res

    # Pearson r between 2-planet SOPHIE RV residuals and bisector span (BIS)
    _, _, res_base_fixed = _rv_nll_linear(
        t_sp_tdb, y_sp, e_sp, is_sp_plus, 28.1237, 0.145, 2456558.5, 67.308, 0.119, 2456555.0, 9.225, 9.225,
    )
    bis_r, bis_p = stats.pearsonr(res_base_fixed, bis_sp)

    # Helper to fit a joint AL + RV model cleanly
    def _fit_joint_case(
        *, free_bc: bool, two_jit: bool, ecc_d: bool, use_slope_bis: bool, include_hpf: bool,
        inner_reflex_inc_deg: float | None = None,
    ) -> dict[str, Any]:
        if include_hpf:
            t_all = np.concatenate([t_sp_tdb, t_hpf_tdb])
            y_all = np.concatenate([y_sp, y_hpf])
            e_all = np.concatenate([e_sp, e_hpf])
            p_all = np.concatenate([is_sp_plus, np.ones_like(t_hpf_tdb)])
        else:
            t_all, y_all, e_all, p_all = t_sp_tdb, y_sp, e_sp, is_sp_plus
        n_obs = al_hip.n_good_transits + len(t_all)

        # Direct fast AL NLL (no nested 25-step Brent minimization!)
        def _al_nll_fast(w_res: np.ndarray, j_al: float) -> float:
            var = al_hip.sigma_al ** 2 + j_al * j_al
            inv_s = 1.0 / np.sqrt(var)
            Xw = X5 * inv_s[:, None]
            th = np.linalg.lstsq(Xw, w_res * inv_s, rcond=None)[0]
            r = w_res - X5 @ th
            return 0.5 * float(np.sum((r * r) / var) + np.sum(np.log(2.0 * np.pi * var)))

        # 1) Null (no planet d)
        al_base = fit_linear_al_profile_jitter(al_hip, X5)
        j_al_null_init = float(al_base["sigma_jit"])

        def _null_rv_loss(u: np.ndarray) -> float:
            j_al_c = abs(float(u[0])) if inner_reflex_inc_deg is not None else j_al_null_init
            idx0 = 1 if inner_reflex_inc_deg is not None else 0
            if two_jit:
                j0, j1 = abs(float(u[idx0])), abs(float(u[idx0 + 1]))
                idx0 += 2
            else:
                j0 = j1 = abs(float(u[idx0]))
                idx0 += 1
            if free_bc:
                pb, eb, tpb, pc, ec, tpc = [float(v) for v in u[idx0:idx0 + 6]]
                if not (27.8 <= pb <= 28.5 and 0.0 <= eb <= 0.45 and 66.5 <= pc <= 68.2 and 0.0 <= ec <= 0.45):
                    return 1e12
            else:
                pb, eb, tpb, pc, ec, tpc = 28.1237, 0.145, 2456558.5, 67.308, 0.119, 2456555.0
            nll_r, th_r, _ = _rv_nll_linear(
                t_all, y_all, e_all, p_all, pb, eb, tpb, pc, ec, tpc, j0, j1,
                use_slope_bis=use_slope_bis, include_hpf=include_hpf,
            )
            if inner_reflex_inc_deg is not None:
                sini = math.sin(math.radians(inner_reflex_inc_deg))
                kb = math.hypot(float(th_r[2]), float(th_r[3]))
                kc = math.hypot(float(th_r[4]), float(th_r[5]))
                omb = math.degrees(math.atan2(-float(th_r[3]), float(th_r[2])))
                omc = math.degrees(math.atan2(-float(th_r[5]), float(th_r[4])))
                a0_b = (kb / sini) * (pb / DAYS_PER_JY) / (2.0 * math.pi * AU_YR_TO_MS) * 1000.0 / d_pc * math.sqrt(max(0.0, 1.0 - eb * eb))
                a0_c = (kc / sini) * (pc / DAYS_PER_JY) / (2.0 * math.pi * AU_YR_TO_MS) * 1000.0 / d_pc * math.sqrt(max(0.0, 1.0 - ec * ec))
                Ab, Bb, Fb, Gb = campbell_to_ti(a0_b, inner_reflex_inc_deg, 115.0, omb)
                Ac, Bc, Fc, Gc = campbell_to_ti(a0_c, inner_reflex_inc_deg, 115.0, omc)
                Xb, Yb = kepler_xy(al_hip.bjd_tdb, pb, tpb, eb)
                Xc, Yc = kepler_xy(al_hip.bjd_tdb, pc, tpc, ec)
                orb_bc = (
                    (Ab * Xb + Fb * Yb + Ac * Xc + Fc * Yc) * al_hip.cos_psi
                    + (Bb * Xb + Gb * Yb + Bc * Xc + Gc * Yc) * al_hip.sin_psi
                )
                return _al_nll_fast(al_hip.w_al - orb_bc, j_al_c) + nll_r
            return nll_r

        u0_n = ([j_al_null_init] if inner_reflex_inc_deg is not None else []) + ([10.0, 6.5] if two_jit else [9.2])
        if free_bc:
            u0_n.extend([28.124, 0.17, 2456558.5, 67.30, 0.11, 2456555.0])
        opt_n = optimize.minimize(_null_rv_loss, np.asarray(u0_n, dtype=float), method="Powell", options={"maxiter": 300, "ftol": 1e-4})
        opt_n = optimize.minimize(_null_rv_loss, opt_n.x, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-4})
        if inner_reflex_inc_deg is not None:
            nll_null_tot = float(opt_n.fun)
            nll_null_al = 0.0; nll_null_rv = nll_null_tot
            u_null_rv = opt_n.x[1:].copy()
        else:
            nll_null_al = float(al_base["nll"])
            nll_null_rv = float(opt_n.fun)
            nll_null_tot = nll_null_al + nll_null_rv
            u_null_rv = opt_n.x.copy()

        # 2) Planet d added: include j_al directly in outer vector (ZERO inner Brent!)
        def _joint_d_eval(u: np.ndarray) -> tuple[float, float, float, float]:
            pd, a0d, incd, Omd, omd, j_al_c = [float(v) for v in u[:6]]
            j_al_c = abs(j_al_c)
            idx = 6
            if ecc_d:
                ed, tpd = float(u[idx]), float(u[idx + 1])
                idx += 2
            else:
                ed, tpd = 0.0, t_ref
            if not (850.0 <= pd <= 1250.0 and 0.005 <= a0d <= 0.12 and 1.0 <= incd <= 85.0 and 0.0 <= ed <= 0.78 and j_al_c <= 0.3):
                return 1e12, 1e12, 1e12, 0.0
            if two_jit:
                j0, j1 = abs(float(u[idx])), abs(float(u[idx + 1]))
                idx += 2
            else:
                j0 = j1 = abs(float(u[idx]))
                idx += 1
            if free_bc:
                pb, eb, tpb, pc, ec, tpc = [float(v) for v in u[idx:idx + 6]]
                if not (27.8 <= pb <= 28.5 and 0.0 <= eb <= 0.45 and 66.5 <= pc <= 68.2 and 0.0 <= ec <= 0.45):
                    return 1e12, 1e12, 1e12, 0.0
            else:
                pb, eb, tpb, pc, ec, tpc = 28.1237, 0.145, 2456558.5, 67.308, 0.119, 2456555.0

            Ad, Bd, Fd, Gd = campbell_to_ti(a0d, incd, Omd, omd)
            Xd, Yd = kepler_xy(al_hip.bjd_tdb, pd, tpd, ed)
            orb_d = (Ad * Xd + Fd * Yd) * al_hip.cos_psi + (Bd * Xd + Gd * Yd) * al_hip.sin_psi

            k_d = (2.0 * math.pi * (a0d * 1e-3 * d_pc) / (pd / DAYS_PER_JY)) * AU_YR_TO_MS * math.sin(math.radians(incd)) / math.sqrt(max(1e-6, 1.0 - ed * ed))
            cnu, snu = rv_kepler_basis(t_all, pd, tpd, ed)
            omr = math.radians(omd)
            rv_d = k_d * (cnu * math.cos(omr) - snu * math.sin(omr))

            nll_r, th_r, _ = _rv_nll_linear(
                t_all, y_all, e_all, p_all, pb, eb, tpb, pc, ec, tpc, j0, j1,
                extra_rv=rv_d, use_slope_bis=use_slope_bis, include_hpf=include_hpf,
            )
            orb_tot = orb_d
            if inner_reflex_inc_deg is not None:
                sini = math.sin(math.radians(inner_reflex_inc_deg))
                kb = math.hypot(float(th_r[2]), float(th_r[3]))
                kc = math.hypot(float(th_r[4]), float(th_r[5]))
                omb = math.degrees(math.atan2(-float(th_r[3]), float(th_r[2])))
                omc = math.degrees(math.atan2(-float(th_r[5]), float(th_r[4])))
                a0_b = (kb / sini) * (pb / DAYS_PER_JY) / (2.0 * math.pi * AU_YR_TO_MS) * 1000.0 / d_pc * math.sqrt(max(0.0, 1.0 - eb * eb))
                a0_c = (kc / sini) * (pc / DAYS_PER_JY) / (2.0 * math.pi * AU_YR_TO_MS) * 1000.0 / d_pc * math.sqrt(max(0.0, 1.0 - ec * ec))
                Ab, Bb, Fb, Gb = campbell_to_ti(a0_b, inner_reflex_inc_deg, Omd, omb)
                Ac, Bc, Fc, Gc = campbell_to_ti(a0_c, inner_reflex_inc_deg, Omd, omc)
                Xb, Yb = kepler_xy(al_hip.bjd_tdb, pb, tpb, eb)
                Xc, Yc = kepler_xy(al_hip.bjd_tdb, pc, tpc, ec)
                orb_tot = orb_d + (
                    (Ab * Xb + Fb * Yb + Ac * Xc + Fc * Yc) * al_hip.cos_psi
                    + (Bb * Xb + Gb * Yb + Bc * Xc + Gc * Yc) * al_hip.sin_psi
                )
            nll_a = _al_nll_fast(al_hip.w_al - orb_tot, j_al_c)
            return nll_a + nll_r, nll_a, nll_r, k_d

        best_opt = None
        best_val = 1e18
        for Om_s, om_s in [(115.0, 90.0), (295.0, 270.0), (115.0, 270.0), (295.0, 90.0)]:
            u0 = [1020.0, 0.035, 13.0, Om_s, om_s, 0.0005]
            if ecc_d:
                u0.extend([0.45, t_ref + 250.0])
            u0.extend(list(u_null_rv))
            v_init = _joint_d_eval(np.asarray(u0, dtype=float))[0]
            if v_init < best_val:
                best_val = v_init; best_opt = np.asarray(u0, dtype=float)
        assert best_opt is not None
        opt_d = optimize.minimize(
            lambda u: _joint_d_eval(u)[0], best_opt, method="Powell",
            options={"maxiter": 300, "ftol": 1e-4},
        )
        opt_d = optimize.minimize(
            lambda u: _joint_d_eval(u)[0], opt_d.x, method="Nelder-Mead",
            options={"maxiter": 700, "xatol": 1e-4, "fatol": 1e-4},
        )
        nll_tot_d, nll_a_d, nll_r_d, k_d_b = _joint_d_eval(opt_d.x)
        d2_tot = 2.0 * (nll_null_tot - nll_tot_d)
        k_add = 7 if ecc_d else 5
        dbic = d2_tot - k_add * math.log(n_obs)
        p_d_b = float(opt_d.x[0]); a0_d_b = float(opt_d.x[1]); i_d_b = float(opt_d.x[2])
        a_au = (m_star_msun * (p_d_b / DAYS_PER_JY) ** 2) ** (1.0 / 3.0)
        m_d_mj = (a0_d_b * 1e-3 * d_pc) / a_au * m_star_msun * MSUN_PER_MJUP
        out = {
            "n_obs": n_obs, "p_d": p_d_b, "a0_mas": a0_d_b, "inc_deg": i_d_b,
            "k_rv_ms": float(k_d_b), "m_d_mjup": float(m_d_mj),
            "ecc_d": float(opt_d.x[6]) if ecc_d else 0.0,
            "d2_total": float(d2_tot), "dbic": float(dbic),
        }
        if inner_reflex_inc_deg is None:
            out["d2_al"] = float(2.0 * (nll_null_al - nll_a_d))
            out["d2_rv"] = float(2.0 * (nll_null_rv - nll_r_d))
        return out

    return {
        "sophie_bis_pearson_r": float(bis_r),
        "sophie_bis_pearson_p": float(bis_p),
        "fixed_bc_circ": _fit_joint_case(free_bc=False, two_jit=False, ecc_d=False, use_slope_bis=False, include_hpf=False),
        "free_bc_2jit_circ": _fit_joint_case(free_bc=True, two_jit=True, ecc_d=False, use_slope_bis=False, include_hpf=False),
        "free_bc_2jit_ecc": _fit_joint_case(free_bc=True, two_jit=True, ecc_d=True, use_slope_bis=False, include_hpf=False),
        "free_bc_slope_bis_circ": _fit_joint_case(free_bc=True, two_jit=True, ecc_d=False, use_slope_bis=True, include_hpf=False),
        "free_bc_with_morgan_hpf": _fit_joint_case(free_bc=True, two_jit=True, ecc_d=False, use_slope_bis=False, include_hpf=True),
        "inner_bc_reflex_checks": {
            "inc_10deg": _fit_joint_case(free_bc=True, two_jit=True, ecc_d=False, use_slope_bis=False, include_hpf=False, inner_reflex_inc_deg=10.0),
            "inc_15p5deg": _fit_joint_case(free_bc=True, two_jit=True, ecc_d=False, use_slope_bis=False, include_hpf=False, inner_reflex_inc_deg=15.54),
            "inc_90deg": _fit_joint_case(free_bc=True, two_jit=True, ecc_d=False, use_slope_bis=False, include_hpf=False, inner_reflex_inc_deg=90.0),
        },
    }


def weighted_quantiles(vals: np.ndarray, weights: np.ndarray, qs: list[float]) -> list[float]:
    v = np.asarray(vals, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    idx = np.argsort(v)
    v, w = v[idx], w[idx]
    cdf = np.cumsum(w) / max(1e-30, float(np.sum(w)))
    return [float(np.interp(q, cdf, v)) for q in qs]


def split_rhat_bulk_tail_ess(chains: np.ndarray) -> tuple[float, float, float]:
    """Vehtari et al. (2021) split-Rhat, bulk ESS, and tail ESS for shape (n_chains, n_draws)."""
    def _re(arr: np.ndarray) -> tuple[float, float]:
        m0, n0 = arr.shape
        half = n0 // 2
        sp = np.vstack([arr[:, :half], arr[:, half:2 * half]])
        m, n = sp.shape
        cm = np.mean(sp, axis=1)
        cv = np.var(sp, axis=1, ddof=1)
        W = float(np.mean(cv))
        B = float(n * np.var(cm, ddof=1))
        vh = ((n - 1.0) / n) * W + (1.0 / n) * B
        rh = math.sqrt(vh / max(1e-18, W))
        ml = min(n - 1, 800)
        rho = np.zeros(ml)
        for k in range(m):
            x = sp[k] - cm[k]
            f = np.fft.rfft(x, n=2 * n)
            rho += np.fft.irfft(f * np.conj(f))[:ml] / n
        rho /= m
        rhat_t = 1.0 - (W - rho) / max(1e-18, vh)
        tau = 1.0
        for t in range(1, ml - 1, 2):
            pr = rhat_t[t] + rhat_t[t + 1]
            if pr < 0.0:
                break
            tau += 2.0 * pr
        return float(rh), float((m * n) / max(1.0, tau))

    rh_b, ess_b = _re(chains)
    q05, q95 = np.quantile(chains, [0.05, 0.95])
    _, e05 = _re((chains <= q05).astype(float))
    _, e95 = _re((chains >= q95).astype(float))
    return rh_b, ess_b, min(e05, e95)


def run_4chain_mh_mcmc(
    log_prob_fn: Callable[[np.ndarray], float],
    x0: np.ndarray,
    scales: np.ndarray,
    *,
    n_chains: int = 4,
    n_burn: int = 2500,
    n_steps: int = 18000,
    base_seed: int = 24001,
) -> tuple[np.ndarray, list[float]]:
    ndim = len(x0)
    chains = np.empty((n_chains, n_steps, ndim), dtype=float)
    acc_rates: list[float] = []
    s_fac = 2.38 / math.sqrt(ndim)
    adapt_steps = {400, 900, 1500, n_burn - 1}
    for c in range(n_chains):
        rng = np.random.default_rng(base_seed + c * 1009)
        for _ in range(300):
            cur = x0 + rng.normal(0.0, scales * 1.1)
            lp = float(log_prob_fn(cur))
            if math.isfinite(lp):
                break
        else:
            cur = x0.copy(); lp = float(log_prob_fn(cur))
        L = np.linalg.cholesky(np.diag((scales * 0.55) ** 2))
        hist: list[np.ndarray] = []
        acc_post = 0
        for step in range(n_burn + n_steps):
            prop = cur + L @ rng.normal(0.0, 1.0, size=ndim)
            lp_p = float(log_prob_fn(prop))
            if math.isfinite(lp_p) and (lp_p >= lp or math.log(rng.random()) < (lp_p - lp)):
                cur = prop; lp = lp_p
                if step >= n_burn:
                    acc_post += 1
            if step < n_burn:
                hist.append(cur.copy())
                if step in adapt_steps:
                    arr = np.asarray(hist[-500:])
                    emp = np.cov(arr.T) + np.diag((scales * 1e-3) ** 2)
                    L = np.linalg.cholesky((s_fac ** 2) * emp)
            else:
                chains[c, step - n_burn] = cur
        acc_rates.append(acc_post / n_steps)
    return chains, acc_rates
