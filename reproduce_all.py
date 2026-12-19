"""Wave 8 Front 24 -- Master Offline Reproducibility Pipeline (bundle_p2_v2, R2 Post-Astra Seal).

Recomputes every astrometric fit, joint AL+SOPHIE(+BIS/slope/+Morgan HPF/+inner b,c reflex) fit,
full physical 3D HR 2562 B+c (AL+RV+20-epoch Roberts+2025) fit, 4-chain MCMC posterior + exact
uniform-amplitude/isotropic-orientation Jacobian reweighting + node-averaged 2027-2028 ephemerides,
multiplicity-cleaned single-star controls (25 G6 + 26 G9; 30+30 full), randomized full-control
injections (153 trials), official Gaia DR4 NSS masks, 4-day gap-grouped LOO, 100-day GP red-noise,
known-binary LDS 169/HIP 31293 cross-check, 4 300-DPI plates with full data/text/legend geometry
audit, 15/15 Capa-6 checks, 4 synchronized Markdown reports, and identical SHA256SUMS.txt +
manifest.sha256 directly from frozen files in inputs/.

Usage (bare Python 3.12 with numpy, scipy, matplotlib):
  python -B -W error::RuntimeWarning reproduce_all.py
  python -B -W error::RuntimeWarning reproduce_all.py --run-tests
  python -B -W error::RuntimeWarning reproduce_all.py --check-manifest
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import json
import math
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np
from scipy import optimize, stats

BUNDLE_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE_DIR / "code"))
import astrom_core as core
import build_reports as brep
import make_figures as mfig


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_manifest_files(root: pathlib.Path) -> list[pathlib.Path]:
    skip_names = {"SHA256SUMS.txt", "manifest.sha256"}
    files = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if "__pycache__" in rel.parts or p.suffix == ".pyc":
            continue
        if rel.as_posix() in skip_names:
            continue
        files.append(p)
    files.sort(key=lambda p: p.relative_to(root).as_posix())
    return files


def write_manifests(root: pathlib.Path) -> str:
    files = collect_manifest_files(root)
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in files]
    payload = "\n".join(lines) + "\n"
    (root / "SHA256SUMS.txt").write_text(payload, encoding="utf-8", newline="\n")
    (root / "manifest.sha256").write_text(payload, encoding="utf-8", newline="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_manifests(root: pathlib.Path) -> tuple[bool, str]:
    p1 = root / "SHA256SUMS.txt"
    p2 = root / "manifest.sha256"
    if not p1.exists() or not p2.exists():
        return False, "Missing SHA256SUMS.txt or manifest.sha256"
    t1 = p1.read_text(encoding="utf-8")
    t2 = p2.read_text(encoding="utf-8")
    if t1 != t2:
        return False, "SHA256SUMS.txt and manifest.sha256 differ!"
    expected: dict[str, str] = {}
    for ln in t1.splitlines():
        if not ln.strip():
            continue
        digest, rel = ln.split("  ", 1)
        expected[rel] = digest
    actual_files = {p.relative_to(root).as_posix(): p for p in collect_manifest_files(root)}
    if set(expected.keys()) != set(actual_files.keys()):
        missing = sorted(set(expected.keys()) - set(actual_files.keys()))
        extra = sorted(set(actual_files.keys()) - set(expected.keys()))
        return False, f"File set mismatch: missing={missing[:5]}, extra={extra[:5]}"
    for rel, exp_h in expected.items():
        got_h = sha256_file(actual_files[rel])
        if got_h != exp_h:
            return False, f"Hash mismatch for {rel}: expected {exp_h}, got {got_h}"
    return True, f"Verified {len(expected)}/{len(expected)} files; manifest SHA-256 = {sha256_file(p1)}"


def load_csv_dicts(path: pathlib.Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def qstats(chains: np.ndarray) -> dict[str, float]:
    rh, eb, et = core.split_rhat_bulk_tail_ess(chains)
    q16, q50, q84 = np.quantile(chains, [0.16, 0.50, 0.84])
    return {
        "q50": float(q50), "hi": float(q84 - q50), "lo": float(q50 - q16),
        "q16": float(q16), "q84": float(q84),
        "rhat": float(rh), "bulk_ess": float(eb), "tail_ess": float(et),
    }


def run_pipeline() -> dict[str, Any]:
    inp = BUNDLE_DIR / "inputs"
    out_dir = BUNDLE_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    targets_meta = {r["name"]: r for r in load_csv_dicts(inp / "targets_metadata.csv")}
    controls_meta = load_csv_dicts(inp / "controls_metadata.csv")
    gate_v0 = json.loads((inp / "gate_v0_receipt.json").read_text(encoding="utf-8"))
    lds169_meta = json.loads((inp / "hip31293_lds169_metadata.json").read_text(encoding="utf-8"))

    # Load ALL 6 targets under AGIS mask AND (where non-empty) official Gaia DR4 NSS mask
    al_targets: dict[str, core.TransitALData] = {}
    al_targets_nss: dict[str, core.TransitALData] = {}
    for nm, r in targets_meta.items():
        al_path = inp / "targets_al" / f"epoch_astrom_{r['source_id']}.csv"
        nss_path = inp / "nss_flags" / f"epoch_flags_nss_{r['source_id']}.csv"
        kw = dict(
            rv_kms=float(r["rv_kms"]), plx_mas_persp=float(r["parallax_mas"]),
            pmra_persp=float(r["pmra_masyr"]), pmdec_persp=float(r["pmdec_masyr"]),
        )
        al_targets[nm] = core.load_dr4_epoch_astrometry(al_path, **kw)
        if nss_path.exists() and nss_path.stat().st_size > 0:
            al_targets_nss[nm] = core.load_dr4_epoch_astrometry(al_path, nss_flags_path=nss_path, **kw)

    # 1. Verify exact FoV bit (transit_id >> 15) & 1 across ALL 6 targets (137/137 pairs!)
    tot_flip, tot_pairs = 0, 0
    fov_per_target: dict[str, dict[str, int]] = {}
    for nm in ("LP_768-113", "HR_2562", "HIP_65407", "HD_45652", "HIP_31292", "HD_122562"):
        nf, npa = core.verify_fov_pair_flips(al_targets[nm])
        tot_flip += nf; tot_pairs += npa
        fov_per_target[nm] = {"flipped": nf, "pairs": npa}

    # 2. Positive Controls (LP 768-113 b blind full-orbit & HD 122562 b partial-orbit)
    pc1_al = al_targets["LP_768-113"]
    pc1_fit = core.blind_eccentric_search(pc1_al, p_lo=50.0, p_hi=3000.0, n_grid=320, ecc_max=0.75)
    pc1_circ = core.blind_circular_search(pc1_al, p_lo=150.0, p_hi=3000.0, n_grid=240, base_model="5p")
    pc2_al = al_targets["HD_122562"]
    pc2_fit = core.blind_eccentric_search(pc2_al, p_lo=200.0, p_hi=3800.0, n_grid=300, ecc_max=0.75)
    pc2_base5 = core.fit_linear_al_profile_jitter(pc2_al, core.design_matrix_poly(pc2_al, "5p"))
    pc2_fixed: dict[str, Any] | None = None
    for tp_try in np.linspace(2455500.0, 2458300.0, 120):
        kf = core.fit_kepler_fixed_p(pc2_al, 2778.0, float(tp_try), 0.71, base_model="5p")
        if pc2_fixed is None or float(kf["nll"]) < float(pc2_fixed["nll"]):
            pc2_fixed = kf
    assert pc2_fixed is not None
    pc2_fixed_d2 = float(2.0 * (float(pc2_base5["nll"]) - float(pc2_fixed["nll"])))
    # NSS-mask 7p/9p check for HD 122562
    pc2_n = al_targets_nss["HD_122562"]
    pc2_n5 = core.fit_linear_al_profile_jitter(pc2_n, core.design_matrix_poly(pc2_n, "5p"))
    pc2_n7 = core.fit_linear_al_profile_jitter(pc2_n, core.design_matrix_poly(pc2_n, "7p"))

    positive_controls = {
        "LP_768-113": {
            "source_id": targets_meta["LP_768-113"]["source_id"], "n_good": pc1_al.n_good_transits,
            "p_pub_d": 1335.3213, "a0_pub_mas": 0.118348, "inc_pub_deg": 109.5066, "plx_pub_mas": 68.0208,
            "p_rec_d": float(pc1_fit["period_d"]), "a0_rec_mas": float(pc1_fit["a0_mas"]),
            "inc_rec_deg": float(pc1_fit["inc_deg"]), "plx_rec_mas": float(pc1_fit["theta"][2]),
            "ecc_rec": float(pc1_fit["ecc"]), "d2_vs_5p": float(pc1_fit["d2_vs_5p"]),
            "dbic_vs_5p": float(pc1_fit["dbic_vs_5p"]),
            "fov_diff_chi2_4dof": float(pc1_circ["fov_diff_chi2_4dof"]), "fov_diff_pval": float(pc1_circ["fov_diff_pval"]),
        },
        "HD_122562": {
            "source_id": targets_meta["HD_122562"]["source_id"], "n_good": pc2_al.n_good_transits,
            "n_good_nss": pc2_n.n_good_transits, "nss_dbic7": float(pc2_n5["bic_with_jit"] - pc2_n7["bic_with_jit"]),
            "p_pub_d": 2778.0, "e_pub": 0.71, "p_rec_d": float(pc2_fit["period_d"]),
            "a0_rec_mas": float(pc2_fit["a0_mas"]), "inc_rec_deg": float(pc2_fit["inc_deg"]),
            "ecc_rec": float(pc2_fit["ecc"]), "d2_vs_5p": float(pc2_fit["d2_vs_5p"]),
            "dbic_vs_5p": float(pc2_fit["dbic_vs_5p"]),
            "fixed_rv_a0_mas": float(pc2_fixed["a0_mas"]), "fixed_rv_a0_err_mas": float(pc2_fixed["a0_err_mas"]),
            "fixed_rv_a0_snr": float(pc2_fixed["a0_snr"]), "fixed_rv_inc_deg": float(pc2_fixed["inc_deg"]),
            "fixed_rv_d2_vs_5p": pc2_fixed_d2,
        },
    }

    # Exact Julian 2027.0..2028.5 epochs (J2000.0 = 2451545.0 + 27 * 365.25 = 2461406.75!)
    ep_yrs = [2027.0, 2027.5, 2028.0, 2028.5]
    ep_jds = [2451545.0 + (ey - 2000.0) * 365.25 for ey in ep_yrs]

    # =========================================================================
    # 3. PILLAR 1 (PRIMARY RV PRIORITY): HIP 65407 d (B . E1 . [OBJ])
    # =========================================================================
    al_hip = al_targets["HIP_65407"]
    t_ref_hip = float(np.median(al_hip.bjd_tdb))
    d_pc_hip = float(targets_meta["HIP_65407"]["d_pc"])
    mst_hip = float(targets_meta["HIP_65407"]["st_mass_msun"])
    hip_5p = core.fit_linear_al_profile_jitter(al_hip, core.design_matrix_poly(al_hip, "5p"))
    hip_7p = core.fit_linear_al_profile_jitter(al_hip, core.design_matrix_poly(al_hip, "7p"))
    hip_9p = core.fit_linear_al_profile_jitter(al_hip, core.design_matrix_poly(al_hip, "9p"))
    hip_c5 = core.blind_circular_search(al_hip, p_lo=150.0, p_hi=3500.0, n_grid=280, base_model="5p", return_grid=True)
    hip_c7 = core.blind_circular_search(al_hip, p_lo=150.0, p_hi=3500.0, n_grid=280, base_model="7p")

    # Following FoV independent rescan disclosure
    hip_fov1_rescan = core.blind_circular_search(core.subset_al(al_hip, al_hip.fov == 1), p_lo=150.0, p_hi=3500.0, n_grid=200, base_model="5p", do_fov_split=False)
    # Harmonics at 365.25 / 730.5 / 1095.75 d
    hip_harmonics = {}
    for ph in (365.25, 730.5, 1095.75):
        kh = core.fit_kepler_fixed_p(al_hip, ph, t_ref_hip, 0.0, base_model="5p")
        hip_harmonics[f"P_{ph:.2f}d"] = float(2.0 * (float(hip_5p["nll"]) - float(kh["nll"])))
    # May 8-12, 2015 drop (JD 2457150.5..2457155.5)
    m_nomay_hip = ~((al_hip.bjd_tdb >= 2457150.5) & (al_hip.bjd_tdb <= 2457155.5))
    al_hip_nomay = core.subset_al(al_hip, m_nomay_hip)
    hip_nomay_c5 = core.blind_circular_search(al_hip_nomay, p_lo=700.0, p_hi=1400.0, n_grid=80, base_model="5p")

    # Per-transit LOO & 4-day gap-grouped LOO
    loo_hip = []
    for i in range(al_hip.n_good_transits):
        m = np.ones(al_hip.n_good_transits, dtype=bool); m[i] = False
        ai = core.subset_al(al_hip, m)
        b_i = core.fit_linear_al_profile_jitter(ai, core.design_matrix_poly(ai, "5p"))
        k_i = core.fit_kepler_fixed_p(ai, float(hip_c5["p_best"]), t_ref_hip, 0.0, base_model="5p")
        loo_hip.append(float(2.0 * (float(b_i["nll"]) - float(k_i["nll"]))))
    grps_hip = core.group_transits_by_gap(al_hip.bjd_tdb, gap_days=4.0)
    gloo_hip = []
    for g in grps_hip:
        m = np.ones(al_hip.n_good_transits, dtype=bool); m[g] = False
        ai = core.subset_al(al_hip, m)
        b_i = core.fit_linear_al_profile_jitter(ai, core.design_matrix_poly(ai, "5p"))
        k_i = core.fit_kepler_fixed_p(ai, float(hip_c5["p_best"]), t_ref_hip, 0.0, base_model="5p")
        gloo_hip.append(float(2.0 * (float(b_i["nll"]) - float(k_i["nll"]))))

    # 100-day exponential-kernel correlated noise GP profile
    gp_hip_5p = core.fit_gp_al_profile(al_hip, core.design_matrix_poly(al_hip, "5p"), tau_days=100.0)
    gp_hip_orb = core.fit_gp_al_profile(al_hip, core.design_matrix_orbit(al_hip, float(hip_c5["p_best"]), t_ref_hip, 0.0, base_model="5p"), tau_days=100.0)
    gp_hip_d2 = float(2.0 * (gp_hip_5p["nll"] - gp_hip_orb["nll"]))
    gp_hip_dbic = float(gp_hip_d2 - 5.0 * math.log(al_hip.n_good_transits))

    # Inclination profile: BOTH fixed zero-jitter AND re-profiled jitter INCLUDING i=90 deg!
    X5_hip = core.design_matrix_poly(al_hip, "5p")
    Xo_hip_p, Yo_hip_p = core.kepler_xy(al_hip.bjd_tdb, float(hip_c5["p_best"]), t_ref_hip, 0.0)
    var_hip0 = al_hip.sigma_al ** 2
    W5_hip0 = X5_hip / np.sqrt(var_hip0)[:, None]
    inc_grid = [5, 10, 15, 25, 45, 60, 75, 90, 105, 120, 135, 150, 165, 175]
    d2_inc_fixj: list[float] = []
    d2_inc_profj: list[float] = []
    for inc_v in inc_grid:
        def _nll_fix(u: np.ndarray) -> float:
            Ai, Bi, Fi, Gi = core.campbell_to_ti(abs(float(u[0])), float(inc_v), float(u[1]), float(u[2]))
            orb_i = (Ai * Xo_hip_p + Fi * Yo_hip_p) * al_hip.cos_psi + (Bi * Xo_hip_p + Gi * Yo_hip_p) * al_hip.sin_psi
            ys = al_hip.w_al - orb_i
            th_i = np.linalg.lstsq(W5_hip0, ys / np.sqrt(var_hip0), rcond=None)[0]
            return 0.5 * float(np.sum(((ys - X5_hip @ th_i) ** 2) / var_hip0) + np.sum(np.log(2.0 * np.pi * var_hip0)))

        def _nll_prof(u: np.ndarray) -> float:
            Ai, Bi, Fi, Gi = core.campbell_to_ti(abs(float(u[0])), float(inc_v), float(u[1]), float(u[2]))
            jj = abs(float(u[3]))
            if jj > 0.25:
                return 1e12
            v_j = var_hip0 + jj * jj
            orb_i = (Ai * Xo_hip_p + Fi * Yo_hip_p) * al_hip.cos_psi + (Bi * Xo_hip_p + Gi * Yo_hip_p) * al_hip.sin_psi
            ys = al_hip.w_al - orb_i
            inv_s = 1.0 / np.sqrt(v_j)
            W_j = X5_hip * inv_s[:, None]
            th_i = np.linalg.lstsq(W_j, ys * inv_s, rcond=None)[0]
            return 0.5 * float(np.sum(((ys - X5_hip @ th_i) ** 2) / v_j) + np.sum(np.log(2.0 * np.pi * v_j)))

        bv, bu = 1e18, np.array([0.04, 45.0, 90.0])
        for Om0 in (0.0, 60.0, 120.0):
            for om0 in (0.0, 90.0, 180.0, 270.0):
                vv = _nll_fix(np.array([0.04, Om0, om0]))
                if vv < bv:
                    bv, bu = vv, np.array([0.04, Om0, om0])
        op_f = optimize.minimize(_nll_fix, bu, method="Nelder-Mead", options={"maxiter": 250})
        op_p = optimize.minimize(_nll_prof, np.append(op_f.x, 0.015), method="Nelder-Mead", options={"maxiter": 300})
        d2_inc_fixj.append(float(2.0 * (float(hip_5p["nll"]) - float(op_f.fun))))
        d2_inc_profj.append(float(2.0 * (float(hip_5p["nll"]) - min(float(op_f.fun), float(op_p.fun)))))
    chir_fix_no90 = float(max(d2_inc_fixj[:7]) - max(d2_inc_fixj[8:]))
    chir_prof_inc90 = float(max(d2_inc_profj[:7]) - max(d2_inc_profj[7:]))

    # Load Hebrard+2016 65 SOPHIE RVs (UTC -> TDB!) with BIS + Morgan+2025 6 HPF RVs (TDB!) + Gaia Photometry
    sp_rows = load_csv_dicts(inp / "hip65407_sophie_rv.csv")
    t_rv = core.utc_jd_to_tdb_jd(np.array([float(r["bjd_utc"]) for r in sp_rows], dtype=float))
    y_rv = np.array([float(r["rv_ms"]) for r in sp_rows], dtype=float)
    e_rv = np.array([float(r["err_ms"]) for r in sp_rows], dtype=float)
    bis_rv = np.array([float(r["bis_ms"]) for r in sp_rows], dtype=float)
    is_sp = np.array([1.0 if r["inst"] == "SOPHIE+" else 0.0 for r in sp_rows], dtype=float)
    hpf_rows = load_csv_dicts(inp / "hip65407_morgan_hpf_rv.csv")
    t_hpf = np.array([float(r["bjd_tdb"]) for r in hpf_rows], dtype=float)
    y_hpf = np.array([float(r["rv_ms"]) for r in hpf_rows], dtype=float)
    e_hpf = np.array([float(r["err_ms"]) for r in hpf_rows], dtype=float)

    hip_joint_suite = core.fit_hip65407_joint_suite(
        al_hip, t_rv, y_rv, e_rv, bis_rv, is_sp, t_hpf, y_hpf, e_hpf,
        d_pc=d_pc_hip, m_star_msun=mst_hip,
    )
    hip_phot = core.load_gaia_photometry_summary(inp / "hip65407_gaia_photometry.csv", period_check_d=1041.5)

    # 4-chain x 18,000-step MCMC for HIP 65407 d (non-singular Thiele-Innes + exact isotropic reweighting!)
    cb_h, sb_h = core.rv_kepler_basis(t_rv, 28.1237, 2456558.5, 0.145)
    cc_h, sc_h = core.rv_kepler_basis(t_rv, 67.308, 2456555.0, 0.119)
    X_rv_bc = np.column_stack([np.ones_like(t_rv), is_sp, cb_h, sb_h, cc_h, sc_h])

    def _fit_sophie_prof(extra_rv: np.ndarray | None = None) -> tuple[float, float]:
        yu = y_rv if extra_rv is None else (y_rv - extra_rv)
        def _obj(lj: float) -> float:
            jit = math.exp(lj) if lj > -14.0 else 0.0
            var = e_rv * e_rv + jit * jit
            W = X_rv_bc / np.sqrt(var)[:, None]
            th = np.linalg.lstsq(W, yu / np.sqrt(var), rcond=None)[0]
            return 0.5 * float(np.sum(((yu - X_rv_bc @ th) ** 2) / var) + np.sum(np.log(2.0 * np.pi * var)))
        oj = optimize.minimize_scalar(_obj, bounds=(-6.0, math.log(30.0)), method="bounded")
        n0 = _obj(-20.0)
        return (n0, 0.0) if n0 <= float(oj.fun) else (float(oj.fun), math.exp(float(oj.x)))

    nll_rv_base, jit_rv_base = _fit_sophie_prof(None)

    def lp_hip_mcmc(u: np.ndarray) -> float:
        P_u, A_u, B_u, F_u, G_u, lj_al, lj_rv = u
        if not (750.0 <= P_u <= 1350.0 and -12.0 <= lj_al <= -2.5 and -1.0 <= lj_rv <= 3.2):
            return -np.inf
        if max(abs(A_u), abs(B_u), abs(F_u), abs(G_u)) > 0.15:
            return -np.inf
        jit_al = math.exp(lj_al)
        var_al = al_hip.sigma_al ** 2 + jit_al ** 2
        Xo, Yo = core.kepler_xy(al_hip.bjd_tdb, P_u, t_ref_hip, 0.0)
        orb_al = (A_u * Xo + F_u * Yo) * al_hip.cos_psi + (B_u * Xo + G_u * Yo) * al_hip.sin_psi
        y_al = al_hip.w_al - orb_al
        inv_s = 1.0 / np.sqrt(var_al)
        W_al = X5_hip * inv_s[:, None]
        th_al = np.linalg.lstsq(W_al, y_al * inv_s, rcond=None)[0]
        chi2_al = float(np.sum(((y_al - X5_hip @ th_al) ** 2) / var_al))
        s1, ld1 = np.linalg.slogdet(W_al.T @ W_al)
        if s1 <= 0:
            return -np.inf
        lp_al = -0.5 * (chi2_al + float(np.sum(np.log(var_al))) + float(ld1))
        cp = core.thiele_innes_to_campbell(A_u, B_u, F_u, G_u)
        a0_au = (cp["a0_mas"] / 1000.0) * d_pc_hip
        K_ms = (2.0 * math.pi * a0_au / (P_u / 365.25)) * core.AU_YR_TO_MS * math.sin(math.radians(cp["inc_deg"]))
        om_r = math.radians(cp["omega_deg"])
        M_rv = 2.0 * np.pi * (t_rv - t_ref_hip) / P_u
        rv_unit = K_ms * np.cos(M_rv + om_r)
        jit_rv = math.exp(lj_rv)
        var_rv = e_rv * e_rv + jit_rv * jit_rv
        inv_r = 1.0 / np.sqrt(var_rv)
        W_rv = X_rv_bc * inv_r[:, None]
        s2, ld2 = np.linalg.slogdet(W_rv.T @ W_rv)
        if s2 <= 0:
            return -np.inf
        const_rv = float(np.sum(np.log(var_rv))) + float(ld2)
        lps_b = []
        for sgn in (+1.0, -1.0):
            yr = y_rv - sgn * rv_unit
            thr = np.linalg.lstsq(W_rv, yr * inv_r, rcond=None)[0]
            c2r = float(np.sum(((yr - X_rv_bc @ thr) ** 2) / var_rv))
            lps_b.append(-0.5 * (c2r + const_rv))
        mx = max(lps_b)
        lp_rv = mx + math.log(0.5 * math.exp(lps_b[0] - mx) + 0.5 * math.exp(lps_b[1] - mx))
        return lp_al + lp_rv - math.log(P_u)

    x0_hip = np.array([1020.0, -0.025, -0.025, +0.025, -0.025, -6.5, math.log(9.0)])
    sc_hip = np.array([30.0, 0.006, 0.006, 0.006, 0.006, 0.8, 0.15])
    ch_hip, acc_hip_m = core.run_4chain_mh_mcmc(lp_hip_mcmc, x0_hip, sc_hip, n_chains=4, n_burn=2500, n_steps=18000, base_seed=24020)
    nc_h, ns_h, _ = ch_hip.shape
    a0_h_c = np.empty((nc_h, ns_h)); inc_h_c = np.empty((nc_h, ns_h)); om_h_c = np.empty((nc_h, ns_h))
    for c in range(nc_h):
        for s in range(ns_h):
            cp = core.thiele_innes_to_campbell(ch_hip[c, s, 1], ch_hip[c, s, 2], ch_hip[c, s, 3], ch_hip[c, s, 4])
            a0_h_c[c, s] = cp["a0_mas"]; inc_h_c[c, s] = cp["inc_deg"]; om_h_c[c, s] = cp["omega_deg"]
    P_h_c = ch_hip[:, :, 0]
    a_au_h_c = (mst_hip * (P_h_c / 365.25) ** 2) ** (1.0 / 3.0)
    md_h_c = (a0_h_c / 1000.0) * d_pc_hip / a_au_h_c * mst_hip * core.MSUN_PER_MJUP
    K_h_c = (2.0 * np.pi * (a0_h_c / 1000.0) * d_pc_hip / (P_h_c / 365.25)) * core.AU_YR_TO_MS * np.sin(np.deg2rad(inc_h_c))
    jit_al_h_c = np.exp(ch_hip[:, :, 5]); jit_rv_h_c = np.exp(ch_hip[:, :, 6])

    # Exact importance reweighting from flat TI to uniform-a0, isotropic cos(i) prior: w = 1 / (a0^3 * sin^2 i)
    sin2_h = np.maximum(1e-4, np.sin(np.deg2rad(inc_h_c)) ** 2)
    w_iso_h = 1.0 / ((np.maximum(1e-4, a0_h_c) ** 3) * sin2_h)
    w_iso_h = w_iso_h / float(np.sum(w_iso_h))
    iso_ess_h = float(1.0 / np.sum(w_iso_h * w_iso_h))
    iso_inc_q = core.weighted_quantiles(inc_h_c, w_iso_h, [0.16, 0.50, 0.84, 0.95])
    iso_md_q = core.weighted_quantiles(md_h_c, w_iso_h, [0.16, 0.50, 0.84])
    iso_p_q = core.weighted_quantiles(P_h_c, w_iso_h, [0.16, 0.50, 0.84])

    hip_mcmc_dict: dict[str, Any] = {
        "n_chains": nc_h, "n_steps_per_chain": ns_h, "n_total_draws": nc_h * ns_h,
        "acceptance_rates": [round(a, 4) for a in acc_hip_m],
        "P_d": qstats(P_h_c), "a_AU": qstats(a_au_h_c), "a0_mas": qstats(a0_h_c),
        "M_d_MJup": qstats(md_h_c), "inc_deg": qstats(inc_h_c), "K_RV_ms": qstats(K_h_c),
        "jit_al": qstats(jit_al_h_c), "jit_rv": qstats(jit_rv_h_c),
        "inc_deg_p95": float(np.quantile(inc_h_c, 0.95)),
        "p_prograde_pct": float(100.0 * np.mean(inc_h_c < 90.0)),
        "isotropic_prior_reweighted": {
            "effective_sample_size": iso_ess_h,
            "P_d_q50": iso_p_q[1], "M_d_MJup_q50": iso_md_q[1],
            "inc_deg_q16": iso_inc_q[0], "inc_deg_q50": iso_inc_q[1],
            "inc_deg_q84": iso_inc_q[2], "inc_deg_p95": iso_inc_q[3],
        },
    }
    key_hip_params = ["P_d", "a0_mas", "M_d_MJup", "inc_deg", "K_RV_ms", "jit_al", "jit_rv"]
    hip_mcmc_dict["max_rhat"] = max(hip_mcmc_dict[k]["rhat"] for k in key_hip_params)
    hip_mcmc_dict["min_bulk_ess"] = min(hip_mcmc_dict[k]["bulk_ess"] for k in key_hip_params)
    hip_mcmc_dict["min_tail_ess"] = min(hip_mcmc_dict[k]["tail_ess"] for k in key_hip_params)

    # Exact SOPHIE phase-shift coherence: report BOTH exact delta_phi = 180 deg opposite phase AND min over 36 phases!
    fl_hip = ch_hip.reshape(-1, 7)
    med_u = np.median(fl_hip, axis=0)
    cp_m = core.thiele_innes_to_campbell(float(med_u[1]), float(med_u[2]), float(med_u[3]), float(med_u[4]))
    K_m = (2.0 * math.pi * (cp_m["a0_mas"] / 1000.0) * d_pc_hip / (float(med_u[0]) / 365.25)) * core.AU_YR_TO_MS * math.sin(math.radians(cp_m["inc_deg"]))
    M_m = 2.0 * np.pi * (t_rv - t_ref_hip) / float(med_u[0])
    d2_b_pos = 2.0 * (nll_rv_base - _fit_sophie_prof(K_m * np.cos(M_m + math.radians(cp_m["omega_deg"])))[0])
    d2_b_neg = 2.0 * (nll_rv_base - _fit_sophie_prof(-K_m * np.cos(M_m + math.radians(cp_m["omega_deg"])))[0])
    best_sgn = +1.0 if d2_b_pos >= d2_b_neg else -1.0
    d2_sh = [
        2.0 * (nll_rv_base - _fit_sophie_prof(best_sgn * K_m * np.cos(M_m + math.radians(cp_m["omega_deg"]) + float(sh)))[0])
        for sh in np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    ]

    # Per-draw node-weighted (+1 vs -1) RV mixture 2027-2028 ephemeris at EXACT Julian epochs!
    idx_eh = np.linspace(0, len(fl_hip) - 1, 2500, dtype=int)
    node_p_plus = np.empty(len(idx_eh), dtype=float)
    draw_k = np.empty(len(idx_eh), dtype=float)
    draw_om = np.empty(len(idx_eh), dtype=float)
    for k_idx, di in enumerate(idx_eh):
        u_i = fl_hip[di]
        cp_i = core.thiele_innes_to_campbell(float(u_i[1]), float(u_i[2]), float(u_i[3]), float(u_i[4]))
        ki = (2.0 * math.pi * (cp_i["a0_mas"] / 1000.0) * d_pc_hip / (float(u_i[0]) / 365.25)) * core.AU_YR_TO_MS * math.sin(math.radians(cp_i["inc_deg"]))
        om_ri = math.radians(cp_i["omega_deg"])
        draw_k[k_idx] = ki; draw_om[k_idx] = om_ri
        rv_u = ki * np.cos(2.0 * np.pi * (t_rv - t_ref_hip) / float(u_i[0]) + om_ri)
        var_r = e_rv * e_rv + math.exp(2.0 * float(u_i[6]))
        inv_r = 1.0 / np.sqrt(var_r)
        W_r = X_rv_bc * inv_r[:, None]
        yr_p = y_rv - rv_u; yr_m = y_rv + rv_u
        c2_p = float(np.sum(((yr_p - X_rv_bc @ np.linalg.lstsq(W_r, yr_p * inv_r, rcond=None)[0]) ** 2) / var_r))
        c2_m = float(np.sum(((yr_m - X_rv_bc @ np.linalg.lstsq(W_r, yr_m * inv_r, rcond=None)[0]) ** 2) / var_r))
        dl = -0.5 * (c2_p - c2_m)
        node_p_plus[k_idx] = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, dl))))

    hip_eph = []
    for ey, ejd in zip(ep_yrs, ep_jds):
        P_v = fl_hip[idx_eh, 0]
        M_v = 2.0 * np.pi * (ejd - t_ref_hip) / P_v
        X_v, Y_v = np.cos(M_v), np.sin(M_v)
        ddec_v = (fl_hip[idx_eh, 1] * X_v + fl_hip[idx_eh, 3] * Y_v) * 1000.0
        dra_v = (fl_hip[idx_eh, 2] * X_v + fl_hip[idx_eh, 4] * Y_v) * 1000.0
        rv_pos = draw_k * np.cos(M_v + draw_om)
        rv_neg = -rv_pos
        # Exact node-weighted mixture distribution (combining + and - branches weighted by P(+|draw) and 1-P(+|draw))
        rv_mix_vals = np.concatenate([rv_pos, rv_neg])
        rv_mix_w = np.concatenate([node_p_plus, 1.0 - node_p_plus])
        rv_mix_w /= float(np.sum(rv_mix_w))
        rv_med = core.weighted_quantiles(rv_mix_vals, rv_mix_w, [0.50])[0]
        rv_mean = float(np.sum(rv_mix_w * rv_mix_vals))
        rv_std = math.sqrt(max(0.0, float(np.sum(rv_mix_w * ((rv_mix_vals - rv_mean) ** 2)))))
        hip_eph.append({
            "epoch_yr": ey, "jd_tdb": ejd,
            "dra_uas_med": float(np.median(dra_v)), "dra_uas_std": float(np.std(dra_v)),
            "ddec_uas_med": float(np.median(ddec_v)), "ddec_uas_std": float(np.std(ddec_v)),
            "rv_ms_node_mix_med": float(rv_med), "rv_ms_node_mix_std": float(rv_std),
            "rv_ms_pos_branch_med": float(np.median(rv_pos)),
        })

    erv_hip = core.load_gaia_epoch_rv(inp / "epoch_rv" / f"epoch_rvs_{targets_meta['HIP_65407']['source_id']}.csv")
    th5_h = hip_c5["fit_obj"]["theta"]
    w_sig_hip = (al_hip.w_al - X5_hip @ th5_h[:5]) * 1000.0
    w_mod_hip = ((hip_c5["A"] * Xo_hip_p + hip_c5["F"] * Yo_hip_p) * al_hip.cos_psi + (hip_c5["B"] * Xo_hip_p + hip_c5["G"] * Yo_hip_p) * al_hip.sin_psi) * 1000.0
    w_err_hip = np.sqrt(al_hip.sigma_al ** 2 + float(hip_c5["orb_jit"]) ** 2) * 1000.0

    # =========================================================================
    # 4. PILLAR 2: HR 2562 (B . E1 . [OBJ] -- Empirical 9p Jerk vs Physical B+c)
    # =========================================================================
    al_hr = al_targets["HR_2562"]
    t_ref_hr = float(np.median(al_hr.bjd_tdb))
    d_pc_hr = float(targets_meta["HR_2562"]["d_pc"])
    mst_hr = float(targets_meta["HR_2562"]["st_mass_msun"])
    hr_5p = core.fit_linear_al_profile_jitter(al_hr, core.design_matrix_poly(al_hr, "5p"))
    hr_7p = core.fit_linear_al_profile_jitter(al_hr, core.design_matrix_poly(al_hr, "7p"))
    hr_9p = core.fit_linear_al_profile_jitter(al_hr, core.design_matrix_poly(al_hr, "9p"))
    hr_c5 = core.blind_circular_search(al_hr, p_lo=150.0, p_hi=3500.0, n_grid=280, base_model="5p")
    hr_c7 = core.blind_circular_search(al_hr, p_lo=150.0, p_hi=3500.0, n_grid=280, base_model="7p", return_grid=True)
    hr_c6p = core.blind_circular_search(al_hr, p_lo=150.0, p_hi=3500.0, n_grid=280, base_model="6p_pa", pa_deg=298.8)

    dbic_hr_7v5 = float(hr_5p["bic_with_jit"] - hr_7p["bic_with_jit"])
    dbic_hr_9v5 = float(hr_5p["bic_with_jit"] - hr_9p["bic_with_jit"])
    dbic_hr_c7_vs_9p = float(hr_9p["bic_with_jit"] - (2.0 * float(hr_c7["fit_obj"]["nll"]) + 13.0 * math.log(al_hr.n_good_transits)))
    emp_jerk_hr = math.hypot(float(hr_9p["theta"][7]), float(hr_9p["theta"][8]))

    th7 = hr_c7["fit_obj"]["theta"]
    ara_hr, adec_hr = float(th7[5]), float(th7[6])
    pa_acc_hr = math.degrees(math.atan2(ara_hr, adec_hr)) % 360.0
    a_mag_hr, a_err_hr = core.accel_mag_and_projected_err(ara_hr, adec_hr, hr_c7["fit_obj"]["cov"][5:7, 5:7])
    r_au_b = 0.640 * d_pc_hr

    # Pure Gate-4 subset (including honest comparison vs empirical 9p jerk!)
    m_g4 = np.array([g == "(12, 4, 4, 4, 4, 4, 4, 4, 4, 4)" for g in al_hr.gates_str], dtype=bool)
    al_hr_g4 = core.subset_al(al_hr, m_g4)
    g4_7 = core.fit_linear_al_profile_jitter(al_hr_g4, core.design_matrix_poly(al_hr_g4, "7p"))
    g4_9 = core.fit_linear_al_profile_jitter(al_hr_g4, core.design_matrix_poly(al_hr_g4, "9p"))
    g4_k = core.fit_kepler_fixed_p(al_hr_g4, float(hr_c7["p_best"]), t_ref_hr, 0.0, base_model="7p")
    g4_d2 = float(2.0 * (float(g4_7["nll"]) - float(g4_k["nll"])))
    g4_dbic_vs_9p = float(g4_9["bic_with_jit"] - (2.0 * float(g4_k["nll"]) + 13.0 * math.log(al_hr_g4.n_good_transits)))

    # Per-transit LOO + 4-day gap-grouped LOO + 100-day GP red-noise
    loo_hr = []
    for i in range(al_hr.n_good_transits):
        m = np.ones(al_hr.n_good_transits, dtype=bool); m[i] = False
        ai = core.subset_al(al_hr, m)
        b_i = core.fit_linear_al_profile_jitter(ai, core.design_matrix_poly(ai, "7p"))
        k_i = core.fit_kepler_fixed_p(ai, float(hr_c7["p_best"]), t_ref_hr, 0.0, base_model="7p")
        loo_hr.append(float(2.0 * (float(b_i["nll"]) - float(k_i["nll"]))))
    grps_hr = core.group_transits_by_gap(al_hr.bjd_tdb, gap_days=4.0)
    gloo_hr = []
    for g in grps_hr:
        m = np.ones(al_hr.n_good_transits, dtype=bool); m[g] = False
        ai = core.subset_al(al_hr, m)
        b_i = core.fit_linear_al_profile_jitter(ai, core.design_matrix_poly(ai, "7p"))
        k_i = core.fit_kepler_fixed_p(ai, float(hr_c7["p_best"]), t_ref_hr, 0.0, base_model="7p")
        gloo_hr.append(float(2.0 * (float(b_i["nll"]) - float(k_i["nll"]))))
    gp_hr_7p = core.fit_gp_al_profile(al_hr, core.design_matrix_poly(al_hr, "7p"), tau_days=100.0)
    gp_hr_orb = core.fit_gp_al_profile(al_hr, core.design_matrix_orbit(al_hr, float(hr_c7["p_best"]), t_ref_hr, 0.0, base_model="7p"), tau_days=100.0)
    gp_hr_d2 = float(2.0 * (gp_hr_7p["nll"] - gp_hr_orb["nll"]))
    gp_hr_dbic = float(gp_hr_d2 - 5.0 * math.log(al_hr.n_good_transits))

    # Full Physical 3D HR 2562 B vs B+c Joint Fit (70 AL + 35 valid Gaia RVs + 20 Roberts+2025 epochs!)
    erv_hr = core.load_gaia_epoch_rv(inp / "epoch_rv" / f"epoch_rvs_{targets_meta['HR_2562']['source_id']}.csv")
    roberts_rows = load_csv_dicts(inp / "hr2562b_roberts2025_astrometry.csv")
    hr_phys_bc = core.fit_hr2562_physical_b_and_c(al_hr, erv_hr, roberts_rows, d_pc=d_pc_hr, m_star_msun=mst_hr)

    # 4-chain x 18,000-step MCMC for HR 2562 c reporting BOTH node branches (119.5 & 299.5 deg!)
    X5_hr = core.design_matrix_poly(al_hr, "5p")
    pa_b_r = math.radians(298.8)
    acc_b_col = 0.5 * (math.sin(pa_b_r) * al_hr.sin_psi + math.cos(pa_b_r) * al_hr.cos_psi) * (al_hr.t_yr ** 2)

    def lp_hr_mcmc(u: np.ndarray) -> float:
        P_u, aB_u, A_u, B_u, F_u, G_u, lj_u = u
        if not (600.0 <= P_u <= 2200.0 and 0.0 <= aB_u <= 0.085 and -8.0 <= lj_u <= -1.5):
            return -np.inf
        if max(abs(A_u), abs(B_u), abs(F_u), abs(G_u)) > 0.35:
            return -np.inf
        jit = math.exp(lj_u)
        var = al_hr.sigma_al ** 2 + jit ** 2
        Xo, Yo = core.kepler_xy(al_hr.bjd_tdb, P_u, t_ref_hr, 0.0)
        orb = (A_u * Xo + F_u * Yo) * al_hr.cos_psi + (B_u * Xo + G_u * Yo) * al_hr.sin_psi + aB_u * acc_b_col
        y = al_hr.w_al - orb
        inv_s = 1.0 / np.sqrt(var)
        W = X5_hr * inv_s[:, None]
        th = np.linalg.lstsq(W, y * inv_s, rcond=None)[0]
        chi2 = float(np.sum(((y - X5_hr @ th) ** 2) / var))
        s1, ld1 = np.linalg.slogdet(W.T @ W)
        if s1 <= 0:
            return -np.inf
        lp_prior = -0.5 * ((aB_u - 0.035) / 0.015) ** 2 - math.log(P_u)
        return -0.5 * (chi2 + float(np.sum(np.log(var))) + float(ld1)) + lp_prior

    x0_hr = np.array([1230.0, 0.030, -0.025, +0.020, +0.045, -0.080, math.log(0.035)])
    sc_hr = np.array([90.0, 0.008, 0.012, 0.012, 0.012, 0.012, 0.15])
    ch_hr, acc_hr = core.run_4chain_mh_mcmc(lp_hr_mcmc, x0_hr, sc_hr, n_chains=4, n_burn=2500, n_steps=18000, base_seed=24010)
    nc, ns, _ = ch_hr.shape
    a0_hr_c = np.empty((nc, ns)); inc_hr_c = np.empty((nc, ns)); Om_hr_c = np.empty((nc, ns))
    for c in range(nc):
        for s in range(ns):
            cp = core.thiele_innes_to_campbell(ch_hr[c, s, 2], ch_hr[c, s, 3], ch_hr[c, s, 4], ch_hr[c, s, 5])
            a0_hr_c[c, s] = cp["a0_mas"]; inc_hr_c[c, s] = cp["inc_deg"]
            Om_hr_c[c, s] = ((cp["Omega_deg"] - 30.0) % 180.0) + 30.0
    P_hr_c = ch_hr[:, :, 0]; aB_hr_c = ch_hr[:, :, 1]; jit_hr_c = np.exp(ch_hr[:, :, 6])
    a_au_hr_c = (mst_hr * (P_hr_c / 365.25) ** 2) ** (1.0 / 3.0)
    mc_hr_c = (a0_hr_c / 1000.0) * d_pc_hr / a_au_hr_c * mst_hr * core.MSUN_PER_MJUP
    mb_hr_c = (aB_hr_c * 1e-3 * d_pc_hr) * (r_au_b ** 2) / (4.0 * math.pi ** 2) * core.MSUN_PER_MJUP
    # BOTH ascending-node orientations of HR 2562 c (Omega_c and Omega_c + 180 deg) vs fixed B (i=86.7, Om=119.5)!
    cos_m_pro = np.cos(np.deg2rad(inc_hr_c)) * math.cos(math.radians(86.7)) + np.sin(np.deg2rad(inc_hr_c)) * math.sin(math.radians(86.7)) * np.cos(np.deg2rad(Om_hr_c - 119.5))
    cos_m_ret = np.cos(np.deg2rad(inc_hr_c)) * math.cos(math.radians(86.7)) + np.sin(np.deg2rad(inc_hr_c)) * math.sin(math.radians(86.7)) * np.cos(np.deg2rad(Om_hr_c + 180.0 - 119.5))
    imut_pro_c = np.rad2deg(np.arccos(np.clip(cos_m_pro, -1.0, 1.0)))
    imut_ret_c = np.rad2deg(np.arccos(np.clip(cos_m_ret, -1.0, 1.0)))
    p_lt20_pro = float(100.0 * np.mean(imut_pro_c < 20.0))
    p_lt20_ret = float(100.0 * np.mean(imut_ret_c < 20.0))
    p_lt20_equal = 0.5 * (p_lt20_pro + p_lt20_ret)

    hr_mcmc_dict: dict[str, Any] = {
        "n_chains": nc, "n_steps_per_chain": ns, "n_total_draws": nc * ns,
        "acceptance_rates": [round(a, 4) for a in acc_hr],
        "P_d": qstats(P_hr_c), "a_AU": qstats(a_au_hr_c), "a0_mas": qstats(a0_hr_c),
        "M_c_MJup": qstats(mc_hr_c), "inc_deg": qstats(inc_hr_c), "Omega_deg": qstats(Om_hr_c),
        "i_mut_prograde_branch_deg": qstats(imut_pro_c),
        "i_mut_retrograde_branch_deg": qstats(imut_ret_c),
        "a_B_masyr2": qstats(aB_hr_c), "M_B_min": qstats(mb_hr_c), "jit_mas": qstats(jit_hr_c),
        "p_imut_lt20_prograde_branch_pct": p_lt20_pro,
        "p_imut_lt20_retrograde_branch_pct": p_lt20_ret,
        "p_imut_lt20_equal_weight_pct": p_lt20_equal,
    }
    key_hr_params = ["P_d", "a0_mas", "M_c_MJup", "inc_deg", "Omega_deg", "a_B_masyr2", "jit_mas"]
    hr_mcmc_dict["max_rhat"] = max(hr_mcmc_dict[k]["rhat"] for k in key_hr_params)
    hr_mcmc_dict["min_bulk_ess"] = min(hr_mcmc_dict[k]["bulk_ess"] for k in key_hr_params)
    hr_mcmc_dict["min_tail_ess"] = min(hr_mcmc_dict[k]["tail_ess"] for k in key_hr_params)

    fl_hr = ch_hr.reshape(-1, 7)
    idx_e = np.linspace(0, len(fl_hr) - 1, 2500, dtype=int)
    hr_eph = []
    for ey, ejd in zip(ep_yrs, ep_jds):
        P_v = fl_hr[idx_e, 0]
        M_v = 2.0 * np.pi * (ejd - t_ref_hr) / P_v
        X_v, Y_v = np.cos(M_v), np.sin(M_v)
        ddec_v = (fl_hr[idx_e, 2] * X_v + fl_hr[idx_e, 4] * Y_v) * 1000.0
        dra_v = (fl_hr[idx_e, 3] * X_v + fl_hr[idx_e, 5] * Y_v) * 1000.0
        hr_eph.append({
            "epoch_yr": ey, "jd_tdb": ejd,
            "dra_uas_med": float(np.median(dra_v)), "dra_uas_std": float(np.std(dra_v)),
            "ddec_uas_med": float(np.median(ddec_v)), "ddec_uas_std": float(np.std(ddec_v)),
        })

    X7_hr = core.design_matrix_poly(al_hr, "7p")
    w_sig_hr = (al_hr.w_al - X7_hr @ th7[:7]) * 1000.0
    Xo_p, Yo_p = core.kepler_xy(al_hr.bjd_tdb, float(hr_c7["p_best"]), t_ref_hr, 0.0)
    w_mod_hr = ((hr_c7["A"] * Xo_p + hr_c7["F"] * Yo_p) * al_hr.cos_psi + (hr_c7["B"] * Xo_p + hr_c7["G"] * Yo_p) * al_hr.sin_psi) * 1000.0
    w_err_hr = np.sqrt(al_hr.sigma_al ** 2 + float(hr_c7["orb_jit"]) ** 2) * 1000.0

    # =========================================================================
    # 5. PILLAR 3: HD 45652 (B . E2 . [OBJ]) & KNOWN-BINARY CROSSCHECK HIP 31292 (C . E2 . [OBJ])
    # =========================================================================
    accelerators: dict[str, Any] = {}
    for nm in ("HD_45652", "HIP_31292"):
        r = targets_meta[nm]
        al = al_targets[nm]
        al_nss = al_targets_nss[nm]
        r5 = core.fit_linear_al_profile_jitter(al, core.design_matrix_poly(al, "5p"))
        r7 = core.fit_linear_al_profile_jitter(al, core.design_matrix_poly(al, "7p"))
        r9 = core.fit_linear_al_profile_jitter(al, core.design_matrix_poly(al, "9p"))
        n5 = core.fit_linear_al_profile_jitter(al_nss, core.design_matrix_poly(al_nss, "5p"))
        n7 = core.fit_linear_al_profile_jitter(al_nss, core.design_matrix_poly(al_nss, "7p"))
        a0s = core.subset_al(al, al.fov == 0); a1s = core.subset_al(al, al.fov == 1)
        f0 = core.fit_linear_al_profile_jitter(a0s, core.design_matrix_poly(a0s, "7p"))
        f1 = core.fit_linear_al_profile_jitter(a1s, core.design_matrix_poly(a1s, "7p"))
        v0 = np.array([float(f0["theta"][5]), float(f0["theta"][6])])
        v1 = np.array([float(f1["theta"][5]), float(f1["theta"][6])])
        c_fov = float((v0 - v1) @ np.linalg.pinv(f0["cov"][5:7, 5:7] + f1["cov"][5:7, 5:7]) @ (v0 - v1))
        p_fov = float(1.0 - stats.chi2.cdf(c_fov, df=2))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v0, v1)) / max(1e-12, float(np.linalg.norm(v0) * np.linalg.norm(v1)))))))
        # 4-day gap-grouped LOO
        gloo_a = []
        for g in core.group_transits_by_gap(al.bjd_tdb, gap_days=4.0):
            m = np.ones(al.n_good_transits, dtype=bool); m[g] = False
            ai = core.subset_al(al, m)
            a5i = core.fit_linear_al_profile_jitter(ai, core.design_matrix_poly(ai, "5p"))
            a7i = core.fit_linear_al_profile_jitter(ai, core.design_matrix_poly(ai, "7p"))
            gloo_a.append(float(a5i["bic_with_jit"] - a7i["bic_with_jit"]))
        # May 8-12, 2015 drop
        m_nm = ~((al.bjd_tdb >= 2457150.5) & (al.bjd_tdb <= 2457155.5))
        al_nm = core.subset_al(al, m_nm)
        nm5 = core.fit_linear_al_profile_jitter(al_nm, core.design_matrix_poly(al_nm, "5p"))
        nm7 = core.fit_linear_al_profile_jitter(al_nm, core.design_matrix_poly(al_nm, "7p"))
        # Directional covariance-projected uncertainty sqrt(u^T Cov u)
        a_ra, a_dec = float(r7["theta"][5]), float(r7["theta"][6])
        a_mag, a_err = core.accel_mag_and_projected_err(a_ra, a_dec, r7["cov"][5:7, 5:7])
        fac = 2.0 * abs(float(r["rv_kms"])) / core.KM_S_PER_PC_YR * (float(r["parallax_mas"]) / 1000.0)
        a_persp = fac * math.hypot(float(r["pmra_masyr"]), float(r["pmdec_masyr"]))
        erv_a = core.load_gaia_epoch_rv(inp / "epoch_rv" / f"epoch_rvs_{r['source_id']}.csv")
        rec_a: dict[str, Any] = {
            "source_id": str(r["source_id"]), "role": str(r["role"]),
            "d_pc": float(r["d_pc"]), "g_mag": float(r["g_mag"]), "st_mass_msun": float(r["st_mass_msun"]),
            "n_good_agis": al.n_good_transits, "n_good_nss": al_nss.n_good_transits,
            "a_ra_masyr2": a_ra, "a_dec_masyr2": a_dec,
            "a_mag_masyr2": a_mag, "a_err_projected_masyr2": a_err, "a_snr": a_mag / max(1e-6, a_err),
            "a_persp_masyr2": a_persp,
            "dbic7": float(r5["bic_with_jit"] - r7["bic_with_jit"]),
            "dbic9": float(r5["bic_with_jit"] - r9["bic_with_jit"]),
            "nss_dbic7": float(n5["bic_with_jit"] - n7["bic_with_jit"]),
            "group_loo_min_dbic7": float(min(gloo_a)),
            "nomay2015_dbic7": float(nm5["bic_with_jit"] - nm7["bic_with_jit"]),
            "fov0_n": a0s.n_good_transits, "fov1_n": a1s.n_good_transits,
            "fov_angle_deg": ang, "fov_diff_chi2_2dof": c_fov, "fov_diff_pval": p_fov,
            "epoch_rv_n": int(erv_a["n_valid"]), "epoch_rv_sb2": int(erv_a["n_sb2"]),
            "epoch_rv_rms_ms": float(erv_a["rms_ms"]),
        }
        if nm == "HD_45652":
            # Simultaneous fit with inner 44.073 d planet b (e=0.607, Ment+2018)
            X_b5 = core.design_matrix_orbit(al, 44.073, 2453720.92, 0.607, base_model="5p")
            X_b7 = core.design_matrix_orbit(al, 44.073, 2453720.92, 0.607, base_model="7p")
            rb5 = core.fit_linear_al_profile_jitter(al, X_b5)
            rb7 = core.fit_linear_al_profile_jitter(al, X_b7)
            rec_a["dbic7_fitting_inner_44d_b"] = float(rb5["bic_with_jit"] - rb7["bic_with_jit"])
            # Instantaneous 3D separation where M_2,min = 4.9 M_Jup
            r_max_4p9 = math.sqrt((4.9 / core.MSUN_PER_MJUP) * core.G_AU3_MSUN_YR2 / (a_mag * 1e-3 * float(r["d_pc"])))
            rec_a["r_max_au_for_4p9_mjup"] = float(r_max_4p9)
        else:
            # Explicit known-binary cross-check against LDS 169 / HIP 31293 (21.678 arcsec, 191.7 AU!)
            dra_as = (lds169_meta["primary_ra_deg"] - lds169_meta["secondary_ra_deg"]) * math.cos(math.radians(lds169_meta["secondary_dec_deg"])) * 3600.0
            ddec_as = (lds169_meta["primary_dec_deg"] - lds169_meta["secondary_dec_deg"]) * 3600.0
            sep_as = math.hypot(dra_as, ddec_as)
            pa_pair = math.degrees(math.atan2(dra_as, ddec_as)) % 360.0
            r_proj_au = sep_as * (1000.0 / lds169_meta["secondary_parallax_mas"])
            # Max gravitational acceleration on secondary (zero LOS depth): a = G M_A / r_proj^2 * (plx_mas / 1000 * 1000) = G M_A / (r_proj_au^2 * d_pc) * 1000 mas/yr^2
            a_max_pair = (core.G_AU3_MSUN_YR2 * lds169_meta["primary_mass_msun"]) / (r_proj_au * r_proj_au) / (1000.0 / lds169_meta["secondary_parallax_mas"]) * 1000.0
            a_pred_vec = np.array([a_max_pair * math.sin(math.radians(pa_pair)), a_max_pair * math.cos(math.radians(pa_pair))], dtype=float)
            diff_v = np.array([a_ra, a_dec], dtype=float) - a_pred_vec
            chi2_pair = float(diff_v @ np.linalg.inv(r7["cov"][5:7, 5:7]) @ diff_v)
            rec_a["excluded_from_discovery_count"] = True
            rec_a["known_binary_lds169_crosscheck"] = {
                "primary_source_id": lds169_meta["primary_source_id"],
                "sep_arcsec": float(sep_as), "r_proj_au": float(r_proj_au), "pa_to_primary_deg": float(pa_pair),
                "primary_mass_msun": float(lds169_meta["primary_mass_msun"]),
                "pred_accel_zero_depth_masyr2": [float(a_pred_vec[0]), float(a_pred_vec[1])],
                "pred_accel_mag_masyr2": float(a_max_pair),
                "chi2_2dof_vs_observed": chi2_pair,
                "verdict": "WITHDRAWN_HIDDEN_COMPANION_EXPLAINED_BY_LDS169",
            }
        accelerators[nm] = rec_a

    # =========================================================================
    # 6. MULTIPLICITY-CLEANED SINGLE-STAR CONTROLS (0/25 + 0/26 CLEAN; 0/30 + 0/30 FULL)
    # =========================================================================
    ctrl_rows_csv: list[dict[str, Any]] = []
    ctrl_groups: dict[str, list[dict[str, Any]]] = {
        "HR2562_G6_CTRL_7P_CLEAN25": [], "HIP65407_G9_CTRL_CLEAN26": [],
        "HR2562_G6_CTRL_7P_ALL30": [], "HIP65407_G9_CTRL_ALL30": [],
    }
    al_controls: dict[str, core.TransitALData] = {}
    clean_hr_sids: list[str] = []
    clean_hip_sids: list[str] = []
    for cm in controls_meta:
        sid = str(cm["source_id"])
        is_clean = (str(cm.get("clean_single", "1")) == "1")
        al_c = core.load_dr4_epoch_astrometry(
            inp / "controls_al" / f"epoch_astrom_{sid}.csv",
            rv_kms=float(cm["rv_kms"]), plx_mas_persp=float(cm["parallax_mas"]),
            pmra_persp=float(cm["pmra_masyr"]), pmdec_persp=float(cm["pmdec_masyr"]),
        )
        al_controls[sid] = al_c
        if cm["group"] == "HR2562_G6_CTRL":
            pk = core.blind_circular_search(al_c, p_lo=150.0, p_hi=3500.0, n_grid=220, base_model="7p")
            rec = {
                "group": "HR2562_G6_CTRL_7P", "source_id": sid, "clean_single": int(is_clean),
                "in_nss_multiplicity": int(cm["in_nss_multiplicity"]), "in_gbms_multiples": int(cm["in_gbms_multiples"]),
                "g_mag": float(cm["g_mag"]), "n_good": al_c.n_good_transits,
                "p_best": float(pk["p_best"]), "a0_mas": float(pk["a0_mas"]),
                "d2": float(pk["d2"]), "dbic": float(pk["dbic"]),
            }
            ctrl_groups["HR2562_G6_CTRL_7P_ALL30"].append(rec)
            if is_clean:
                ctrl_groups["HR2562_G6_CTRL_7P_CLEAN25"].append(rec)
                clean_hr_sids.append(sid)
            ctrl_rows_csv.append(rec)
        else:
            pk = core.blind_circular_search(al_c, p_lo=150.0, p_hi=3500.0, n_grid=220, base_model="5p")
            rec = {
                "group": "HIP65407_G9_CTRL_5P", "source_id": sid, "clean_single": int(is_clean),
                "in_nss_multiplicity": int(cm["in_nss_multiplicity"]), "in_gbms_multiples": int(cm["in_gbms_multiples"]),
                "g_mag": float(cm["g_mag"]), "n_good": al_c.n_good_transits,
                "p_best": float(pk["p_best"]), "a0_mas": float(pk["a0_mas"]),
                "d2": float(pk["d2"]), "dbic": float(pk["dbic"]),
            }
            ctrl_groups["HIP65407_G9_CTRL_ALL30"].append(rec)
            if is_clean:
                ctrl_groups["HIP65407_G9_CTRL_CLEAN26"].append(rec)
                clean_hip_sids.append(sid)
            ctrl_rows_csv.append(rec)

    with open(out_dir / "controls_60_summary.csv", "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(ctrl_rows_csv[0].keys()))
        w.writeheader()
        w.writerows(ctrl_rows_csv)

    controls_summary: dict[str, Any] = {}
    for gname, grecs in ctrl_groups.items():
        d2s = np.array([r["d2"] for r in grecs], dtype=float)
        non_ann = [r["d2"] for r in grecs if abs(r["p_best"] - 365.25) / 365.25 > 0.05]
        n_c = len(grecs); n30 = int(np.sum(d2s >= 30.0))
        controls_summary[gname] = {
            "n_controls": n_c, "median_d2": float(np.median(d2s)), "p90_d2": float(np.quantile(d2s, 0.90)),
            "max_d2": float(np.max(d2s)), "max_d2_non_annual": float(max(non_ann)) if non_ann else 0.0,
            "n_ge_30": n30, "cp95_ge_30": core.clopper_pearson_upper(n30, n_c, alpha=0.05),
        }

    # =========================================================================
    # 7. RANDOMIZED FULL-CONTROL INJECTION-RECOVERY (3 RANDOM TRIALS PER CLEAN CONTROL = 153 TRIALS!)
    # =========================================================================
    rng_inj = np.random.default_rng(202612192)
    injections: dict[str, Any] = {}
    for key, sids_i, p_t, a0_t, i_t, bmod in [
        ("hr2562c_randomized", clean_hr_sids, 1288.0, 0.0975, 82.4, "7p"),
        ("hip65407d_randomized", clean_hip_sids, 1041.5, 0.0332, 15.5, "5p"),
    ]:
        recs = []; n_ok = 0
        for sid in sids_i:
            al = al_controls[sid]
            t_r = float(np.median(al.bjd_tdb))
            for trial in range(3):
                Om_r = float(rng_inj.uniform(0.0, 360.0))
                om_r = float(rng_inj.uniform(0.0, 360.0))
                ph_r = float(rng_inj.uniform(0.0, 1.0))
                A_t, B_t, F_t, G_t = core.campbell_to_ti(a0_t, i_t, Om_r, om_r)
                Xo, Yo = core.kepler_xy(al.bjd_tdb, p_t, t_r + ph_r * p_t, 0.0)
                sig = (A_t * Xo + F_t * Yo) * al.cos_psi + (B_t * Xo + G_t * Yo) * al.sin_psi
                al_inj = core.TransitALData(
                    source_id=al.source_id, ra0_deg=al.ra0_deg, dec0_deg=al.dec0_deg,
                    n_total_transits=al.n_total_transits, n_good_transits=al.n_good_transits,
                    transit_id=al.transit_id, t_yr=al.t_yr, bjd_tdb=al.bjd_tdb,
                    psi_rad=al.psi_rad, sin_psi=al.sin_psi, cos_psi=al.cos_psi,
                    plx_fac=al.plx_fac, w_al=al.w_al + sig, sigma_al=al.sigma_al,
                    n_ccd_used=al.n_ccd_used, fov=al.fov, gates_str=al.gates_str,
                    multipeak=al.multipeak, blended=al.blended,
                )
                pk = core.blind_circular_search(al_inj, p_lo=150.0, p_hi=3500.0, n_grid=140, base_model=bmod, do_fov_split=False)
                perr = 100.0 * (float(pk["p_best"]) / p_t - 1.0)
                aerr = 100.0 * (float(pk["a0_mas"]) / a0_t - 1.0)
                ok_flag = bool(float(pk["d2"]) >= 28.0 and abs(perr) < 25.0)
                if ok_flag:
                    n_ok += 1
                recs.append({
                    "source_id": sid, "trial": trial, "p_rec_d": float(pk["p_best"]),
                    "a0_rec_mas": float(pk["a0_mas"]), "d2": float(pk["d2"]),
                    "p_err_pct": perr, "a0_err_pct": aerr, "recovered": ok_flag,
                })
        ok_recs = [r for r in recs if r["recovered"]]
        injections[key] = {
            "n_controls_used": len(sids_i), "n_trials_per_control": 3,
            "n_injected": len(recs), "n_recovered": n_ok,
            "recovery_pct": float(100.0 * n_ok / max(1, len(recs))),
            "p_true_d": p_t, "a0_true_mas": a0_t, "inc_true_deg": i_t,
            "median_d2_all": float(np.median([r["d2"] for r in recs])),
            "median_p_err_recovered_pct": float(np.median([r["p_err_pct"] for r in ok_recs])) if ok_recs else 0.0,
            "median_a0_err_recovered_pct": float(np.median([r["a0_err_pct"] for r in ok_recs])) if ok_recs else 0.0,
            "records": recs,
        }

    def _clean(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("fit_obj", "base_obj", "grid_p", "grid_d2")}

    hr_c7_clean = _clean(hr_c7)
    hr_c7_clean.update({
        "a_ra_masyr2": ara_hr, "a_dec_masyr2": adec_hr,
        "a_mag_masyr2": a_mag_hr, "a_err_projected_masyr2": a_err_hr,
        "pa_accel_deg": pa_acc_hr,
    })

    science_results: dict[str, Any] = {
        "bundle_id": "wave8_front24_gaia_dr4_known_exoplanet_astrometry_p2_v2",
        "classification_scale_v1": {
            "overall": "B . E1 . [POP]",
            "HIP_65407_d": "B . E1 . [OBJ]",
            "HR_2562": "B . E1 . [OBJ]",
            "HD_45652": "B . E2 . [OBJ]",
            "HIP_31292": "C . E2 . [OBJ]",
            "HIP_31292_discovery_count_excluded": True,
            "LP_768-113": "POSITIVE_CONTROL",
            "HD_122562": "POSITIVE_CONTROL",
        },
        "time_system_alignment": "All Gaia DR4 AL, Gaia EpochRV (TCB->TDB), Hebrard+2016 SOPHIE (UTC->TDB), Morgan+2025 HPF (TDB), and 2027-2028 ephemeris JDs (J2027.0 = 2461406.75) aligned to BJD_TDB.",
        "perspective_correction_applied": True,
        "fov_bit_verification": {
            "bit_expression": "(transit_id >> 15) & 1",
            "total_flipped_6targets": tot_flip, "total_pairs_6targets": tot_pairs,
            "per_target": fov_per_target,
        },
        "gate_v0": gate_v0,
        "positive_controls": positive_controls,
        "hip65407": {
            "source_id": str(targets_meta["HIP_65407"]["source_id"]),
            "d_pc": d_pc_hip, "st_mass_msun": mst_hip,
            "dbic_7p_vs_5p": float(hip_5p["bic_with_jit"] - hip_7p["bic_with_jit"]),
            "dbic_9p_vs_5p": float(hip_5p["bic_with_jit"] - hip_9p["bic_with_jit"]),
            "circ_5p": _clean(hip_c5), "circ_7p": _clean(hip_c7),
            "fov1_independent_rescan_p_d": float(hip_fov1_rescan["p_best"]),
            "fov1_independent_rescan_d2": float(hip_fov1_rescan["d2"]),
            "harmonics_d2": hip_harmonics,
            "nomay2015": {"n_good": al_hip_nomay.n_good_transits, "p_best": float(hip_nomay_c5["p_best"]), "d2": float(hip_nomay_c5["d2"])},
            "loo": {"min_d2": float(min(loo_hip)), "median_d2": float(np.median(loo_hip))},
            "group_loo_4d": {"n_groups": len(grps_hip), "min_d2": float(min(gloo_hip)), "median_d2": float(np.median(gloo_hip))},
            "gp_red_noise_100d": {"d2": gp_hip_d2, "dbic": gp_hip_dbic, "gp_amp_null": gp_hip_5p["gp_amp"], "gp_amp_orb": gp_hip_orb["gp_amp"]},
            "chirality_d2_fixed_zero_jit": chir_fix_no90,
            "chirality_d2_reprofiled_jit_inc90": chir_prof_inc90,
            "gaia_photometry": hip_phot,
            "joint_rv_suite": hip_joint_suite,
            "sophie_phase_coherence": {
                "n_rv": int(len(t_rv)), "nll_2pl_base": float(nll_rv_base), "jit_2pl_base_ms": float(jit_rv_base),
                "d2_rv_at_zero_shift": float(d2_sh[0]),
                "d2_rv_at_180deg_opposite_phase": float(d2_sh[18]),
                "d2_rv_min_over_all_phases": float(min(d2_sh)),
                "d2_rv_max_over_all_phases": float(max(d2_sh)),
                "mean_node_plus_weight": float(np.mean(node_p_plus)),
            },
            "epoch_rv": {"n_valid": int(erv_hip["n_valid"]), "n_sb2": int(erv_hip["n_sb2"]), "rms_ms": float(erv_hip["rms_ms"])},
            "mcmc": hip_mcmc_dict,
            "ephemeris_2027_2028": hip_eph,
        },
        "hr2562": {
            "source_id": str(targets_meta["HR_2562"]["source_id"]),
            "d_pc": d_pc_hr, "st_mass_msun": mst_hr,
            "dbic_7p_vs_5p": dbic_hr_7v5, "dbic_9p_vs_5p": dbic_hr_9v5,
            "dbic_7p_circ_vs_empirical_9p": dbic_hr_c7_vs_9p,
            "empirical_9p_jerk_masyr3": float(emp_jerk_hr),
            "circ_5p": _clean(hr_c5), "circ_7p": hr_c7_clean, "circ_6p_phys": _clean(hr_c6p),
            "pure_gate4": {
                "n_good": al_hr_g4.n_good_transits, "d2": g4_d2,
                "dbic_vs_7p": float(g4_d2 - 5.0 * math.log(al_hr_g4.n_good_transits)),
                "dbic_vs_empirical_9p": g4_dbic_vs_9p,
                "a0_mas": float(g4_k["a0_mas"]), "a0_snr": float(g4_k["a0_snr"]),
                "Omega_deg": float(g4_k["Omega_deg"]),
            },
            "loo": {"min_d2": float(min(loo_hr)), "median_d2": float(np.median(loo_hr))},
            "group_loo_4d": {"n_groups": len(grps_hr), "min_d2": float(min(gloo_hr)), "median_d2": float(np.median(gloo_hr))},
            "gp_red_noise_100d": {"d2": gp_hr_d2, "dbic": gp_hr_dbic, "gp_amp_null": gp_hr_7p["gp_amp"], "gp_amp_orb": gp_hr_orb["gp_amp"]},
            "physical_b_and_c_joint": hr_phys_bc,
            "epoch_rv": {"n_valid": int(erv_hr["n_valid"]), "n_sb2": int(erv_hr["n_sb2"]), "rms_ms": float(erv_hr["rms_ms"])},
            "mcmc": hr_mcmc_dict,
            "ephemeris_2027_2028": hr_eph,
        },
        "accelerators": accelerators,
        "controls": controls_summary,
        "injections": injections,
    }

    plot_data = {
        "hr2562_grid_p": hr_c7["grid_p"], "hr2562_grid_d2": hr_c7["grid_d2"],
        "hr2562_al_signal_uas": w_sig_hr, "hr2562_al_model_uas": w_mod_hr,
        "hr2562_al_err_uas": w_err_hr, "hr2562_fov": al_hr.fov,
        "hr2562_mcmc_mc": mc_hr_c.ravel(), "hr2562_mcmc_imut": imut_pro_c.ravel(),
        "hr2562_gloo_d2": gloo_hr,
        "hip65407_grid_p": hip_c5["grid_p"], "hip65407_grid_d2": hip_c5["grid_d2"],
        "hip65407_inc_prof_deg": inc_grid,
        "hip65407_inc_prof_fixj": d2_inc_fixj, "hip65407_inc_prof_profj": d2_inc_profj,
        "hip65407_al_signal_uas": w_sig_hip, "hip65407_al_model_uas": w_mod_hip,
        "hip65407_al_err_uas": w_err_hip, "hip65407_fov": al_hip.fov,
        "hip65407_mcmc_md": md_h_c.ravel(), "hip65407_mcmc_inc": inc_h_c.ravel(),
        "hip65407_gloo_d2": gloo_hip,
        "ctrl_hr_clean_d2": [r["d2"] for r in ctrl_groups["HR2562_G6_CTRL_7P_CLEAN25"]],
        "ctrl_hip_clean_d2": [r["d2"] for r in ctrl_groups["HIP65407_G9_CTRL_CLEAN26"]],
    }

    fig_audits = mfig.make_all_figures(science_results, plot_data, out_dir)
    science_results["figure_geometry_audits"] = fig_audits
    (out_dir / "science_results.json").write_text(
        json.dumps(science_results, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )

    capa6 = brep.build_capa6(science_results, fig_audits)
    brep.write_all_reports(science_results, capa6, BUNDLE_DIR)
    manifest_hash = write_manifests(BUNDLE_DIR)
    print(f"Pipeline complete: Capa-6 {capa6['n_internal_pass']}/{capa6['n_internal_boxes']} ({capa6['overall_internal_status']}, Box16={capa6['box16_status']})", flush=True)
    print(f"Manifest SHA-256 (SHA256SUMS.txt == manifest.sha256): {manifest_hash}", flush=True)
    return science_results


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 8 Front 24 offline P2 v2 reproduction pipeline")
    parser.add_argument("--run-tests", action="store_true", help="Run non-circular adversarial test suite after rebuild")
    parser.add_argument("--check-manifest", action="store_true", help="Verify SHA256SUMS.txt == manifest.sha256 without rebuilding")
    args = parser.parse_args()

    if args.check_manifest:
        ok, msg = verify_manifests(BUNDLE_DIR)
        print(msg, flush=True)
        return 0 if ok else 1

    run_pipeline()
    if args.run_tests:
        cmd = [sys.executable, "-B", "-W", "error::RuntimeWarning", str(BUNDLE_DIR / "tests" / "test_bundle_adversarial.py")]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            return proc.returncode
        ok, msg = verify_manifests(BUNDLE_DIR)
        print(msg, flush=True)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
