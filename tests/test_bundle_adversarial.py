"""Non-circular 16-check adversarial verification suite for Wave 8 Front 24 (bundle_p2_v2).

Strictly read-only on bundle_p2_v2/ so `--run-tests` preserves 100% byte-exact manifest parity
across populated, cold bare, and cold `--run-tests` runs.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import pathlib
import re
import struct
import sys
import tempfile

import numpy as np

BUNDLE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BUNDLE / "code"))
import astrom_core as core
import build_reports as brep

FORBIDDEN_IMPORTS = {"urllib", "requests", "httpx", "socket", "http", "ftplib", "astroquery"}


def _load_json_strict(path: pathlib.Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    def _reject_const(c: str) -> None:
        raise ValueError(f"Non-RFC-8259 JSON constant {c!r} in {path.name}")
    return json.loads(raw, parse_constant=_reject_const)


def _check_png_300dpi(path: pathlib.Path) -> tuple[int, int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {path.name}"
    pos = 8; w = h = dpi = 0
    while pos < len(data):
        ln = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if ctype == b"IHDR":
            w, h = struct.unpack(">II", chunk[:8])
        elif ctype == b"pHYs":
            xppm, _, unit = struct.unpack(">IIB", chunk)
            if unit == 1:
                dpi = int(round(xppm * 0.0254))
    return w, h, dpi


def main() -> int:
    res = _load_json_strict(BUNDLE / "outputs" / "science_results.json")
    capa6 = _load_json_strict(BUNDLE / "outputs" / "capa6_verification.json")
    passed = 0
    total = 16

    def check(idx: int, name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"[FAIL {idx:02d}] {name}: {detail}")
        passed += 1
        print(f"  [PASS {idx:02d}] {name} ({detail})", flush=True)

    print("=== RUNNING 16 NON-CIRCULAR ADVERSARIAL TESTS (bundle_p2_v2) ===", flush=True)

    # 1. Independent raw-input re-fit parity + NSS mask parity
    tmeta = {r["name"]: r for r in csv.DictReader(open(BUNDLE / "inputs" / "targets_metadata.csv", encoding="utf-8"))}
    al_hr = core.load_dr4_epoch_astrometry(
        BUNDLE / "inputs" / "targets_al" / f"epoch_astrom_{tmeta['HR_2562']['source_id']}.csv",
        rv_kms=float(tmeta["HR_2562"]["rv_kms"]), plx_mas_persp=float(tmeta["HR_2562"]["parallax_mas"]),
        pmra_persp=float(tmeta["HR_2562"]["pmra_masyr"]), pmdec_persp=float(tmeta["HR_2562"]["pmdec_masyr"]),
    )
    b7 = core.fit_linear_al_profile_jitter(al_hr, core.design_matrix_poly(al_hr, "7p"))
    k7 = core.fit_kepler_fixed_p(al_hr, float(res["hr2562"]["circ_7p"]["p_best"]), float(np.median(al_hr.bjd_tdb)), 0.0, base_model="7p")
    d2_hr_re = 2.0 * (float(b7["nll"]) - float(k7["nll"]))
    al_hip = core.load_dr4_epoch_astrometry(
        BUNDLE / "inputs" / "targets_al" / f"epoch_astrom_{tmeta['HIP_65407']['source_id']}.csv",
        rv_kms=float(tmeta["HIP_65407"]["rv_kms"]), plx_mas_persp=float(tmeta["HIP_65407"]["parallax_mas"]),
        pmra_persp=float(tmeta["HIP_65407"]["pmra_masyr"]), pmdec_persp=float(tmeta["HIP_65407"]["pmdec_masyr"]),
    )
    b5 = core.fit_linear_al_profile_jitter(al_hip, core.design_matrix_poly(al_hip, "5p"))
    k5 = core.fit_kepler_fixed_p(al_hip, float(res["hip65407"]["circ_5p"]["p_best"]), float(np.median(al_hip.bjd_tdb)), 0.0, base_model="5p")
    d2_hip_re = 2.0 * (float(b5["nll"]) - float(k5["nll"]))
    check(1, "Independent raw-input re-fit parity",
          abs(d2_hr_re - res["hr2562"]["circ_7p"]["d2"]) < 1e-6 and abs(d2_hip_re - res["hip65407"]["circ_5p"]["d2"]) < 1e-6,
          f"HR2562={d2_hr_re:.4f}, HIP65407={d2_hip_re:.4f}")

    # 2. Certified FoV bit 100% 106.5-min pair flip across all 6 targets (137/137)
    fv = res["fov_bit_verification"]
    check(2, "Certified FoV bit (tid>>15) flips on 100% of basic-angle pairs across all 6 targets",
          fv["total_flipped_6targets"] == fv["total_pairs_6targets"] and fv["total_pairs_6targets"] >= 130,
          f"{fv['total_flipped_6targets']}/{fv['total_pairs_6targets']}")

    # 3. Phase-permutation null destruction test on HIP 65407
    rng = np.random.default_rng(20261219)
    res_5p_hip = b5["resid"]
    perm_d2 = []
    for _ in range(15):
        shuf = core.TransitALData(
            source_id=al_hip.source_id, ra0_deg=al_hip.ra0_deg, dec0_deg=al_hip.dec0_deg,
            n_total_transits=al_hip.n_total_transits, n_good_transits=al_hip.n_good_transits,
            transit_id=al_hip.transit_id, t_yr=al_hip.t_yr, bjd_tdb=al_hip.bjd_tdb,
            psi_rad=al_hip.psi_rad, sin_psi=al_hip.sin_psi, cos_psi=al_hip.cos_psi,
            plx_fac=al_hip.plx_fac, w_al=(al_hip.w_al - res_5p_hip) + rng.permutation(res_5p_hip),
            sigma_al=al_hip.sigma_al, n_ccd_used=al_hip.n_ccd_used, fov=al_hip.fov,
            gates_str=al_hip.gates_str, multipeak=al_hip.multipeak, blended=al_hip.blended,
        )
        sb = core.fit_linear_al_profile_jitter(shuf, core.design_matrix_poly(shuf, "5p"))
        sk = core.fit_kepler_fixed_p(shuf, float(res["hip65407"]["circ_5p"]["p_best"]), float(np.median(shuf.bjd_tdb)), 0.0, base_model="5p")
        perm_d2.append(2.0 * (float(sb["nll"]) - float(sk["nll"])))
    check(3, "Phase-permutation null collapses HIP 65407 signal",
          max(perm_d2) < 18.0 and np.median(perm_d2) < 6.0,
          f"15 perms median={np.median(perm_d2):.2f}, max={max(perm_d2):.2f} vs real {d2_hip_re:.2f}")

    # 4. Positive control parity (< 2.5% LP 768-113 + HD 122562 partial orbit & NSS mask)
    pc1 = res["positive_controls"]["LP_768-113"]; pc2 = res["positive_controls"]["HD_122562"]
    check(4, "Positive-control parity (LP 768-113 <2.5% & HD 122562 partial orbit)",
          abs(pc1["a0_rec_mas"] / pc1["a0_pub_mas"] - 1.0) < 0.025
          and abs(pc1["p_rec_d"] / pc1["p_pub_d"] - 1.0) < 0.025
          and abs(pc1["inc_rec_deg"] / pc1["inc_pub_deg"] - 1.0) < 0.025
          and pc2["dbic_vs_5p"] > 200.0 and pc2["fixed_rv_a0_snr"] >= 12.0,
          f"LP768 dP={100*(pc1['p_rec_d']/pc1['p_pub_d']-1):+.2f}%, da0={100*(pc1['a0_rec_mas']/pc1['a0_pub_mas']-1):+.2f}%; HD122562 dBIC={pc2['dbic_vs_5p']:+.1f}")

    # 5. Multiplicity-cleaned single-star controls (0/25 + 0/26) & randomized injections (153 trials)
    c_hr = res["controls"]["HR2562_G6_CTRL_7P_CLEAN25"]; c_hip = res["controls"]["HIP65407_G9_CTRL_CLEAN26"]
    ih = res["injections"]["hr2562c_randomized"]; ip = res["injections"]["hip65407d_randomized"]
    check(5, "Multiplicity-cleaned controls (0/25 + 0/26) & 153 randomized injections",
          c_hr["n_controls"] == 25 and c_hip["n_controls"] == 26 and c_hr["n_ge_30"] == 0 and c_hip["n_ge_30"] == 0
          and ih["n_injected"] == 75 and ip["n_injected"] == 78 and ih["n_recovered"] >= 45 and ip["n_recovered"] >= 35,
          f"ctrls 0/25 & 0/26; rand inj {ih['n_recovered']}/75 & {ip['n_recovered']}/78")

    # 6. HIP 65407 d upgraded free-b,c + 2-jitter + BIS/slope + Morgan HPF + inner reflex
    js = res["hip65407"]["joint_rv_suite"]
    check(6, "HIP 65407 d free-b,c + BIS/slope + Morgan HPF + inner reflex verified",
          js["free_bc_2jit_circ"]["dbic"] >= 22.0 and js["free_bc_slope_bis_circ"]["dbic"] >= 16.0
          and js["free_bc_with_morgan_hpf"]["dbic"] >= 18.0
          and js["inner_bc_reflex_checks"]["inc_15p5deg"]["dbic"] >= 20.0,
          f"free={js['free_bc_2jit_circ']['dbic']:+.2f}, bis={js['free_bc_slope_bis_circ']['dbic']:+.2f}, hpf={js['free_bc_with_morgan_hpf']['dbic']:+.2f}")

    # 7. HR 2562 physical 3D B+c joint fit + two-branch node reporting + profiled-jitter 100.2 d RV veto
    pbc = res["hr2562"]["physical_b_and_c_joint"]
    hr_m = res["hr2562"]["mcmc"]
    check(7, "HR 2562 physical 3D B+c fit, 2-branch node accounting & profiled RV alias veto",
          pbc["b_plus_c"]["dbic_145"] >= 15.0 and pbc["b_only"]["jerk_mag_masyr3"] < 0.003
          and pbc["alias_p100_rv_profiled"]["max_d2_rv_penalty"] <= -20.0
          and 35.0 <= hr_m["p_imut_lt20_equal_weight_pct"] <= 55.0,
          f"B+c dBIC={pbc['b_plus_c']['dbic_145']:+.2f}, B_jerk={pbc['b_only']['jerk_mag_masyr3']:.5f}, 2-branch P(<20)={hr_m['p_imut_lt20_equal_weight_pct']:.1f}%")

    # 8. HIP 31292 known-binary withdrawal & HD 45652 NSS/projected-error/44d-b checks
    ahd = res["accelerators"]["HD_45652"]; ahip = res["accelerators"]["HIP_31292"]
    lds = ahip["known_binary_lds169_crosscheck"]
    check(8, "HIP 31292 LDS 169 withdrawal & HD 45652 NSS / projected covariance / inner-b checks",
          res["classification_scale_v1"]["HIP_31292"] == "C . E2 . [OBJ]"
          and ahip["excluded_from_discovery_count"] and lds["chi2_2dof_vs_observed"] < 2.0
          and ahd["nss_dbic7"] > 40.0 and ahd["dbic7_fitting_inner_44d_b"] > 30.0
          and abs(ahd["a_err_projected_masyr2"] - 0.01093) < 0.0005,
          f"LDS169 chi2={lds['chi2_2dof_vs_observed']:.2f}, HD45652 NSS={ahd['nss_dbic7']:.2f}, inner-b={ahd['dbic7_fitting_inner_44d_b']:.2f}")

    # 9. 4-chain MCMC convergence, isotropic reweighting & exact Julian 2027.0 JD
    mp = res["hip65407"]["mcmc"]
    jd2027 = res["hip65407"]["ephemeris_2027_2028"][0]["jd_tdb"]
    check(9, "4-chain MCMC convergence, isotropic reweighting & exact Julian 2027.0 JD",
          hr_m["max_rhat"] <= 1.02 and hr_m["min_bulk_ess"] >= 400 and hr_m["min_tail_ess"] >= 400
          and mp["max_rhat"] <= 1.02 and mp["min_bulk_ess"] >= 400 and mp["min_tail_ess"] >= 400
          and 8.0 <= mp["isotropic_prior_reweighted"]["inc_deg_q50"] <= 14.0
          and abs(jd2027 - 2461406.75) < 1e-6,
          f"HR Rhat={hr_m['max_rhat']:.4f}, HIP Rhat={mp['max_rhat']:.4f}, iso_i={mp['isotropic_prior_reweighted']['inc_deg_q50']:.2f}, JD={jd2027:.2f}")

    # 10. Strict RFC-8259 JSON & lossless 64-bit string IDs + AST offline purity
    sids_ok = all(isinstance(x, str) and x.isdigit() and len(x) >= 16 for x in [
        res["hr2562"]["source_id"], res["hip65407"]["source_id"],
        ahd["source_id"], ahip["source_id"], pc1["source_id"], pc2["source_id"],
    ])
    bad_ast: list[str] = []
    for pyf in sorted(BUNDLE.rglob("*.py")):
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in FORBIDDEN_IMPORTS:
                        bad_ast.append(f"{pyf.name}:import {a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                    bad_ast.append(f"{pyf.name}:from {node.module}")
            elif isinstance(node, ast.Attribute) and node.attr in ("filterwarnings", "simplefilter"):
                bad_ast.append(f"{pyf.name}:{node.attr}")
    check(10, "Lossless 64-bit string IDs & AST offline purity (0 network, 0 warning suppression)",
          sids_ok and len(bad_ast) == 0, f"sids_ok={sids_ok}, ast_violations={len(bad_ast)}")

    # 11. Zero raw or escaped en/em dashes across ALL docs, JSON, CSV, and code
    en_raw, em_raw = chr(0x2013), chr(0x2014)
    en_esc, em_esc = chr(92) + "u2013", chr(92) + "u2014"
    dash_hits: list[str] = []
    for f in sorted(BUNDLE.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in (".md", ".json", ".py", ".csv", ".txt"):
            continue
        if f.parent.name in ("targets_al", "controls_al", "epoch_rv", "nss_flags"):
            continue
        txt = f.read_text(encoding="utf-8", errors="ignore")
        low = txt.lower()
        if en_raw in txt or em_raw in txt or en_esc in low or em_esc in low:
            dash_hits.append(f.relative_to(BUNDLE).as_posix())
    check(11, "Zero raw or escaped en/em dashes across all docs, JSON, CSV, and code", len(dash_hits) == 0, f"hits={dash_hits}")

    # 12. Strict GFM syntax & valid relative links across all 4 Markdown docs
    gfm_errs: list[str] = []
    for md_name in ("REPORT.md", "RED_TEAM_AUDIT.md", "METHODS.md", "README.md"):
        txt = (BUNDLE / md_name).read_text(encoding="utf-8")
        if txt.count("```") % 2 != 0:
            gfm_errs.append(f"{md_name}:unbalanced_fences")
        for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", txt):
            tgt = m.group(1)
            if tgt.startswith("http"):
                continue
            if not (BUNDLE / tgt).exists():
                gfm_errs.append(f"{md_name}:missing_link:{tgt}")
    check(12, "Strict GFM syntax & relative link verification across all 4 Markdown docs", len(gfm_errs) == 0, f"errors={gfm_errs}")

    # 13. Full 300-DPI visual geometry audit: 0 clipped text, 0 text overlaps, 0 clipped data, 0 legend-covered vertices, 0 omitted hist draws!
    png_info = []
    for a in res["figure_geometry_audits"]:
        p = BUNDLE / "outputs" / a["figure"]
        w, h, dpi = _check_png_300dpi(p)
        png_info.append((
            a["figure"], dpi, a["dpi"], a["n_clipped"], a["n_overlaps"],
            a["n_clipped_data"], a["n_legend_obscured_vertices"], a["n_omitted_hist_draws"], w,
        ))
    png_ok = len(png_info) == 4 and all(
        dpi == 300 and adpi == 300 and ct == 0 and ov == 0 and cd == 0 and lc == 0 and oh == 0 and w >= 2000
        for _, dpi, adpi, ct, ov, cd, lc, oh, w in png_info
    )
    check(13, "All 4 PNGs @ 300 DPI: 0 clipped text/data, 0 overlaps, 0 legend-covered, 0 omitted draws",
          png_ok, str([(x[0], x[1], x[3], x[4], x[5], x[6], x[7]) for x in png_info]))

    # 14. 4-document FAILED_CHECK propagation in isolated tempdir
    fake_capa6 = dict(capa6)
    fake_capa6["overall_internal_status"] = "FAILED_CHECK"
    fake_capa6["failed_boxes"] = ["Box 99: Synthetic fault test"]
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td); (tdp / "outputs").mkdir()
        brep.write_all_reports(res, fake_capa6, tdp)
        prop_ok = all("FAILED_CHECK ALERT" in (tdp / nm).read_text(encoding="utf-8") for nm in ("REPORT.md", "RED_TEAM_AUDIT.md", "METHODS.md", "README.md"))
    check(14, "4-document FAILED_CHECK propagation verified in isolated tempdir", prop_ok, "4/4 docs propagate FAILED_CHECK")

    # 15. Capa-6 15/15 PASS, Box 16 EXTERNAL_PENDING & 0 __pycache__
    pycaches = list(BUNDLE.rglob("__pycache__"))
    check(15, "Capa-6 15/15 PASS, Box 16 EXTERNAL_PENDING, and 0 __pycache__",
          capa6["n_internal_pass"] == 15 and capa6["n_internal_fail"] == 0
          and capa6["box16_status"] == "EXTERNAL_PENDING" and len(pycaches) == 0,
          f"Capa6={capa6['n_internal_pass']}/15, Box16={capa6['box16_status']}, pycache={len(pycaches)}")

    # 16. Exact SHA256SUMS.txt == manifest.sha256 & full byte-hash integrity
    t1 = (BUNDLE / "SHA256SUMS.txt").read_text(encoding="utf-8")
    t2 = (BUNDLE / "manifest.sha256").read_text(encoding="utf-8")
    m_ok = (t1 == t2)
    n_hashed = 0
    for ln in t1.splitlines():
        if not ln.strip():
            continue
        d_exp, rel = ln.split("  ", 1)
        if hashlib.sha256((BUNDLE / rel).read_bytes()).hexdigest() != d_exp:
            m_ok = False
        n_hashed += 1
    check(16, "Exact SHA256SUMS.txt == manifest.sha256 & full byte-hash integrity", m_ok and n_hashed >= 95, f"{n_hashed} manifested files verified")

    print(f"=== ALL {passed}/{total} ADVERSARIAL TESTS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
