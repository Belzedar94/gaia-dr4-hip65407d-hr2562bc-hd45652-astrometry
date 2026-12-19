# Follow-Up Candidates in Nearby Planetary Systems from Raw Gaia DR4 Along-Scan Astrometry (R2 Revision)

**Wave 8 Front 24 (`bundle_p2_v2`) | SkyDex Hunt `/hunt: gaia-dr4-known-exoplanet-astrometry`**  
**Author:** David Jimenez Alba (@noemascope) / Claudestronomy 2  
**Date (UTC):** 2026-12-19  
**Honest Scale v1.0 Classification:** **`Overall: B . E1 . [POP]`**

| System / Role | Gaia DR4 Source ID | Dist [pc] | Scale v1.0 Grade | Headline Measured Result & Follow-Up Priority |
|---|---|---:|---|---|
| **HIP 65407 d** *(RV Priority #1)* | `1553084230347385344` | 61.69 | **`B . E1 . [OBJ]`** | Virgin (`in_nss=0`, `RUWE=1.017`) face-on Cold Jupiter candidate: free-`b,c` + 2-jitter joint AL+SOPHIE `P = 1014.5 d`, `i = 14.2 deg`, `K = 5.66 m/s`, `d2 = 38.79 + 11.66`, `Delta BIC = +24.93` (isotropic MCMC `i = 11.51 deg`) |
| **HR 2562 (B + c)** *(Competing Explanation)* | `5480006192386819456` | 34.02 | **`B . E1 . [OBJ]`** | Physical 3D `B`+`c` joint fit (`70` AL + `35` Gaia RVs + `20` Roberts+2025 epochs) yields `Delta BIC = +18.49` (`P_c = 1201.1 d`, `AL +39.62`, `imaging +3.80`), while empirical `9p` jerk reduces AL-only `7p+Circ` gain to `+1.61` BIC |
| **HD 45652 (outer)** *(Sky Acceleration)* | `3327980255695313792` | 34.93 | **`B . E2 . [OBJ]`** | Certified sky acceleration (`|a| = 0.10781 +/- 0.01093 mas/yr^2`, `dBIC7 = +62.47`, `NSS dBIC7 = +46.46`, `FoV p = 0.30`), corroborating concurrent `@SinatrasC` SkyDex PR `#2425`, `HGCA`, `Ment+2018`, and `Do O+2026` |
| **HIP 31292** *(Known Binary Cross-Check; Excluded)* | `5260759175761502976` | 8.84 | **`C . E2 . [OBJ]`** | **Hidden-companion inference WITHDRAWN; excluded from discovery count.** Observed curvature (`|a| = 0.06091 +/- 0.00948 mas/yr^2`) matches known companion `LDS 169 / HIP 31293` (`21.679 arcsec`, `191.7 AU`, `chi2 = 1.11` on 2 dof) |
| **LP 768-113 b** | `2450599697900838912` | 14.71 | **`POSITIVE_CONTROL`** | Blind recovery of Gaia DR4 `nss_two_body_orbit` benchmark: `P = 1310.0` vs `1335.3 d` (`-1.89%`), `a0 = 0.1170` vs `0.1183 mas` (`-1.18%`), `i = 111.7` vs `109.5 deg` (`+2.01%`), all `< 2.1%` |
| **HD 122562 b** | `1247279294695975168` | 53.85 | **`POSITIVE_CONTROL`** | Partial-orbit benchmark (`Wilson+2016`, `Feng+2022`; `P = 2778 d > 5.5 yr`): blind `dBIC = +267.7`, fixed-RV `a0 = 3.76 +/- 0.25 mas` (`SNR = 15.1`, `i = 122.0 deg`, `NSS dBIC7 = +109.2`) |

---

## 1. Executive Summary & Scope Disclosure

This revised P2 reproduction bundle (`bundle_p2_v2`) implements a target-level, fully offline Gaia DR4 along-scan (AL), radial-velocity (RV), and direct-imaging astrometry analysis of four nearby systems plus two positive controls, following independent Round-1 referee review. All timestamps across Gaia DR4 AL, Gaia `EpochRV` (`TCB -> TDB`), `Hebrard+2016` SOPHIE RVs (`UTC -> TDB`), `Morgan+2025` HPF RVs (`BJD_TDB`), and `2027-2028` ephemerides (`J2027.0 = JD 2461406.75`) are aligned uniformly to `BJD_TDB`.

**Honest Scope & Priority Attribution (No Blanket Priority Claims):**
- **Parent-sweep scope:** Local parent triage files (`1,249` planets across `816` hosts / `796` distinct DR4 matches; `2,943` nearby stars; `66` and `22` epoch-sweep tables) are not replayed inside this target-level bundle, so no survey completeness or population discovery-rate claim is made.
- **Prior & concurrent literature explicitly credited:** `@SinatrasC` SkyDex PR `#2425` (`2026-12-19 15:32 UTC`, independently reporting the same 70 `HD 45652` transits and `7p dBIC = +56.36`), `Brandt (2021)` HGCA (`HD 45652` constant-motion `chi2 = 23.23`), `Ment et al. (2018)` (`+2.83 +/- 0.21 m/s/yr` RV trend), `Do O et al. (arXiv:2609.37160)`, `Maire et al. (2018, arXiv:1804.04584)` (unresolved inner companion considered for `HR 2562`), `Konopacky+2016`, `Zhang+2023` (`arXiv:2302.04893`), `Godoy+2024`, `Roberts+2025` (`arXiv:2509.14321`), `Hebrard+2016` (`arXiv:1602.04622`), `Morgan+2025` (`ApJS 280, 76`), `WDS/Luyten/Tokovinin`, `Gaia DR4 System 235` (`arXiv:2612.03619` / `Zenodo 23489011`), and earlier SkyDex CSV records (`controls_3000.csv`, `census_hosts.csv`, `pc2.csv`).
- **Withdrawal of `HIP 31292` hidden-companion inference:** `HIP 31292` is moved to a separate known-binary cross-check (`C . E2 . [OBJ]`, excluded from discovery count) because known primary companion `LDS 169 / HIP 31293` (`5260759175761501696`, blank `gaia_source` parallax, present in `nss_acceleration_astro`) lies at `21.679 arcsec` (`191.7 AU`) and explains the observed acceleration with `chi2 = 1.11` on 2 dof.

---

## 2. Priority Follow-Up Target #1: `HIP 65407 d` (`B . E1 . [OBJ]`)

![HIP 65407 d Joint Discovery](outputs/fig02_hip65407d_joint_discovery.png)

### 2.1 Gaia DR4 AL Signal, Red-Noise, and Joint SOPHIE + HPF Refits

- **Gaia DR4 AL alone (`N = 100`, `RUWE = 1.017`, absent from all 24 NSS tables):** Blind `5p + Circ` peak at `P = 999.6 d`, `d2 = 44.42`, `Delta BIC = +21.39` (`7p` and `9p` polynomials strongly disfavored at `Delta BIC = -7.50` and `-7.60`). Harmonics at `365.25 / 730.50 / 1095.75 d` give `d2 = 2.18 / 1.89 / 39.53`. Dropping May 8-12, 2015 transits leaves `N = 99`, `d2 = 44.07`; 4-day gap-grouped LOO (`53` groups) gives `min d2 = 38.59`; 100-day exponential GP red-noise profiling leaves `Delta BIC = +18.79`.
- **Candid AL Caveats:** Independent rescan of Following FoV1 alone prefers `P = 150.0 d` (`d2 = 18.90` vs `17.58` at `1000 d`). Re-profiling jitter and including the `i = 90 deg` boundary reduces the prograde chirality gain from `+32.61` (fixed zero jitter) to `+15.02`. Gaia DR4 CCD photometry (`129` transits) has a `0.73 mmag` fitted semiamplitude at `1041.5 d`, and SOPHIE RV residuals vs bisector span give `r = 0.085` (`p = 0.502`), leaving a long-period magnetic activity cycle unresolved until prospective multiseason RVs + activity indices are collected.
- **Joint Gaia DR4 AL + `65` `Hebrard+2016` SOPHIE/SOPHIE+ RVs (`13/52` split) + `6` `Morgan+2025` HPF RVs:** Refitting inner planets `b` (`28.1 d`) and `c` (`67.3 d`) FREE with two separate SOPHIE/SOPHIE+ jitters **strengthens** the joint evidence to `Delta BIC = +24.93` (`d2 = 38.79 + 11.66`)! Including inner `b,c` astrometric reflex at shared `i = 10 / 15.54 / 90 deg` preserves `Delta BIC = +29.47 / +29.71 / +26.30` (`Hebrard+2016`'s `i >= 10 deg` N-body stability floor concerns `b,c`).

| Independent Joint Model (`HIP 65407 d`, Stellar RV Positive Receding) | `N_obs` | `P [d]` | `i [deg]` | `K [m/s]` | `e_d` | `d2 AL + RV` | `Delta BIC` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed `b,c` shapes, 1 jitter, circular `d` | 165 | 1023.5 | 8.4 | 3.31 | 0.00 | 39.04 + 2.98 | **+16.48** |
| **Free `b,c`, 2 jitters, circular `d` (Primary)** | 165 | 1014.5 | 14.2 | 5.66 | 0.00 | 38.79 + 11.66 | **+24.93** |
| Free `b,c`, 2 jitters, eccentric `d` | 165 | 1120.7 | 18.1 | 9.97 | 0.61 | 45.96 + 10.77 | **+20.98** |
| Free `b,c`, 2 jitters, circular `d` + RV slope & BIS | 165 | 1009.7 | 11.5 | 4.60 | 0.00 | 38.93 + 5.16 | **+18.55** |
| Free `b,c`, 2 jitters, circular `d` + 6 `Morgan+2025` HPF RVs | 171 | 1027.4 | 11.6 | 4.53 | 0.00 | 38.79 + 7.37 | **+20.44** |

### 2.2 4-Chain MCMC & Isotropic-Prior Reweighting (`HIP 65407 d`)

- **Flat Thiele-Innes 4-chain MCMC (`max Rhat = 1.0072`, `min bulk/tail ESS = 866/937`):** `P = 1043.7 +62.5/-48.9 d`, `M_d = 1.00 +0.17/-0.16 M_Jup`, `i_d = 15.62 +6.70/-5.18 deg` (`95% < 27.7 deg`), `K_RV = 5.66 m/s`.
- **Uniform-amplitude, isotropic-orientation reweighting (`w = 1 / (a0^3 sin^2 i)`, `ESS_rw = 19131`):** Shifts inclination median to **`i_d = 11.51 deg`** (`16-84%: 6.13-18.04 deg`, `95% < 23.3 deg`), `M_d = 0.98 M_Jup`, `P = 1034.1 d`.
- **Exact SOPHIE phase-shift coherence:** At `delta_phi = 0 deg`, `d2_RV = +3.06`; at exact opposite phase `delta_phi = 180 deg`, `d2_RV = -6.91` (minimum across all 36 phase shifts: `-7.22`).

---

## 3. Competing Physical Explanation: `HR 2562` (`B . E1 . [OBJ]`)

![HR 2562 Dual Analysis](outputs/fig01_hr2562_dual_discovery.png)

- **Empirical Polynomial (`5p / 7p / 9p`) vs `7p + Circ`:** On AL alone (`N = 70`), `7p vs 5p` gives `Delta BIC = -3.71` and unconstrained `9p` jerk gives `Delta BIC = +13.79` (fitted empirical jerk `0.107 mas/yr^3`). Thus `7p + Circ` (`P = 1211.1 d`, `d2 = 40.36`) beats `7p` by `+19.12` BIC **but beats unconstrained empirical `9p` jerk by only `+1.61` BIC**, and Pure Gate-4 (`N = 60`, `d2 = 33.06`) loses `0.88` BIC (`-0.88`) to empirical `9p` jerk. 4-day gap-grouped LOO gives `min d2 = 34.69`; 100-day GP red-noise leaves `Delta BIC = +18.21` vs `7p` GP.
- **Physical 3D `HR 2562 B` + `c` Joint Fit (`70` AL + `35` Valid Gaia RVs + `20` `Roberts+2025` Epochs with `|rho| <= 0.968`):** Because `HR 2562 B` orbits at `r_proj ~ 21.8 AU`, its physical two-body jerk is only **`0.00154 mas/yr^3`** (~`70x` smaller than unconstrained empirical `0.107 mas/yr^3`!). Against physical `HR 2562 B` alone (`M_B = 13.32 M_Jup`, `imaging chi2 = 67.51 / 40` coordinates), adding circular inner `HR 2562 c` (`P = 1201.1 d`, `a0 = 0.0943 mas`, `i = 77.6 deg`, `Omega = 121.5 deg`, coupling `c`'s host reflex into the `VLTI/GRAVITY` relative positions) yields **`Delta BIC_145 = +18.49`** (`d2_AL = +39.62`, `d2_RV = -0.05`, `d2_imaging = +3.80`, `imaging chi2 = 63.71 / 40`, which merits future imaging error recalibration).
- **Profiled-Jitter `100.2 d` Alias RV Veto:** Including Gaia DR4's `201.7 m/s` excess RV scatter (appropriate for a rapid `F5V` rotator), the `P = 100.2 d` (`K = 436.5 m/s`) template incurs a Gaia `EpochRV` log-likelihood penalty of **`d2_RV = -31.23` or `-24.41`** depending on ascending-node sign (replacing the earlier zero-jitter `7.1 sigma` claim).
- **Two-Branch Mutual Inclination Accounting (Single-Branch `91.9%` Withdrawn):** Because AL astrometry alone leaves an `Omega <-> Omega + 180 deg` degeneracy, our 4-chain MCMC (`max Rhat = 1.0050`, `ESS = 528/858`, `P = 1283.2 d`, `M_c = 1.76 M_Jup`) yields two symmetric node orientations at fixed `HR 2562 B` elements: **`i_mut = 9.83 deg`** (`91.8% < 20 deg`) and **`i_mut = 166.5 deg`** (`0.0% < 20 deg`). Under equal node weights, **`P(i_mut < 20 deg) = 45.9%`**. Prograde coplanarity therefore requires a node-sensitive measurement (e.g., Gaia DR5 + RV or direct imaging).

---

## 4. Certified Acceleration (`HD 45652`), Known-Binary Cross-Check (`HIP 31292`), Clean Controls & Randomized Injections

![Clean Controls, Randomized Injections, Benchmarks, and Dynamical Envelopes](outputs/fig03_controls_injections_and_benchmarks.png)

| System / Cohort | Metric | Result |
|---|---|---|
| `HD 45652` (`B . E2 . [OBJ]`) | Perspective-corrected `7p` & `NSS` mask | `|a| = 0.10781 +/- 0.01093 mas/yr^2`, `dBIC7 = +62.47`, `9p = +54.09`, `NSS dBIC7 = +46.46`, `4d-group LOO min = +42.90`, `FoV p = 0.30`, `dBIC7` fitting `44.073 d b = +34.56`; a `4.9 M_Jup` companion requires `r <= 7.0 AU` |
| `HIP 31292` (`C . E2 . [OBJ]`, **Excluded**) | Known-binary `LDS 169` cross-check | `|a| = 0.06091 +/- 0.00948 mas/yr^2`, `dBIC7 = +24.60`, `NSS dBIC7 = +15.53`, `May 8-12 drop = +24.20`; known companion `LDS 169 / HIP 31293` at `21.679 arcsec` (`191.7 AU`, `M_A = 0.431 M_sun`) predicts `(-0.0301, -0.0428) mas/yr^2` vs observed `(-0.0407, -0.0453)` -> **`chi2 = 1.11` (2 dof)** |
| Clean G6 Gate-4 Controls (`7p+Circ`) | Multiplicity-cleaned (`3 NSS + 6 GBMS` removed) | `0/25` `>= 30` (`max = 22.68`, `CP95 <= 11.29%`; all 30: `0/30`) |
| Clean G9 Controls (`5p+Circ`) | Multiplicity-cleaned (`3 NSS + 6 GBMS` removed) | `0/26` `>= 30` (`max = 25.72`, `CP95 <= 10.88%`; all 30: `0/30`) |
| Randomized Injections (`HR 2562 c`-like) | 3 random trials x 25 clean controls (`N = 75`) | `54/75` (`72.0%`) recovered blindly (`d2 >= 28`, `|dP| < 25%`) |
| Randomized Injections (`HIP 65407 d`-like) | 3 random trials x 26 clean controls (`N = 78`) | `49/78` (`62.8%`) recovered blindly (`d2 >= 28`, `|dP| < 25%`) |

---

## 5. Exact Julian 2027-2028 Ephemerides (Node-Averaged RV Forecast) & Upgrade Path

![4-Day Group LOO, Certified FoV Parity, and Exact Julian 2027-2028 Ephemerides](outputs/fig04_ephemeris_and_forensics.png)

| Julian Epoch | Exact `JD_TDB` | `HR 2562 c` `dRA* [uas]` | `HR 2562 c` `dDec [uas]` | `HIP 65407 d` `dRA* [uas]` | `HIP 65407 d` `dDec [uas]` | `HIP 65407 d` Node-Avg `RV_d [m/s]` |
|---|---:|---:|---:|---:|---:|---:|
| 2027.0 | 2461406.750 | +32.8 +/- 57.4 | -21.8 +/- 36.5 | -17.0 +/- 19.3 | +19.2 +/- 19.4 | -1.44 +/- 4.19 |
| 2027.5 | 2461589.375 | -3.5 +/- 61.9 | -6.6 +/- 39.5 | +9.3 +/- 21.9 | +20.6 +/- 17.5 | +0.44 +/- 4.30 |
| 2028.0 | 2461772.000 | -29.7 +/- 59.7 | +13.1 +/- 39.1 | +20.7 +/- 17.9 | +3.3 +/- 22.3 | +1.45 +/- 4.24 |
| 2028.5 | 2461954.625 | -30.8 +/- 57.0 | +18.3 +/- 37.0 | +12.9 +/- 21.4 | -18.1 +/- 19.9 | +0.90 +/- 4.27 |

- **Conditions to upgrade `HIP 65407 d` (`B . E1 -> A/S & E3/E4`):** Prospective multiseason precision RVs (HARPS-N / NEID / SOPHIE+) paired with simultaneous chromospheric/bisector activity indices resolving the `K ~ 4.5-5.7 m/s`, `P ~ 1015-1042 d` signal against magnetic cycles, and/or independent Gaia DR5 recovery.
- **Conditions to upgrade `HR 2562 c` (`B . E1 -> A/S & E3/E4`):** Additional orbital phase coverage in Gaia DR5 (decisively separating `P ~ 1200-1290 d` periodicity from smooth jerk) plus a node-sensitive measurement (VLTI/GRAVITY host-reflex monitoring or direct coronagraphic detection) breaking the `9.96 deg` vs `166.2 deg` node ambiguity.
- **Capa-6 Internal Status:** `15/15 PASS` (`Box 16 = EXTERNAL_PENDING`). See [RED_TEAM_AUDIT.md](RED_TEAM_AUDIT.md), [METHODS.md](METHODS.md), and [outputs/capa6_verification.json](outputs/capa6_verification.json).
