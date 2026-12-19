# Red-Team Forensic Audit & Capa-6 Checklist (Wave 8 Front 24 -- R2)

**Overall Internal Capa-6 Verdict:** **`PASS` (`15/15 PASS`, `Box 16 = EXTERNAL_PENDING`)**  
**Honest Scale v1.0 Grades:** **`Overall: B . E1 . [POP]`** | **`HIP 65407 d: B . E1 . [OBJ]`** | **`HR 2562: B . E1 . [OBJ]`** | **`HD 45652: B . E2 . [OBJ]`** | **`HIP 31292: C . E2 . [OBJ]`** *(known-binary cross-check, excluded from discovery count)*.

## 1. Specific R1 Referee Findings Resolved & Remaining Candid Uncertainties

1. **Withdrawal of `HIP 31292` Hidden-Companion Claim (`C . E2 . [OBJ]`):**
   - *R1 Defect:* A `gaia_source`-only parallax filter missed primary companion `LDS 169 / HIP 31293` (`5260759175761501696`, blank `gaia_source` parallax, present in `nss_acceleration_astro`), placing it falsely beyond `180 arcsec`.
   - *R2 Resolution:* Exact separation is `21.679 arcsec` (`191.7 AU`, `PA = 215.1 deg`, `M_A = 0.431 M_sun`), predicting maximum sky acceleration `(-0.0301, -0.0428) mas/yr^2` vs observed `(-0.0407, -0.0453)`, `chi2 = 1.11` on 2 dof. Hidden-companion inference is withdrawn and `HIP 31292` is excluded from the discovery count (crediting WDS, Luyten, Tokovinin, and `arXiv:2612.03619` System 235).
2. **Concurrent Priority & Attribution (`HD 45652`, `HR 2562`, `HIP 65407`):**
   - Explicitly credited `@SinatrasC` SkyDex PR `#2425` (`2026-12-19 15:32 UTC`, same 70 `HD 45652` transits, `7p dBIC = +56.36`), `HGCA` (`chi2 = 23.23`), `Ment+2018` (`+2.83 +/- 0.21 m/s/yr`), `Do O+2026` (`arXiv:2609.37160`), `Maire+2018` (`arXiv:1804.04584`), `Roberts+2025`, `Hebrard+2016`, `Morgan+2025`, and prior SkyDex CSVs; removed all blanket priority claims.
3. **`HR 2562` Empirical `9p` Jerk vs Physical 3D `B+c` & Two-Branch Node Degeneracy:**
   - *Candid Disclosure:* On AL alone, unconstrained `9p` jerk (`0.107 mas/yr^3`) leaves `7p+Circ` only `+1.61` BIC ahead (and Pure Gate-4 `-0.88` BIC behind `9p`). However, fitting `HR 2562 B`'s actual 3D two-body orbit (`70` AL + `35` valid Gaia RVs + full `20`-epoch `Roberts+2025` table preserving `|rho| <= 0.968`) restricts `B`'s physical jerk to `0.00154 mas/yr^3` and yields `Delta BIC_145 = +18.49` (`AL +39.62`, `imaging +3.80`, `chi2_im = 63.71 / 40`). Both node branches (`9.83 deg` & `166.5 deg`, equal-weight `P(<20 deg) = 45.9%`) are reported honestly, keeping `HR 2562` at `B . E1 . [OBJ]`.
4. **`HIP 65407 d` Free-`b,c` Upgrade, Magnetic-Cycle Caveat & Node-Averaged Ephemerides:**
   - Refitting `b,c` free with 2 jitters raises `Delta BIC` to `+24.93` (`+18.55` with slope+BIS; `+20.44` with 6 Morgan HPF RVs; preserved with inner `b,c` reflex at `10 / 15.54 / 90 deg`). Remaining unresolved caveats kept explicit: Following-FoV independent rescan (`150.0 d`), re-profiled chirality (`+15.02` including `i = 90 deg`), isotropic prior shift (`i = 11.51 deg`), `129`-transit Gaia photometry (`0.73 mmag` at `1041.5 d`), and `r(RV, BIS) = 0.085` leaving a long-term activity cycle open (`B . E1 . [OBJ]`).
5. **Controls, Randomized Injections, Time Systems, NSS Masks & Geometry Audit:**
   - Removed `3` `nss_multiplicity` + `6` `gbms_multiples` controls (`0/25` G6 + `0/26` G9 clean); ran `153` randomized full-control injections (`54/75` and `49/78`); fixed `HD 45652` & `HD 122562` DR4 PMs; aligned all timestamps to `BJD_TDB`; froze official `EPOCH_FLAGS_NSS` masks; projected acceleration uncertainties onto the acceleration direction; and enforced programmatic 0-clipped-data / 0-legend-covered-vertices / 0-omitted-histogram-draws assertions across all 4 300-DPI PNGs.

## 2. Complete 16-Box Capa-6 Verification Table

| Box | Forensic Check | Status | Quantitative Receipt |
|---:|---|---|---|
| 1 | Honest archival provenance & credits (zero blanket priority claims) | **`PASS`** | SinatrasC PR #2425, HGCA, Ment+18, Do O+26, Maire+18, Roberts+25, Hebrard+16, Morgan+25, LDS 169/Sys 235 & prior SkyDex CSVs explicitly credited |
| 2 | Certified Gaia DR4 FoV bit ((transit_id >> 15) & 1) 100% 106.5-min pair flip | **`PASS`** | 137/137 consecutive basic-angle pairs flipped across all 6 targets |
| 3 | Positive-control parity (LP 768-113 b blind <2.1% & HD 122562 b partial orbit) | **`PASS`** | LP 768-113: dP=-1.89%, da0=-1.18%, di=+2.01%; HD 122562: dBIC=+267.7, fixed-RV SNR=15.1 |
| 4 | Time-system alignment (TDB), perspective correction, NSS masks & projected accel errors | **`PASS`** | All AL/RV/SOPHIE/HPF aligned to BJD_TDB; HD 45652 |a|=0.10781+/-0.01093 (NSS dBIC7=46.46); HIP 31292 NSS dBIC7=15.53 |
| 5 | Multiplicity-cleaned empirical single-star controls (0/25 G6 + 0/26 G9 >= 30) | **`PASS`** | Removed 3 NSS + 6 GBMS multiplicity matches -> 0/25 G6 (max=22.68, CP95<=11.29%) & 0/26 G9 (max=25.72, CP95<=10.88%) |
| 6 | Randomized full-control injection-recovery (153 trials across all 51 clean controls) | **`PASS`** | 3 random phase/orientation trials per clean control: HR 2562 c-like 54/75 (72.0%); HIP 65407 d-like 49/78 (62.8%) |
| 7 | HIP 65407 d free-b,c + 2-jitter + BIS/slope + Morgan HPF + inner-reflex joint verification | **`PASS`** | Free b,c + 2jit dBIC=+24.93 (P=1014.5 d, i=14.2 deg); +slope/BIS=+18.55; +6 HPF=+20.44 |
| 8 | HR 2562 physical 3D B+c joint fit (70 AL + 35 RVs + 20 Roberts+25) vs empirical 9p jerk | **`PASS`** | Physical B-only jerk=0.00154 vs empirical 0.107 mas/yr^3; physical B+c dBIC=+18.49 (AL +39.62, img +3.80); vs empirical 9p=+1.61; 100.2 d RV penalty=-31.2/-24.4 |
| 9 | HIP 31292 known-binary LDS 169 cross-check (hidden-companion claim withdrawn) | **`PASS`** | LDS 169 / HIP 31293 at 21.679 arcsec (191.7 AU) matches observed accel with chi2=1.11 (2 dof); excluded from discovery count |
| 10 | 4-day gap-grouped LOO, May 8-12 drop, FoV parity & 100-day GP red-noise checks | **`PASS`** | 4d-group LOO min: HIP=38.59, HR=34.69; May 8-12 drop HIP=44.07; 100d GP dBIC: HIP=+18.79, HR=+18.21 |
| 11 | 4-chain MCMC convergence, isotropic prior reweighting & two-branch node accounting | **`PASS`** | HR Rhat=1.0050 ESS=(528,858), 2-branch P(<20)=45.9%; HIP Rhat=1.0072 ESS=(866,937), iso i=11.51 deg |
| 12 | Exact Julian 2027-2028 ephemerides with node-averaged HIP 65407 d RV forecast | **`PASS`** | J2027.0 = JD 2461406.75; HIP 65407 d node-averaged RV(2027.0) = -1.44 +/- 4.19 m/s |
| 13 | 300-DPI visual geometry audit (0 clipped text/data, 0 overlaps, 0 legend-covered vertices, 0 omitted draws) | **`PASS`** | 4 figs @ 300 DPI: clipped_text=0, overlaps=0, clipped_data=0, legend_covered=0, omitted_hist_draws=0 |
| 14 | Strict RFC-8259 JSON, lossless 64-bit string IDs, zero network & zero warning suppression | **`PASS`** | Pure stdlib + numpy + scipy + matplotlib offline pipeline; 0 NaN/Inf; all source_id stored as str |
| 15 | Honest Discovery Classification Scale v1.0 grading & candid unresolved-alternative disclosure | **`PASS`** | Overall B . E1 . [POP]; HIP 65407 d & HR 2562 at B . E1 . [OBJ]; HD 45652 at B . E2 . [OBJ]; HIP 31292 at C . E2 . [OBJ] (excluded) |
| 16 | External prospective 2027-2028 RV+activity / Gaia DR5 / VLTI-GRAVITY confirmation (E3/E4) | **`EXTERNAL_PENDING`** | Awaiting external prospective multiseason RVs + activity indices (HIP 65407 d) and DR5/GRAVITY (HR 2562 c) |
