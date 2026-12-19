# Methods & Statistical Formalism (Wave 8 Front 24 -- R2)

## 1. Gaia DR4 AGIS & Official NSS Transit Reduction and BJD_TDB Alignment

Raw ESA Gaia DR4 `EPOCH_ASTROMETRY` tables are parsed directly from `inputs/` (`code/astrom_core.py`) under BOTH `used_by_agis_al` (minimum 3 good AF CCDs) and official `EPOCH_FLAGS_NSS` (`al_used == true` + `al_ccd_used`) masks. Preceding vs following FoV is assigned via `(transit_id >> 15) & 1`, verified on `137/137` (`100%`) consecutive 106.5-minute basic-angle pairs across all 6 targets. All timestamps are aligned uniformly to `BJD_TDB`: Gaia DR4 AL and `EpochRV` via IAU 2006 `L_B` (`TCB -> TDB`), `Hebrard+2016` SOPHIE RVs via exact leap-second `UTC -> TDB`, `Morgan+2025` HPF RVs in native `BJD_TDB`, and `2027-2028` ephemeris epochs at exact Julian years (`J2027.0 = JD 2461406.75`).

## 2. Perspective Correction, Projected Covariances & Correlated-Noise Profiling

Exact secular perspective acceleration and parallax-rate terms using Gaia DR4 `all_source_astrometry` proper motions and barycentric RVs are subtracted prior to fitting. Acceleration magnitude uncertainties are computed by exact directional covariance projection `sigma_|a| = sqrt(u^T Cov_a u)` (`u = a / |a|`). Stability is tested via 4-day gap-grouped LOO, May 8-12, 2015 exclusion, and 100-day exponential-kernel Gaussian-process correlated noise (`K_ij = sigma_i^2 d_ij + jit^2 d_ij + A_gp^2 exp(-|dt_ij|/100 d)`).

## 3. Physical 3D Two-Body Fit (`HR 2562 B+c`) & Free-`b,c` Joint RV+AL Fit (`HIP 65407 d`)

For `HR 2562`, `B`'s 3D Keplerian relative orbit is propagated via exact universal-variable Lagrange `f,g` functions against `70` Gaia AL transits, `35` valid Gaia `EpochRV` measurements, and all `20` `Roberts+2025` GPI/SPHERE/GRAVITY epochs with exact `2x2` covariance blocks (`|rho| <= 0.968`), coupling inner `HR 2562 c`'s stellar reflex consistently into AL, RV, and `VLTI/GRAVITY` relative positions (`r_B - r_*,c`). For `HIP 65407 d`, Gaia DR4 AL and `65` `Hebrard+2016` SOPHIE/SOPHIE+ RVs (plus optional RV slope, bisector span `BIS`, `6` `Morgan+2025` HPF RVs, and inner `b,c` astrometric reflex at `i = 10, 15.54, 90 deg`) are fitted jointly with `b` and `c` orbital elements FREE and separate SOPHIE/SOPHIE+ jitters. Four-chain Metropolis-Hastings MCMCs (`4 x 18,000 = 72,000` unthinned draws per target) are certified via Vehtari et al. (2021) split-Rhat and bulk/tail ESS, reweighted from flat Thiele-Innes to uniform-amplitude / isotropic-orientation priors via the exact Jacobian `w = 1 / (a0^3 sin^2 i)`, and marginalized over per-draw ascending-node sign weights for `2027-2028` RV forecasts.

## 4. Multiplicity-Cleaned Controls & Randomized Full-Control Injections

After querying ESA Gaia DR4 `nss_multiplicity` (`3` matches) and `gbms_multiples` (`6` matches) across the 60 matched controls, `25` clean southern G6 Gate-4 controls and `26` clean northern G9 controls remain (`0/25` and `0/26` reaching `d2 >= 30`). Three randomized phase/orientation injection trials per clean control (`75` `HR 2562 c`-like + `78` `HIP 65407 d`-like = `153` trials) are recovered blindly with zero truth initialization.
