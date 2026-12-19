# Wave 8 Front 24 -- Sealed P2 v2 Reproduction Bundle (`gaia-dr4-known-exoplanet-astrometry`, R2)

**Honest Scale v1.0 Classification:** **`Overall: B . E1 . [POP]`**  
- `HIP 65407 d` (`1553084230347385344`, `61.69 pc`): **`B . E1 . [OBJ]`** (Primary RV follow-up target; virgin face-on Cold Jupiter candidate, free-`b,c` joint `Delta BIC = +24.93`)
- `HR 2562 (B + c)` (`5480006192386819456`, `34.02 pc`): **`B . E1 . [OBJ]`** (Competing physical 3D `B+c` explanation `Delta BIC = +18.49` vs empirical `9p` jerk `+1.6` BIC)
- `HD 45652` (`3327980255695313792`, `34.93 pc`): **`B . E2 . [OBJ]`** (Certified sky acceleration corroborating `@SinatrasC` PR `#2425`, `HGCA`, `Ment+2018`, `Do O+2026`)
- `HIP 31292` (`5260759175761502976`, `8.84 pc`): **`C . E2 . [OBJ]`** (Known-binary `LDS 169 / HIP 31293` cross-check ONLY; hidden-companion claim withdrawn, excluded from discovery count)
- `LP 768-113 b` & `HD 122562 b`: **`POSITIVE_CONTROL`**

## Offline Reproduction (Bare Python 3.12: `numpy`, `scipy`, `matplotlib` only)

```bash
python -B -W error::RuntimeWarning reproduce_all.py
python -B -W error::RuntimeWarning reproduce_all.py --run-tests
python -B -W error::RuntimeWarning reproduce_all.py --check-manifest
```

Populated in-place runs and cold bare / `--run-tests` replays reproduce `100%` byte-exact `SHA256SUMS.txt == manifest.sha256` with zero network calls and zero `__pycache__`.

## Directory Structure

- `inputs/` -- Frozen authentic ESA Gaia DR4 AL CSVs (6 targets + 60 controls), official `EPOCH_FLAGS_NSS` masks, `EpochRV` CSVs, `HIP 65407` Gaia CCD photometry, 65 `Hebrard+2016` SOPHIE RVs with bisectors, 6 `Morgan+2025` HPF RVs, complete 20-epoch `Roberts+2025` table (`|rho| <= 0.968`), `LDS 169 / HIP 31293` metadata, exact DR4 metadata CSVs, and `gate_v0_receipt.json`.
- `code/` -- `astrom_core.py`, `make_figures.py`, `build_reports.py`.
- `outputs/` -- `science_results.json`, `capa6_verification.json`, `controls_60_summary.csv`, and four 300-DPI plates (`fig01`..`fig04`).
- `tests/` -- 16-check non-circular adversarial suite (`test_bundle_adversarial.py`).
- `REPORT.md`, `RED_TEAM_AUDIT.md`, `METHODS.md`, `SHA256SUMS.txt`, `manifest.sha256`.
