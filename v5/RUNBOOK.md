# IJCAI v5 — code + launch runbook

This branch (`ijcai-v5`) implements the spec in
`IJCAI_spec_code_va_launch_dot0_dot3.md`. Every commit below is one step of
that spec, with its own test.

| Commit | Step | What it does |
|---|---|---|
| C0 | Source recovery | imports the exact v4 tree that produced `pt-m2-gated-s0-cl005` into `v5/`; `tools/recover_v4_source.py` regenerates it byte-for-byte |
| C2 | Evaluation | `--eval-du-km5-from`, `summary.json` window means (primary metric), `--dump-features final`, `--eval-only-ep0` |
| C3 | CUB-LT | `data.protocol.split_tag` + `tools/make_cub_lt_ssb_split.py` |
| C4 | P0 | `--proto {off,p0}`, `--proto-tail`; D1/D2/PromotionStore off by construction |
| C5 | TA | `--proto-ta`, `--proto-ta-rho 0.8` |
| C6 | CA | `--proto-ca`, `--proto-ca-warmup/ramp/scale` |
| C7 | Recipes | `--recipe {r1,r2,hw,m1,m2,c,d}`; `--v4-mode` now composes with `--proto*` |
| C8 | SimGCD | role-split optimizer groups + gated ep0 distillation |
| C9 | Tools | `tools/offline_m3.py` |
| C10 | Kaggle | `tools/kaggle_wave1.py` |

Run the tests:

```bash
python -m pytest tests/test_v5_*.py -q
```

## 1. What a run produces

Each run writes into `outputs/`:

- `<run>.summary.json` — the **primary** numbers: `window_means.test` and
  `window_means.du` are the mean over evaluation epochs `>= 50` of every KM-5
  metric (All, Known, Novel, and the six Many/Med/Few cells). `best_epoch_secondary`
  exists but is never a reported value.
- `<run>.metrics.jsonl` — one JSON object per epoch.
- `features_final.npz` — `test_cl`, `test_ce`, `test_y`, `test_sample_ids`,
  `test_predicted_ids` (L2-normalized, for offline analysis only).
- `features_ep0.npz` — the same for `--eval-only-ep0`.

## 2. Launch on Kaggle (wave 1)

### 2.0 Single-exp mode (drop-in for prototail-kit/kaggle_push.py)

`tools/kaggle_wave1.py` also speaks the old launcher's CLI, so a dispatcher
that already calls `kaggle_push.py --exp ... --seed ... --tag ...` only has to
swap the script path. **Do not keep using `prototail-kit/kaggle_push.py` for
these runs**: it rebuilds the frozen v4 bundle (bundle `a2fca907` / `3a039869`
plus the four patches) and therefore does not contain C2–C10. Any `--proto*`,
`--eval-du-km5-from`, `--dump-features`, `--recipe` flag would fail there.

```bash
python tools/kaggle_wave1.py --exp m1-lpft --seed 0 --tag step1
python tools/kaggle_wave1.py --exp d --dataset cub --seed 1 --tag s1
python tools/kaggle_wave1.py --exp m2-p0-ta-ca --seed 0 --tag w1
```

Like `kaggle_push.py`, a run **pushes by default** (build → `kaggle kernels
push` → `kaggle kernels status`). Add `--dry-run` to only build. The kernel
directory is `<out>/<slug>` (default `build/<slug>`), never nested twice.

| `--exp` | Aliases accepted | What runs |
|---|---|---|
| `r1` | `e1-bacon`, `bacon` | BaCon, no teacher |
| `r2` | | R1 + EMA teacher |
| `hw` | | R2 + head warmup, bb_lr_scale 1.0 |
| `m1` | `m1-lpft`, `lpft` | R2 + LP-FT (0.2) |
| `m2` | `m2-gated`, `m2-full` | M1 + gated ep0 distill (cl005) |
| `p0` | `prototype`, `proto` | R1 + P0 |
| `m1-p0` | `docx-b` | M1 + P0 |
| `m2-p0` | | M2 + P0 |
| `c` | `docx-c` | R1 + P0 + TA |
| `d` | `docx-d` | R1 + P0 + TA + CA |
| `m2-p0-ta-ca` | | M2 + P0 + TA + CA |
| `ep0` | | `--eval-only-ep0` |

`--dataset {in100,cub}`, `--epochs` (default 100), `--seed`, `--tag`,
`--split-tag`, `--out` (root dir), `--private`, `--dry-run`. The bundle SHA256
is printed and is reproducible across checkouts (fixed ZIP timestamps).

### 2.1 Build the wave-1 kernels

```bash
python tools/kaggle_wave1.py --list                       # show the 18 rows
python tools/kaggle_wave1.py --owner <kaggle-user>        # build to build/wave1
```

Each built directory is a normal Kaggle script kernel. Inspect
`build/wave1/<slug>/run_script.py` and `kernel-metadata.json` before pushing.

### 2.2 Push

One kernel:

```bash
kaggle kernels push -p build/wave1/ijcai-w1-in100-m1-p0-s0
kaggle kernels status <kaggle-user>/ijcai-w1-in100-m1-p0-s0
```

All of them (respect --only to limit):

```bash
python tools/kaggle_wave1.py --owner <kaggle-user> --push --only ijcai-w1-cub-r1
```

### 2.3 The matrix

| Slug | Dataset | Flags |
|---|---|---|
| `ijcai-w1-in100-m1-p0-s0` | ImageNet-100-LT | `--recipe m1 --proto p0` |
| `ijcai-w1-in100-r1-p0-ta-ca-s0` | ImageNet-100-LT | `--recipe d` |
| `ijcai-w1-in100-m2-p0-ta-ca-s0` | ImageNet-100-LT | `--recipe m2 --proto p0 --proto-ta --proto-ca` |
| `ijcai-w1-in100-hw-s0` | ImageNet-100-LT | `--recipe hw` |
| `ijcai-w1-in100-r1-p0-ta-s0` | ImageNet-100-LT | `--recipe c` |
| `ijcai-w1-in100-m2-s1` / `-s2` | ImageNet-100-LT | `--recipe m2 --seed 1/2` |
| `ijcai-w1-cub-r1` / `-r2` / `-hw` / `-m1` / `-m2` | CUB-LT | `--recipe ...` |
| `ijcai-w1-cub-r1-p0` | CUB-LT | `--recipe r1 --proto p0` |
| `ijcai-w1-cub-r1-p0-ta-ca` | CUB-LT | `--recipe d` |
| `ijcai-w1-cub-m1-p0` | CUB-LT | `--recipe m1 --proto p0` |
| `ijcai-w1-cub-m2-p0` | CUB-LT | `--recipe m2 --proto p0` |
| `ijcai-w1-cub-m2-p0-ta-ca` | CUB-LT | `--recipe m2 --proto p0 --proto-ta --proto-ca` |
| `ijcai-w1-cub-ep0` | CUB-LT | `--eval-only-ep0` |

## 3. Candidate prototypes (NCD_GCD (1).docx)

That document is a separate task: three independent patches (A/B/C) on **one**
source snapshot, hard-coded hashes, not part of the wave-1 matrix.

```bash
# one candidate per account (pulls the source kernel on the first run)
python tools/ijcai_candidates.py --cand A --owner <acct1>
python tools/ijcai_candidates.py --cand B --owner <acct2>
python tools/ijcai_candidates.py --cand C --owner <acct3>

# or all three on one account
python tools/ijcai_candidates.py --owner <acct>
```

Pushing is the default; add `--dry-run` to only build and verify. The spec
.docx is auto-detected from `ijcnn/NCD_GCD_candidates.docx` or
`~/Downloads/NCD_GCD (1).docx`; override with `--docx`.

The tool pulls the source kernel, checks `BUNDLE_B64` sha256 equals
`f95073aa…` and `prototail.py` equals `6c7ce8ab…`, applies exactly one patch
per candidate, asserts the patched hashes (`1787e25f…`, `e0aaac10…`,
`72d66e8f…`), runs the document's synthetic smoke test, then writes three
kernel directories. `--push` pushes them; `--owners A:acct1,B:acct2,C:acct3`
assigns one account per candidate.

Windows: patches are applied with `git -c core.autocrlf=false apply`. Without
it `git apply` writes CRLF and every hash mismatches even though the patch is
correct.

## 4. CUB-LT split
The spec's CUB-LT protocol uses the SSB known-class split, not "classes 1..K".
Generate it once, then pass `split_tag: ssb`:

```bash
python tools/make_cub_lt_ssb_split.py \
    --cub-root /path/to/CUB_200_2011 \
    --ssb-split /path/to/cub_osr_splits.pkl \
    --if 20 --labeled-frac 0.5 --min-per-class 2 --seed 0 \
    --out-root splits
```

Output: `splits/cub/cub200_ssb_k100_imb20/` with the three int64 tensors and
`split_stats.json`. Then in the YAML (or via `--config`):

```yaml
data:
  protocol:
    split_tag: ssb
```

If the SSB pickle is unavailable, wave 1 can run on the legacy split
(`split_tag` unset) and switch before wave 3, as the spec allows.

## 4. Offline M3 analysis

```bash
python tools/offline_m3.py \
    --ep0 outputs/features_ep0.npz \
    --final outputs/features_final.npz \
    --n-known 50 --out m3_offline.json
```

Prints, per group, the mean fixed vs support-aware gate and the
known-vs-novel AUROC for both. CPU only.

## 5. Pre-launch checklist (spec section 4)

- [ ] `v5/RECOVERY.md` bundle + patch digests match (`tools/recover_v4_source.py --check`).
- [ ] `python -m pytest tests/test_v5_*.py -q` is green.
- [ ] Every kernel's banner prints `Composition: v4_mode=... | proto=... | TA=... | CA=...`.
- [ ] `--recipe c` and `--recipe d` banners show `teacher=off` and no D1/D2.
- [ ] Same split files per dataset (the generator embeds one copy).
- [ ] `summary.json` window means verified against one finished log.

## 6. Known deviations (recorded, not hidden)

- C4 P0 pins gate LR to 0.01 (paper) while the historical YAML ships 0.1, and
  the gate regularizer is the recovered v4 hinge form. Both are listed in
  `references/prototype_param_check.md`.
- Docx section 10 asks for best-checkpoint reporting. The spec's ground rules
  forbid selecting checkpoints on test, so this branch reports the fixed
  window mean as primary and keeps best-epoch values only as secondary.
- Kaggle runs here are 100 epochs at eval interval 10, so `--eval-du-km5-from 50`
  covers epochs 50/60/70/80/90/100.
