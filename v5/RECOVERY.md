# v4 source provenance

`v5/` is the exact source tree that produced the `pt-m2-gated-s0-cl005` run
(log `log/tam16_pt-m2-gated-s0-cl005_2026-12-08T05-58-22.log`).

It is **not** the code on any branch of this repository: it only exists inside
the Kaggle runner `references/m2_cl005/run_script.py`, as a base64 ZIP
(`BUNDLE_B64`) plus four inline patches applied in this order:

| # | Patch | SHA256 |
|---|---|---|
| 1 | `speedup.patch` | `4b39c1a664c16b0d7971b8cbcd2ac183664a878aa0366a7bf419b950ec33eec7` |
| 2 | `schedules_audit.patch` | `18982edaaf2cf480c95b778c81abf7419ed110ef4fb780f478b168a2537c6391` |
| 3 | `v3_part_fix.patch` | `bdd9e4340afbb4b6531a4432da37fee18f1c0b9bec56738d4640c1fc19b01bb5` |
| 4 | `v4_step1_collapse.patch` | `c5328dea592467693feb3ad0bf387787457c6aa2580eeeff4efa3915da17c48c` |

Bundle ZIP SHA256: `3a039869306600f51e8a3a54169e1d2d60980f951bec2210b512f211515b017a`

Before patching, the runner rewrites CRLF to LF in ten files
(`kaggle_train.py`, `src/prototail_gcd/{train.py, methods/prototail.py,
models/dino_backbone.py, training/engine.py, training/momentum_teacher.py,
baselines/bacon/{adapter,model}.py, data/imagenet100.py,
pseudo/paper_selector.py}`). Without that step the patches do not apply.

Regenerate and verify at any time:

```bash
python tools/recover_v4_source.py \
    --runner references/m2_cl005/run_script.py --out v5
python tools/recover_v4_source.py \
    --runner references/m2_cl005/run_script.py --out v5 --check
```

`--check` rebuilds into a temporary directory and fails if any byte differs.

Verified against the run log: with
`--v4-mode m2_gated --use-momentum-teacher --disable-tf32 --rank-audit
--seed 0 --backbone-lr-scale 1.0 --ep0-distill-weight 1.5
--ep0-distill-weight-cl 0.05`, the banner is

```
[V4 STEP-1 MODE ACTIVE] m2_gated: M1 (LP-FT) + Known-distance-gated feature distillation to ep0 DINOv2 (zero-oracle D_L gate)
  LP-FT: head_warmup=5 ep | bb_lr_scale=1.0 | ramp=3 ep
  ep0_distill: mode=gated w_ce=1.5 w_cl=0.05 orth=False (sharp=12.0, p=25.0) | BIA w=0.0
```

which matches the historical log line for line.

The ImageNet-100 split files under `v5/splits/imagenet100/` are byte-identical
to the repository copies in `splits/imagenet100/` and are kept inside `v5/` so
the tree stays self-contained when packed into a Kaggle bundle.
