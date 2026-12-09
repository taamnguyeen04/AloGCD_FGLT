# P0 parameter check against the paper (Section 3.3, 3.5, Appendix B)

`--proto p0` pins these values in `v5/src/prototail_gcd/train.py` and prints
them in the `[PROTO MODE] p0` banner. Any deviation is listed in the
"discrepancy" column.

| Parameter | Paper | Code key | Pinned value | Discrepancy |
|---|---|---|---|---|
| Slots | 3 | `num_slots` | 3 | none |
| Attention temperature | 0.07 | `attention_temperature` | 0.07 | none |
| Prototype momentum | 0.99 | `prototype_momentum` | 0.99 | none |
| Prototype update start | epoch 30 | `prototype_warmup_epochs` | 30 | none |
| Unlabeled update window | epochs 30–60 | `prototype_warmup_epochs` + `novel_prototype_end_epoch` | 30, 60 | none |
| Unlabeled confidence threshold | 0.7 | `pseudo_confidence` | 0.7 | none |
| Slot-query LR | 0.05 | `learning_rate` (part group) | 0.05 | none |
| Gate LR | 0.01 | `gate_learning_rate` | 0.01 | see note 1 |
| Fused CE weight | 1.0 | `part_loss_weight` | 1.0 | none |
| Local fusion weight | 0.5 | `part_weight` | 0.5 | none |
| Classification temperature | 0.1 | `temperature` | 0.1 | none |
| Gate regularization weight | 0.05 | `gate_bound_weight` | 0.05 | see note 2 |
| Minimum active slot capacity | 1 | `PartPrototypeBank._topk_mask` | clamp min 1 | none |

Notes:

1. The historical YAML ships `gate_learning_rate: 0.1`, not 0.01. P0 pins
   0.01 to match the paper. This is a deliberate, recorded deviation from the
   reference notebook config; if the wave-1 A/B runs need to match the
   reference notebook exactly, pass `--proto` and override the YAML instead.
2. The v4 gate regularizer is a sum-bound hinge `relu(1 - sum(g))`, weighted by
   `gate_bound_weight`. The paper describes a gate regularizer but not this
   exact form; the weight matches, the functional form is the recovered v4
   implementation. Recorded as a known difference, not fixed in P0.

Facts preserved because P0 must stay faithful (spec section 2.3):

- In BaCon the plugin takes patch tokens from the **contrastive** backbone
  (`output.branches["contrastive"].patch_tokens`), the same backbone whose CLS
  feature is used for K-means evaluation. The fused CE uses `global_logits`
  from the **classification** branch.
- Part classification is supervised on originally labeled samples only
  (`original_labeled_mask`), never on promoted pseudo-labels.
- `update_novel` receives every predicted class, known indices included.
