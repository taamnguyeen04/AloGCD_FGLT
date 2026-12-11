# Candidate prototype forks (NCD_GCD (1).docx)

Three independent implementations of the "improved Original Prototype", as
specified by `NCD_GCD (1).docx`. Each one is a **complete fork** of
`src/prototail_gcd/methods/prototail.py`; only one is applied per notebook.

They are committed here so the code exists in git instead of only inside the
spec document and the Kaggle build step.

| Dir | What it changes |
|---|---|
| `A/` | Balanced local distillation: `0.35·local CE + 0.65·cross-view soft distill + 0.1·KL(prior‖local)`, ramped from epoch 10 |
| `B/` | A, but bank routing is soft: geometric consensus `sqrt(q0·q1)`, Bhattacharyya agreement, ≤2 novel responsibilities, bootstrap rows from accumulated evidence |
| `C/` | A at 0.5 weight + relational multi-part loss (cross-view student/target distributions, global-neighbourhood targets) + attention-overlap term |

All three share the same common fixes: evidence-gated bank rows
(`initialized` flag), first write assigns the centroid directly, known rows
update from ground truth from epoch 0, novel rows from native EMA teacher
assignments from epoch 5 to the end, smooth normalized gates instead of hard
top-k, local-only auxiliary objective that does not backprop into the global
classifier, no reallocation of uninitialized teacher mass, and
`estimated_frequencies` only as the local prior.

## Provenance

- Source snapshot: commit `ba09e2c8` of this branch. Its `prototail.py` hashes
  to `6c7ce8ab…`, which is what the spec requires.
- Patches: `patches/{A,B,C}.diff`, extracted verbatim from the document.

Patched file hashes (SHA256):

| Candidate | `prototail.py` |
|---|---|
| A | `1787e25f853460399be9da43a812167166593581803a517f7ff8d01eb13265f5` |
| B | `e0aaac1087a564e1a3eb4de5dcf0c687a39a0f789ba215f51a47335be77ba13f` |
| C | `72d66e8ffb6e959aa31ce9a9b2c11df91ed35f061ec7f2e8eaef3d9a29c0c611` |

`tests/test_v5_candidates_committed.py` asserts those hashes, so an accidental
edit to a fork is caught.

## Building a runnable kernel

`tools/ijcai_candidates.py` pulls the `doca2` snapshot, swaps in the forked
`prototail.py`, repacks the bundle, runs the spec's synthetic smoke test and
pushes:

```bash
python tools/ijcai_candidates.py --cand A --owner <account>
```

The tool prefers the committed `patches/*.diff` when the spec `.docx` is not
available, and refuses to continue if any hash differs.
