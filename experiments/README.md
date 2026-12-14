# Experiments

Every leaderboard probe was a small patch appended to the base `solution_pipeline.py`. A patch either
redefines a function or subclasses `SolutionPipeline`, so later definitions win. `compose.py`
rebuilds any variant:

```bash
python compose.py build/final softvote                    # the final submission (88.6)
python compose.py build/sv_types legtype,softvote,softleg  # soft votes + story types from the 2nd pipeline
```

## Patches on the 88.4 base (`patches/`)

| Patch | What it does | Leaderboard |
|---|---|---|
| `softvote` | soft key-photo votes from the second pipeline (log-odds vs its cut-off, clipped, per burst) | **88.6** (final) |
| `legtype` | near-tie story types follow the second pipeline's majority type | late probe; best score stayed 88.6 |
| `softleg` | glue that lets `softvote` and `legtype` share one run of the second pipeline | n/a |
| `kw15` | decisive-word evidence for story types (`assets/type_words.npz`, computed from the training albums) | 88.4 (no change) |
| `ts35` | hand-written albums: split a story whose halves clearly read as different activities | only inside the combined 88.3 probe (88.0) |
| `evb075` | hand-written albums: blend caption-model type scores with the MiniLM event encoder | no separate result |

The vote-strength probes (0.8, 1.2, 1.8) changed one constant in the base code and are not separate
patches.

## Earlier patches on the 88.3 package (`patches_88_3/`)

Kept for reference only. They target the earlier 88.3 package, which is not in this repository.

| Patch | What it does | Leaderboard |
|---|---|---|
| `noise060` | noise threshold 0.6 | 88.2 (−0.1) |
| `share4` | within-burst inclusion share p⁴ | 88.2 (−0.1) |
| `vb` | albums whose titles change inside a burst: time-based bursts, first frame as key | only in a combined probe |
