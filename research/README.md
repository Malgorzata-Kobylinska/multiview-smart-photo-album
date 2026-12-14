# Research code

This is a rebuild of the core pipeline (noise, stories, types, key photos), used for album-grouped
5-fold cross-validation and error analysis:

- `mv_core.py`: the pipeline stages as plain functions (bursts, key scores, burst priorities,
  count model, expected-F1 key selection).
- `train_rebuild.py`: trains all stages and saves models; `cv` mode trains one model per fold.
- `eval_params.py`: re-scores saved fold models under different inference parameters, for example
  `python eval_params.py '[{"quota_scale": 0.8}, {"quota_scale": 1.0}]'`.
- `analyze_errors.py`: per-photo error table (wrong burst vs. wrong frame, missed keys, false keys).

The scripts expect the competition's training albums in `research/data/train/` and the organizers'
`local_score.py` next to them. Neither is included, because both belong to the organizers.
