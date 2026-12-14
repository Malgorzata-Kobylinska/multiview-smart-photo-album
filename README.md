# MultiView: One Event, Many Eyes

**Smart Photo Album – Story Dimension Analysis** · Huawei Tech Arena Poland 2026

Our team's solution to the 2026 Poland Tech Arena challenge. It turns a raw photo album into stories,
labels each story's type and picks the key photos ("highlight moments") of every story.

**Final result:** 88.6 / 100 on the hidden test set, **20th place** on the final public leaderboard.

## The task

Each album is a table of photos with a timestamp, GPS position, place labels and a JSON caption
(title, gist, main and other entities, scene). For every photo the pipeline outputs:

| Output | Meaning | Weight in the score |
|---|---|---|
| `story_id` | which story the photo belongs to (or `Noise`) | 0.3 (segmentation, Hungarian-matched IoU) |
| `story_type` | e.g. Dining Out, Museum Visit, Concert, Wedding | 0.3 (per-photo accuracy) |
| `key_photo` | `Y` for the story's highlight moments | 0.4 (F1) |

The score is computed for each album and averaged over albums.

The evaluation environment had **one CPU core, 4 GB RAM, no network, at most 60 s per 10,000 photos**,
and the submission had to fit in a **50 MB zip**. The final package processes a 10.5k-photo album in
about 38 s on our own, slower test machine.

## How it works

The album is sorted by time and processed in stages (`solution/solution_pipeline.py`):

1. **Parsing.** The pipeline flattens the caption JSON and derives time gaps, distances and burst
   structure (near-duplicate shots of one moment).
2. **Noise filter.** A text model scores every photo. Gradient boosting combines that score with the
   photo's temporal and spatial neighbourhood and marks `Noise` photos.
3. **Story segmentation.** A boundary model decides, for each pair of consecutive kept photos, whether
   a new story starts. Learned story links then merge pieces that belong together.
4. **Story types.** Linear classifiers use each story's pooled words, character n-grams, size, time
   and mix of places. They are combined with a **fine-tuned MiniLM sentence encoder**, exported to
   ONNX and quantized to int8 for CPU inference. A type-pair layer fixes typical confusions.
5. **Key photos.** A caption classifier and pairwise rankers score every shot, and a boosted model
   combines them with burst and story context. A count model sets the expected number of highlights
   per story. The pipeline then makes an album-level decision that maximizes expected F1, with at most
   one key photo per burst.
6. **Second opinion.** An independent gradient-boosted pipeline (`pipeline_data/legacy_stage.py`)
   gives **soft votes**, meaning how far its key-photo probability sits above or below its own
   cut-off. The votes only move candidates that sit close to our decision boundary. This was the last
   improvement: 88.5 → 88.6.

## What we learned

- **Measure before tuning.** A diagnostic submission without any key photos scored 58.9. That means
  story type and segmentation were already about 98% correct on the test set, and key photos were the
  real lever (estimated test F1 about 74).
- **Cross-validation gains did not always transfer.** Several changes that helped in album-grouped
  cross-validation (sharper within-burst choice, a different noise threshold) lost 0.1 on the
  leaderboard. After that we probed one change at a time.
- **Two different models beat one.** Tuning the yes/no votes from the second pipeline added +0.1
  (88.4 → 88.5), and soft probability votes added another +0.1 (→ 88.6).
- **The labels have a random component.** In the training data, near-identical photos (for example
  of a ticket) are sometimes key photos and sometimes not. That caps what caption-only models can
  reach.

The submission history is in [`docs/RESULTS.md`](docs/RESULTS.md).

## Repository layout

```
solution/                 final submission (88.6), exactly as uploaded
  solution_pipeline.py    SolutionPipeline().process_album(df) -> df with story_id, story_type, key_photo
  pipeline_data/          trained models, MiniLM encoder (ONNX int8, xz), second pipeline, licences
experiments/
  compose.py              rebuilds any tested variant: base code + patches
  base_solution_pipeline.py   88.4 base code
  patches/                leaderboard probes on the 88.4 base (softvote, legtype, kw15, ts35, ...)
  patches_88_3/           earlier probes on the 88.3 package
research/                 cross-validation rebuild of the core pipeline (training, evaluation, error analysis)
tools/final_checks.py     pre-upload checks: latency on a 10k-photo album, tiny/messy albums, format
docs/RESULTS.md           submissions and leaderboard scores
```

## Running it

```bash
pip install -r requirements.txt
```

```python
import pandas as pd
import sys; sys.path.insert(0, "solution")
from solution_pipeline import SolutionPipeline

album = pd.read_csv("album.txt", sep="\t")      # an album in the competition format
result = SolutionPipeline().process_album(album)
```

To rebuild the uploaded zip: `python experiments/compose.py build/final softvote`, then zip the
contents of `build/final`.

The competition data, documents and the organizers' local scoring script are **not included**: they
belong to the organizers.

## Team and credits

- **Team MultiView: One Event, Many Eyes**: Małgorzata (Gosia) Kobylińska and Yehor.
- The second, gradient-boosted pipeline (`legacy_stage.py`, `legacy_highlights.xz`) comes from Yehor's
  earlier submissions. Its tree weights were trained with LightGBM (MIT) and CatBoost (Apache-2.0).
- Sentence encoder: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  (Apache-2.0), fine-tuned on the training albums. Credit and licence are in `solution/pipeline_data/`.
- Runtime libraries: NumPy, pandas, SciPy, scikit-learn, joblib (BSD-3-Clause) and ONNX Runtime (MIT).
