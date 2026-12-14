"""Final checks before uploading: latency on a ~10k-photo album (run it on 1 core), tiny/messy albums, output format.

Usage: python final_checks.py SOLUTION_DIR [ALBUM_DIR]
Needs the organizers' local_score.py next to this file and the training albums (default ALBUM_DIR: data/train);
neither is included in this repository."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sol = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(sol))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_score import INPUT_COLUMNS, score_album  # noqa: E402

t = time.perf_counter()
from solution_pipeline import SolutionPipeline  # noqa: E402
pipe = SolutionPipeline()
print(f"load: {time.perf_counter() - t:.2f}s (limit 60s)")

albums = sorted(Path(sys.argv[2] if len(sys.argv) > 2 else "data/train").glob("*.txt"))
parts = []
for i, p in enumerate(albums[:7]):
    a = pd.read_csv(p, sep="\t")
    a["event_id"] = f"a{i}_" + a.event_id.astype(str)
    a["story_id"] = np.where(a.story_id == "Noise", "Noise", f"a{i}_" + a.story_id.astype(str))
    parts.append(a)
big = pd.concat(parts, ignore_index=True)
t = time.perf_counter()
pred = pipe.process_album(big[INPUT_COLUMNS].copy())
el = time.perf_counter() - t
limit = max(10.0, 60 * len(big) / 10_000)
print(f"big album: {len(big)} photos in {el:.1f}s (limit {limit:.0f}s) -> {'OK' if el < limit else 'TOO SLOW'}")
s = score_album(pred, big)
print("big album score:", {k: round(100 * v, 2) for k, v in s.items()})

# tiny and messy albums like the server's first "small generated album" check
tiny = big[INPUT_COLUMNS].head(3).copy()
print("tiny:", pipe.process_album(tiny)[["story_id", "story_type", "key_photo"]].values.tolist())
one = big[INPUT_COLUMNS].head(1).copy()
print("one:", pipe.process_album(one)[["story_id", "story_type", "key_photo"]].values.tolist())
messy = big[INPUT_COLUMNS].head(40).copy()
messy.loc[messy.index[:5], "Caption"] = "{not json"
messy.loc[messy.index[5:8], "timestamp"] = "garbage"
messy.loc[messy.index[8:12], ["Labels", "POI", "POI_cat", "AOI", "AOI_cat"]] = np.nan
out = pipe.process_album(messy)
assert len(out) == 40 and not out[["story_id", "story_type", "key_photo"]].isna().any().any()
print("messy: OK,", out.story_id.nunique(), "ids")
empty = pipe.process_album(big[INPUT_COLUMNS].head(0).copy())
print("empty: OK, rows =", len(empty))
assert set(pred.key_photo) <= {"Y", "-"} and pred.event_id.is_unique
print("ALL CHECKS PASSED")
