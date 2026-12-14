"""Re-score the saved CV fold models with different inference parameters (no retraining)."""
import sys, json, os, time
import numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_rebuild as T, mv_core as core
from local_score import INPUT_COLUMNS, score_album
grid = json.loads(sys.argv[1])
albums = T.load_albums()
files = {0: 'cv_v2_0_1_2_fold0.joblib', 1: 'cv_v2_0_1_2_fold1.joblib', 2: 'cv_v2_0_1_2_fold2.joblib', 3: 'cv_v2_3_4_fold3.joblib', 4: 'cv_v2_3_4_fold4.joblib'}
rows = []
for k, f in files.items():
    m0 = joblib.load(f)
    for gi, g in enumerate(grid):
        m = dict(m0, **{a: b for a, b in g.items() if not a.startswith('_')})
        for name in g.get('_patch', []):
            pass
        pipe = core.SolutionPipeline(m)
        for i in T.FOLDS[k]:
            a = albums[i]
            out = pipe.process_album(a['raw'][INPUT_COLUMNS].copy())
            sc = score_album(out, a['raw'])
            rows.append(dict(setting=gi, album=a['name'], **{kk: 100 * v for kk, v in sc.items()}))
r = pd.DataFrame(rows)
print(r.groupby('setting')[['story_type', 'segmentation', 'highlights', 'total']].mean().round(3).to_string())
