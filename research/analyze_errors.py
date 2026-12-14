"""Error decomposition of the key-photo stage on CV predictions of the rebuilt core (v2 fold models)."""
import os, sys, pickle, numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_rebuild as T, mv_core as core
from local_score import INPUT_COLUMNS, score_album
albums = T.load_albums()
files = {0: 'cv_v2_0_1_2_fold0.joblib', 1: 'cv_v2_0_1_2_fold1.joblib', 2: 'cv_v2_0_1_2_fold2.joblib', 3: 'cv_v2_3_4_fold3.joblib', 4: 'cv_v2_3_4_fold4.joblib'}
recs = []
for k, f in files.items():
    m = joblib.load(f); pipe = core.SolutionPipeline(m)
    for i in T.FOLDS[k]:
        a = albums[i]; frame = a['frame']
        story, types = pipe.stories(frame)
        kept = np.flatnonzero(story)
        pred_key = np.zeros(len(frame), bool); kp = np.full(len(frame), np.nan)
        if len(kept):
            stream = frame.iloc[kept].reset_index(drop=True)
            st, ty = story[kept], types[kept]
            burst = core.burst_ids(st, stream, m['variations'])
            layout = core.shot_layout(st, burst)
            scores = core.key_scores(m, stream, layout)
            feats = core.key_features(stream, layout, scores, ty, m['vocab'])
            p = m['key_model'].predict_proba(feats)[:, 1]
            sel = pipe.highlights(stream, st, ty)
            pred_key[kept] = sel; kp[kept] = p
        # gold bursts on gold stories
        gs = a['story']; gk = np.flatnonzero(gs > 0)
        gstream = frame.iloc[gk].reset_index(drop=True)
        order = np.argsort(gs[gk], kind='stable')
        gb = np.zeros(len(frame), int)
        b = core.burst_ids(gs[gk][order], gstream.iloc[order].reset_index(drop=True), m['variations'])
        gb[gk[order]] = b
        df = pd.DataFrame(dict(album=a['name'], fold=k, row=np.arange(len(frame)), gstory=gs, gburst=gb, key=a['key'],
                               pstory=story, pkey=pred_key, p=kp, style=frame['lower_entity'].to_numpy(),
                               stype=a['stype'], ptype=types))
        recs.append(df)
D = pd.concat(recs, ignore_index=True)
D.to_pickle('errors_v2.pkl')
print('photos', len(D), 'keys', D.key.sum(), 'pred', D.pkey.sum(), 'TP', (D.key & D.pkey).sum())
