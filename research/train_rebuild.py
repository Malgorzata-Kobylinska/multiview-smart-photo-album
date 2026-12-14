"""Rebuild of the training for pipeline_data/models.joblib (MultiView core pipeline).

The original training script of models.joblib is not available. This script trains every component
that mv_core.SolutionPipeline reads, with the hyper-parameters stored in the original models.joblib:

  context_vectorizer, noise_text, noise_model, vocab, noise_threshold, max_story_gap, min_story_size,
  boundary_model, type_words, type_chars, type_model, type_svd_model, fallback_type,
  key_text, key_vectorizer, key_rankers, key_model, quota_model, quota_scale, burst_model, variations

The highlight stage (key_model, burst_model, quota_model) is trained on stories predicted by
upstream models that did not see the album (album-grouped cross-fitting), as at inference.

  python train_rebuild.py cv [0,1,..]   grouped 5-fold CV with the official scorer (about 30 min on 2 cores)
  python train_rebuild.py final          train on all 40 albums -> out/pipeline_data/models.joblib (about 6 min)

Reproduction check: trained on all 40 albums, it agrees with the original models.joblib on 99.7 % of
story types, 98.8 segmentation score and 91.4 key-photo F1 (training albums, original as reference).
5-fold CV (each album scored by models that never saw it): total 85.88, story type 95.97,
segmentation 97.42, key-photo F1 69.66.
"""
import json
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "2")
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mv_core as core  # noqa: E402
from local_score import INPUT_COLUMNS, score_album  # noqa: E402

TRAIN = HERE / "data" / "train"
CACHE = HERE / "cache_albums.pkl"
HGB = dict(learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
           random_state=0)
CFG = dict(C_type=8.0, C_svd=8.0, C_within=1.0, C_across=1.0, C_ordinary=1.0, C_burst=1.0, svd_dim=128,
           ordinary_pairs=10, across_pairs=10, min_story_size=4, noise_threshold=0.5, inner_folds=5)
# The clauses a templated caption appends to repeat shots; a data constant of the caption generator.
VARIATIONS = frozenset(json.loads((HERE / "variations.json").read_text()))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
def load_albums():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    albums = []
    for path in sorted(TRAIN.glob("*.txt")):
        raw = pd.read_csv(path, sep="\t")
        frame = core.parse_album(raw[INPUT_COLUMNS].assign(_row=np.arange(len(raw))))
        lab = raw.iloc[frame["_row"].to_numpy()]
        sid = lab["story_id"].astype(str).to_numpy()
        codes = pd.factorize(sid)[0] + 1
        albums.append(dict(name=path.stem, raw=raw, frame=frame,
                           story=np.where(sid == "Noise", 0, codes),
                           stype=lab["story_type"].astype(str).to_numpy(),
                           key=(lab["key_photo"].astype(str) == "Y").to_numpy()))
    pickle.dump(albums, open(CACHE, "wb"))
    return albums


def groups_of(albums, k, seed=0):
    idx = np.random.default_rng(seed).permutation(len(albums))
    return [sorted(idx[i::k].tolist()) for i in range(k)]


# ------------------------------------------------------------------ stage 1: noise
def fit_noise(albums, m):
    ctx = m["context_vectorizer"]
    X = [ctx.transform(a["frame"]["context_text"]) for a in albums]
    y = [a["story"] == 0 for a in albums]
    Xall, yall = sp.vstack(X, format="csr"), np.concatenate(y)
    m["noise_text"] = LogisticRegression(C=4.0, max_iter=3000).fit(Xall, yall)
    # out-of-album text scores for the context model, then out-of-album noise probabilities
    score = [None] * len(albums)
    folds = groups_of(albums, 5, 11)
    for test in folds:
        tr = [i for i in range(len(albums)) if i not in test]
        lr = LogisticRegression(C=4.0, max_iter=3000).fit(sp.vstack([X[i] for i in tr]), np.concatenate([y[i] for i in tr]))
        for i in test:
            score[i] = lr.predict_proba(X[i])[:, 1]
    F = [core.noise_features(a["frame"], score[i], m["vocab"]) for i, a in enumerate(albums)]
    m["noise_model"] = HistGradientBoostingClassifier(**HGB, categorical_features=core.NOISE_CATEGORICAL).fit(
        np.vstack(F), yall)
    proba = [None] * len(albums)
    for test in folds:
        tr = [i for i in range(len(albums)) if i not in test]
        hgb = HistGradientBoostingClassifier(**HGB, categorical_features=core.NOISE_CATEGORICAL).fit(
            np.vstack([F[i] for i in tr]), np.concatenate([y[i] for i in tr]))
        for i in test:
            proba[i] = hgb.predict_proba(F[i])[:, 1]
    return X, proba


# ------------------------------------------------------------------ stage 2: boundaries
def fit_boundaries(albums, X, noise_proba, m):
    feats, labels, gaps = [], [], []
    for a, x, p in zip(albums, X, noise_proba):
        kept = np.flatnonzero(a["story"] > 0)
        if len(kept) < 2:
            continue
        stream = a["frame"].iloc[kept].reset_index(drop=True)
        s = a["story"][kept]
        feats.append(core.boundary_features(stream, x[kept], p[kept])[1:])
        labels.append(s[1:] != s[:-1])
        # the hard time cut: longer than any pause between consecutive photos of one story among
        # the photos the (out-of-album) noise model keeps
        keep = np.flatnonzero(p <= m["noise_threshold"])
        sk, tk = a["story"][keep], a["frame"]["t"].to_numpy()[keep]
        same = (sk[1:] == sk[:-1]) & (sk[1:] > 0)
        gaps.append(np.diff(tk)[same])
    m["boundary_model"] = HistGradientBoostingClassifier(**HGB, categorical_features=[]).fit(
        np.vstack(feats), np.concatenate(labels))
    m["max_story_gap"] = float(np.concatenate(gaps).max())


# ------------------------------------------------------------------ stage 3: story types
def story_rows(albums, X, m):
    base, docs, ys, sizes = [], [], [], []
    for a, x in zip(albums, X):
        kept = np.flatnonzero(a["story"] > 0)
        stream = a["frame"].iloc[kept].reset_index(drop=True)
        s = a["story"][kept]
        base.append(core.story_features(stream, s, x[kept], m["vocab"]))
        docs.append(core.story_documents(stream, s))
        codes, first = np.unique(pd.factorize(s, sort=True)[0], return_index=True)
        ys.append(a["stype"][kept][first])
        sizes.append(np.bincount(pd.factorize(s, sort=True)[0]))
    return sp.vstack(base, format="csr"), pd.concat(docs, ignore_index=True), np.concatenate(ys), np.concatenate(sizes)


def fit_types(albums, X, m, cfg):
    base, docs, y, size = story_rows(albums, X, m)
    m["type_chars"] = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(docs)
    m["type_words"] = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(docs)
    chars = m["type_chars"].transform(docs)
    lr = LogisticRegression(C=cfg["C_type"], max_iter=5000).fit(sp.hstack([base, chars], format="csr"), y)
    m["type_model"] = SimpleNamespace(classes_=lr.classes_, weights=lr.coef_.astype(np.float32), bias=lr.intercept_)
    wc = sp.hstack([m["type_words"].transform(docs), chars], format="csr")
    svd = TruncatedSVD(cfg["svd_dim"], random_state=0).fit(wc)
    comps = svd.components_.astype(np.float16)
    latent = normalize(wc @ comps.astype(np.float32).T)
    ctx_block = base[:, m["context_vectorizer"].transform(["x"]).shape[1]:].toarray()
    lr2 = LogisticRegression(C=cfg["C_svd"], max_iter=5000).fit(np.hstack([latent, ctx_block]), y)
    m["type_svd_model"] = SimpleNamespace(components=comps, weights=lr2.coef_, bias=lr2.intercept_)
    m["fallback_type"] = pd.Series(y).value_counts().index[0]


# ------------------------------------------------------------------ stage 4a: shot scorers
def gold_streams(albums):
    out = []
    for a in albums:
        kept = np.flatnonzero(a["story"] > 0)
        stream = a["frame"].iloc[kept].reset_index(drop=True)
        story = a["story"][kept]
        order = np.argsort(story, kind="stable")  # bursts must not interleave across stories
        stream, story = stream.iloc[order].reset_index(drop=True), story[order]
        burst = core.burst_ids(story, stream, VARIATIONS)
        out.append((stream, story, burst, a["key"][kept][order]))
    return out


def pair_diffs(X, pairs):
    a, b = pairs[:, 0], pairs[:, 1]
    D = X[a] - X[b]
    return sp.vstack([D, -D], format="csr"), np.r_[np.ones(len(a)), np.zeros(len(a))]


def fit_shot_scorers(albums, m, cfg, rng):
    streams = gold_streams(albums)
    texts = pd.concat([s["caption_text"] for s, *_ in streams], ignore_index=True)
    keys = np.concatenate([k for *_, k in streams])
    m["key_text"] = make_pipeline(TfidfVectorizer(dtype=np.float32, min_df=2, ngram_range=(1, 2), sublinear_tf=True),
                                  LogisticRegression(C=4.0, max_iter=3000)).fit(texts, keys)
    m["key_vectorizer"] = FeatureUnion([
        ("countvectorizer-1", CountVectorizer(binary=True, min_df=2)),
        ("countvectorizer-2", CountVectorizer(analyzer="char_wb", binary=True, min_df=5, ngram_range=(4, 5)))]).fit(texts)
    within, across, ordinary, mats = [], [], [], []
    offset = 0
    for stream, story, burst, key in streams:
        layout = core.shot_layout(story, burst)
        mats.append(core.ranking_matrix(m["key_vectorizer"], stream, layout))
        f = pd.DataFrame({"story": story, "burst": burst, "key": key, "i": np.arange(len(key)) + offset})
        for _, g in f.groupby("burst"):
            if g.key.any() and not g.key.all():
                for k in g.i[g.key]:
                    within.extend((k, j) for j in g.i[~g.key])
        for _, g in f.groupby("story"):
            kb = set(g.burst[g.key])
            others = g[~g.burst.isin(kb)]
            if not len(kb) or not len(others):
                continue
            # one representative (first) shot per key-free burst for the burst-level ranker
            rep = others.groupby("burst").i.first().to_numpy()
            for k in g.i[g.key]:
                sel = rep if len(rep) <= cfg["across_pairs"] else rng.choice(rep, cfg["across_pairs"], replace=False)
                across.extend((k, j) for j in sel)
                pick = rng.choice(others.i.to_numpy(), min(cfg["ordinary_pairs"], len(others)), replace=False)
                ordinary.extend((k, j) for j in pick)
        offset += len(key)
    Xall = sp.vstack(mats, format="csr")
    cols = []
    for pairs, C in ((within, cfg["C_within"]), (across, cfg["C_across"]), (ordinary, cfg["C_ordinary"])):
        D, yy = pair_diffs(Xall, np.asarray(pairs))
        lr = LogisticRegression(C=C, max_iter=3000, fit_intercept=False).fit(D, yy)
        cols.append(lr.coef_.ravel())
    m["key_rankers"] = np.column_stack(cols)


# ------------------------------------------------------------------ upstream bundle
def fit_upstream(albums, cfg, rng):
    m = {"variations": VARIATIONS, "noise_threshold": cfg["noise_threshold"], "min_story_size": cfg["min_story_size"],
         "quota_scale": 1.0}
    frames = [a["frame"] for a in albums]
    m["vocab"] = {c: sorted(set(pd.concat([f[c] for f in frames]).astype(str))) for c in ("Labels", "POI_cat", "AOI_cat", "first_tag")}
    m["vocab"]["first_tag"] = [v for v in m["vocab"]["first_tag"] if v]
    m["vocab"]["story_type"] = sorted(set(np.concatenate([a["stype"][a["story"] > 0] for a in albums])))
    m["context_vectorizer"] = TfidfVectorizer(min_df=2, sublinear_tf=True).fit(pd.concat([f["context_text"] for f in frames]))
    X, noise_proba = fit_noise(albums, m)
    fit_boundaries(albums, X, noise_proba, m)
    fit_types(albums, X, m, cfg)
    fit_shot_scorers(albums, m, cfg, rng)
    return m


# ------------------------------------------------------------------ stage 4b: highlight stage
def highlight_rows(m, album):
    """Predict stories with upstream models m, then build key-model rows for the album."""
    pipe = core.SolutionPipeline(m)
    frame = album["frame"]
    story, types = pipe.stories(frame)
    kept = np.flatnonzero(story)
    if not len(kept):
        return None
    stream = frame.iloc[kept].reset_index(drop=True)
    st, ty = story[kept], types[kept]
    burst = core.burst_ids(st, stream, m["variations"])
    layout = core.shot_layout(st, burst)
    scores = core.key_scores(m, stream, layout)
    feats = core.key_features(stream, layout, scores, ty, m["vocab"])
    key = album["key"][kept]
    shape = core.story_shape(st, burst, stream["lower_entity"])
    target = pd.Series(key.astype(float)).groupby(st, sort=True).sum().to_numpy()
    return dict(stream=stream, story=st, types=ty, burst=burst, scores=scores, feats=feats, key=key,
                shape=shape, target=target)


def burst_word_matrix(vec, docs, types, labels):
    W = vec.transform(docs)
    blocks = [W]
    for lab in labels:
        rows = (types == lab).astype(float)
        blocks.append(sp.diags(rows) @ W)
    return W, sp.hstack(blocks, format="csr")


def cross_fit_rows(albums, cfg, seed=0):
    """Key-model rows of every album, built with upstream models that did not see it, plus the
    upstream models trained on all albums."""
    rng = np.random.default_rng(seed)
    rows = [None] * len(albums)
    for test in groups_of(albums, cfg["inner_folds"], seed + 5):
        tr = [albums[i] for i in range(len(albums)) if i not in test]
        up = fit_upstream(tr, cfg, rng)
        for i in test:
            rows[i] = highlight_rows(up, albums[i])
        log("  inner fold done", test)
    rows = [r for r in rows if r is not None]
    m = fit_upstream(albums, cfg, rng)
    return rows, m


def fit_key_stage(rows, m, cfg, seed=0):
    key_params = dict(HGB, **cfg.get("key_hgb", {}))
    F = np.vstack([r["feats"] for r in rows]); y = np.concatenate([r["key"] for r in rows])
    m["key_model"] = HistGradientBoostingClassifier(**key_params, categorical_features=core.KEY_CATEGORICAL).fit(F, y)
    m["quota_model"] = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=200, max_leaf_nodes=31,
                                                     min_samples_leaf=20, random_state=0).fit(
        np.vstack([r["shape"] for r in rows]), np.concatenate([r["target"] for r in rows]))
    # burst model on out-of-album key probabilities
    p_oof = [None] * len(rows)
    for test in groups_of(rows, 5, seed + 9):
        tr = [i for i in range(len(rows)) if i not in test]
        hgb = HistGradientBoostingClassifier(**key_params, categorical_features=core.KEY_CATEGORICAL).fit(
            np.vstack([rows[i]["feats"] for i in tr]), np.concatenate([rows[i]["key"] for i in tr]))
        for i in test:
            p_oof[i] = hgb.predict_proba(rows[i]["feats"])[:, 1]
    numeric, docs, types, target = [], [], [], []
    for r, p in zip(rows, p_oof):
        nu, do, ty = core.burst_evidence(r["stream"], r["burst"], r["scores"], p, r["types"])
        first = np.r_[0, np.flatnonzero(r["burst"][1:] != r["burst"][:-1]) + 1]
        has_key = np.maximum.reduceat(r["key"].astype(int), first)
        numeric.append(nu); docs.append(do); types.append(ty); target.append(has_key)
    numeric, docs, types, target = np.vstack(numeric), np.concatenate(docs), np.concatenate(types), np.concatenate(target)
    center, scale = numeric.mean(0), numeric.std(0) + 1e-9
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, binary=True).fit(docs)
    labels = sorted(set(types))
    W, Wt = burst_word_matrix(vec, docs, types, labels)
    Xb = sp.hstack([sp.csr_matrix((numeric - center) / scale), Wt], format="csr")
    lr = LogisticRegression(C=cfg["C_burst"], max_iter=5000).fit(Xb, target)
    coef = lr.coef_.ravel(); k = numeric.shape[1]; V = W.shape[1]
    m["burst_model"] = dict(words=vec, center=center, scale=scale, numeric=coef[:k], shared=coef[k:k + V],
                            by_type={lab: coef[k + V * (j + 1):k + V * (j + 2)] for j, lab in enumerate(labels)})
    return m


def fit_highlight_stage(albums, cfg, seed=0, cache=None):
    if cache is not None and Path(cache).exists():
        rows, m = pickle.load(open(cache, "rb"))
    else:
        rows, m = cross_fit_rows(albums, cfg, seed)
        if cache is not None:
            pickle.dump((rows, m), open(cache, "wb"))
    return fit_key_stage(rows, dict(m), cfg, seed)


# ------------------------------------------------------------------ CV / final
FOLDS = np.array_split(np.random.default_rng(7).permutation(40), 5)


def cv(cfg, folds=range(5), tag="rebuild"):
    albums = load_albums()
    res = []
    for k in folds:
        test = set(FOLDS[k].tolist())
        tr = [a for i, a in enumerate(albums) if i not in test]
        t0 = time.time()
        m = fit_highlight_stage(tr, cfg, cache=HERE / f"rows_{os.environ.get('ROWS', 'base')}_fold{k}.pkl")
        log(f"fold {k} trained in {time.time() - t0:.0f}s")
        pipe = core.SolutionPipeline(m)
        for i in sorted(test):
            a = albums[i]
            t1 = time.time()
            out = pipe.process_album(a["raw"][INPUT_COLUMNS].copy())
            sc = score_album(out, a["raw"])
            res.append(dict(album=a["name"], fold=k, time=time.time() - t1, **{kk: 100 * v for kk, v in sc.items()}))
            log(a["name"], {kk: round(100 * v, 2) for kk, v in sc.items()})
        joblib.dump(m, HERE / f"cv_{tag}_fold{k}.joblib")
        pd.DataFrame(res).to_csv(HERE / f"cv_{tag}.tsv", sep="\t", index=False)
    r = pd.DataFrame(res)
    print(r[["story_type", "segmentation", "highlights", "total"]].mean().round(3).to_dict(), "max time", r.time.max().round(2))
    return r


def final(cfg):
    albums = load_albums()
    m = fit_highlight_stage(albums, cfg)
    out = HERE / "out" / "pipeline_data"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(m, out / "models.joblib", compress=3)
    log("saved", out / "models.joblib")


if __name__ == "__main__":
    cfg = dict(CFG, **json.loads(os.environ.get("CFG", "{}")))
    what = sys.argv[1]
    if what == "cv":
        folds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else range(5)
        cv(cfg, folds, os.environ.get("TAG", "rebuild"))
    elif what == "final":
        final(cfg)
