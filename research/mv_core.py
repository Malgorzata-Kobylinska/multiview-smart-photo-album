"""MultiView core pipeline (team copy of the 87.5 inference code, used here for its feature functions).


The album is sorted by time and processed in four stages:

1. ``parse_album``  flattens the Caption JSON and derives temporal, spatial and burst context.
2. Noise           a text model scores every photo; gradient boosting combines that score with
                   the photo's temporal and spatial neighbourhood and marks Noise photos.
3. Stories         a boundary model decides, for each pair of consecutive kept photos, whether a
                   new story starts between them; one linear classifier per activity types each story
                   from its pooled words, character n-grams, size, time and mix of places.
4. Highlights      a caption classifier and pairwise rankers score each shot. A boosted model
                   combines their predictions with burst and story context. A count model sets
                   the expected highlights per story. Conditioning on this count provides photo
                   inclusion probabilities for an album-level F1 decision.

``train.py`` builds the training rows with the feature functions below and trains the highlight
stage on stories predicted by held-out upstream models, as it will see them at inference.

Third-party components (imported at inference; no pre-trained models or external data are used,
every model is trained from scratch on the provided training albums):
    NumPy 2.5.4         https://numpy.org                   BSD-3-Clause
    pandas 3.1.0        https://pandas.pydata.org           BSD-3-Clause
    scikit-learn 1.9.1  https://scikit-learn.org            BSD-3-Clause
    SciPy 1.18.1        https://scipy.org                   BSD-3-Clause
    joblib 1.6.0        https://joblib.readthedocs.io       BSD-3-Clause
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # the evaluation machine has a single core

import json
import logging
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize

DATA = Path(__file__).parent / "pipeline_data"
NOISE, NO_TYPE, KEY, NO_KEY = "Noise", "-", "Y", "-"
TYPE_SVD_WEIGHT = 0.5
SESSION_GAP = 1800.0  # seconds; longer pauses almost always separate stories
NO_GAP = 1e6  # stands in for the missing gap before the first / after the last photo
EARTH_KM = 6371.0
CONTEXT_WEIGHT = 0.2  # weight of a story's context block next to its unit-length text vector

VARIANTS = ("Tilted view of", "Blurred view of", "Close view of", "Wider view of", "Second shot of")
VARIANT_RE = re.compile(r"^(%s) " % "|".join(VARIANTS))
FIRST_TAG_RE = re.compile(r"<([A-Za-z]+)\d*>")
FIRST_ENTITY_RE = re.compile(r"<[A-Za-z]+\d*>(.*?)</")
TAG_RE = re.compile(r"</?[A-Za-z]+\d*>")


def _caption(text) -> dict:
    try:
        caption = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return caption if isinstance(caption, dict) else {}


def _section(caption: dict, name: str) -> dict:
    section = caption.get(name)
    return section if isinstance(section, dict) else {}


def _text(value) -> str:
    """A caption field as text; null, numbers and nested values count as empty."""
    return value if isinstance(value, str) else ""


def _words(value) -> str:
    """All values of a nested caption field as plain words."""
    if isinstance(value, dict):
        return " ".join(_words(v) for v in value.values())
    return str(value)


def _shift_back(values: np.ndarray, fill: float) -> np.ndarray:
    """values[i + 1] for every i, ``fill`` for the last element."""
    return np.append(values[1:], fill)[: len(values)]


def _log_gaps(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log(1 + seconds) since the previous and until the next photo."""
    gap = np.diff(t, prepend=t[:1] - NO_GAP)
    return np.log1p(gap), np.log1p(_shift_back(gap, NO_GAP))


def _steps_km(frame: pd.DataFrame) -> np.ndarray:
    """Distance from the previous photo (0 for the first)."""
    lat, lng = np.radians(frame["lat"].to_numpy(float)), np.radians(frame["lng"].to_numpy(float))
    return EARTH_KM * np.hypot(np.diff(lat, prepend=lat[:1]), np.diff(lng, prepend=lng[:1]) * np.cos(lat))


def parse_album(album: pd.DataFrame) -> pd.DataFrame:
    """Copy of the album sorted by time, with parsed caption fields and per-photo context.

    A photo without a usable timestamp takes the time of the photo before it in the input (of the
    next one if it comes first), so the sort places it right after (before) that photo. A photo
    without a recognisable subject forms a burst of its own.
    """
    frame = album.reset_index(drop=True)
    for column in ("event_id", "timestamp", "Labels", "POI", "POI_cat", "AOI", "AOI_cat", "district", "Caption"):
        frame[column] = frame[column].fillna("").astype(str) if column in frame else ""
    for column in ("lat", "lng"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0) if column in frame else 0.0
    time = pd.to_datetime(frame["timestamp"], utc=True, format="ISO8601", errors="coerce")
    seconds = (time - pd.Timestamp("2000-01-01", tz="UTC")).dt.total_seconds()
    frame["t"] = seconds.ffill().bfill().fillna(0.0).to_numpy()
    # wall-clock time: the "YYYY-MM-DDTHH:MM:SS" prefix, before fractions and the UTC offset
    frame["local_time"] = pd.to_datetime(frame["timestamp"].str[:19], format="ISO8601", errors="coerce")
    frame = frame.sort_values(["t", "event_id"], kind="stable").reset_index(drop=True)

    captions = frame["Caption"].map(_caption)
    title = captions.map(lambda c: _text(c.get("<TITLE>")))
    gist = captions.map(lambda c: _text(c.get("<GIST>")))
    entity = gist.str.extract(FIRST_ENTITY_RE)[0].fillna("")
    frame["lower_entity"] = entity.str[:1].str.islower().astype(float)  # templated caption
    frame["album_style"] = 1.0 - frame["lower_entity"].mean()  # share of hand-written captions
    # identical across a burst of shots: the entity of a templated caption (its title is abridged
    # after a variant prefix), the title of a hand-written one
    subject = entity.where(frame["lower_entity"] > 0, title.str.replace(VARIANT_RE, "", regex=True))
    frame["subject"] = subject.mask(subject.str.strip() == "", "#" + frame.index.astype(str))
    frame["first_tag"] = gist.str.extract(FIRST_TAG_RE)[0].fillna("")
    frame["title"] = title
    frame["last_clause"] = gist.str.rstrip(".").str.rsplit(", ", n=1).str[-1]
    frame["variant"] = title.str.extract(VARIANT_RE)[0].map({v: i + 1 for i, v in enumerate(VARIANTS)}).fillna(0)
    frame["gist_len"] = gist.str.len()
    entities = captions.map(lambda c: _section(c, "<MAIN_ENTITY>"))
    frame["n_entities"] = entities.map(len)
    frame["location"] = captions.map(lambda c: _text(_section(c, "<SCENE>").get("location")))
    frame["caption_text"] = title + " " + gist.str.replace(TAG_RE, " ", regex=True)
    frame["context_text"] = frame["caption_text"] + " " + entities.map(_words)

    frame["story_text"] = (frame["context_text"] + " " +
                           captions.map(lambda c: _words(_section(c, "<REST_ENTITY>"))) + " " +
                           captions.map(lambda c: _words(_section(c, "<SCENE>"))) + " " +
                           frame["POI"] + " " + frame["AOI"] + " " + frame["POI_cat"] + " " +
                           frame["AOI_cat"] + " " + frame["Labels"])
    frame["gap_prev"], frame["gap_next"] = _log_gaps(frame["t"].to_numpy())
    for column in ("POI", "POI_cat", "location"):
        frame[f"same_{column}_prev"] = (frame[column] == frame[column].shift(1)).astype(float)
        frame[f"same_{column}_next"] = (frame[column] == frame[column].shift(-1)).astype(float)
    step = _steps_km(frame)
    frame["dist_prev"], frame["dist_next"] = step, _shift_back(step, 0.0)

    session = (frame["gap_prev"] > np.log1p(SESSION_GAP)).cumsum()
    frame["session_size"] = frame.groupby(session)["t"].transform("size")
    frame["session_pos"] = frame.groupby(session).cumcount() / frame["session_size"]
    frame["session_poi_share"] = frame.groupby([session, frame["POI"]])["t"].transform("size") / frame["session_size"]
    return frame


def encode(values, vocabulary: list) -> np.ndarray:
    """Integer codes of a categorical column; unseen categories become missing values."""
    return pd.Series(values).map({v: i for i, v in enumerate(vocabulary)}).astype(float).to_numpy()


def neighbour_mean(values: np.ndarray, radius: int = 3) -> np.ndarray:
    """Mean of the values up to ``radius`` positions away, the value itself excluded."""
    padded = np.pad(values.astype(float), radius, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1).copy()
    windows[:, radius] = np.nan
    return np.nanmean(windows, axis=1) if len(values) > 1 else np.full(len(values), np.nan)


NOISE_COLUMNS = [
    "lower_entity", "album_style", "gap_prev", "gap_next", "dist_prev", "dist_next",
    "same_POI_prev", "same_POI_next", "same_POI_cat_prev", "same_POI_cat_next",
    "same_location_prev", "same_location_next", "session_size", "session_pos", "session_poi_share",
]
NOISE_CATEGORICAL = [len(NOISE_COLUMNS) + 2, len(NOISE_COLUMNS) + 3]


def noise_features(frame: pd.DataFrame, text_score: np.ndarray, vocab: dict) -> np.ndarray:
    """Noise-model features: the photo's text score, its neighbours' scores and its context."""
    return np.column_stack([
        frame[NOISE_COLUMNS].to_numpy(float), text_score, neighbour_mean(text_score),
        encode(frame["Labels"], vocab["Labels"]), encode(frame["POI_cat"], vocab["POI_cat"]),
    ])


def content_shift(text: sp.csr_matrix, radius: int = 4) -> np.ndarray:
    """1 - cosine similarity between the mean text of the photos before and from each photo on."""
    n = text.shape[0]
    radius = min(radius, n - 1)  # offsets beyond the stream add nothing
    if radius < 1:
        return np.ones(n)
    before = sp.diags([1.0] * radius, list(range(-radius, 0)), shape=(n, n)) @ text
    after = sp.diags([1.0] * radius, list(range(radius)), shape=(n, n)) @ text
    return 1.0 - np.asarray(normalize(before).multiply(normalize(after)).sum(axis=1)).ravel()


def boundary_features(stream: pd.DataFrame, text: sp.csr_matrix, noise_proba: np.ndarray) -> np.ndarray:
    """Features of the transition into each photo of the photos kept as non-noise (row 0 is unused)."""
    gap_prev, _ = _log_gaps(stream["t"].to_numpy())
    same = [(stream[c] == stream[c].shift(1)).to_numpy(float) for c in ("POI", "POI_cat", "AOI", "district", "location", "Labels")]
    return np.column_stack([gap_prev, _steps_km(stream), *same, content_shift(text), stream["album_style"].to_numpy(float),
                            noise_proba, np.roll(noise_proba, 1)])


def _one_hot(values: np.ndarray, size: int) -> np.ndarray:
    """One column per value 0 .. size-1; values outside that range give an all-zero row."""
    rows = np.flatnonzero((values >= 0) & (values < size))
    out = np.zeros((len(values), size))
    out[rows, values[rows]] = 1.0
    return out


def _shares(codes: np.ndarray, values: pd.Series, vocabulary: list) -> np.ndarray:
    """Share of each category among the photos of every story (rows ordered by story code)."""
    index, counts = encode(values, vocabulary), np.zeros((codes.max() + 1, len(vocabulary)))
    known = ~np.isnan(index)
    np.add.at(counts, (codes[known], index[known].astype(int)), 1.0)
    return counts / np.bincount(codes)[:, None]


def story_features(stream: pd.DataFrame, story: np.ndarray, text: sp.csr_matrix, vocab: dict) -> sp.csr_matrix:
    """Story-type features (rows ordered by story code): the pooled photo text of each story, plus
    a down-weighted block with its size, month and time of day and its mix of places and labels.
    """
    codes = pd.factorize(story, sort=True)[0]
    pooling = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))))
    start = stream["local_time"].iloc[np.unique(codes, return_index=True)[1]]
    context = np.hstack([
        _one_hot(np.round(2 * np.log(np.bincount(codes))).astype(int), 11),
        _one_hot(start.dt.month.fillna(0).to_numpy(int) - 1, 12),
        _one_hot(start.dt.hour.fillna(-3).to_numpy(int) // 3, 8),
        *[_shares(codes, stream[column], vocab[column]) for column in ("POI_cat", "AOI_cat", "Labels")],
    ])
    return sp.hstack([normalize(pooling @ text), CONTEXT_WEIGHT * sp.csr_matrix(context)], format="csr")


def story_documents(stream: pd.DataFrame, story: np.ndarray) -> pd.Series:
    """One document per story. An identical photo description contributes only once."""
    return stream["story_text"].groupby(story, sort=True).agg(lambda texts: " ".join(dict.fromkeys(texts)))


def burst_ids(story: np.ndarray, stream: pd.DataFrame, variations: frozenset) -> np.ndarray:
    """Consecutive shots of one subject inside a story form a burst.

    The first templated caption of a burst has no variation clause ("..., the subject smiles"),
    so such a caption starts a new burst even when the previous burst showed the same subject.
    """
    subject = stream["subject"].to_numpy()
    first_shot = ((stream["lower_entity"] > 0) & ~stream["last_clause"].isin(variations)).to_numpy()
    new = np.ones(len(story), dtype=bool)
    new[1:] = (story[1:] != story[:-1]) | (subject[1:] != subject[:-1]) | first_shot[1:]
    return np.cumsum(new)


def shot_layout(story: np.ndarray, burst: np.ndarray) -> pd.DataFrame:
    """Size of the story and the burst of every shot, and where the shot and its burst sit in them."""
    f = pd.DataFrame({"story": story, "burst": burst})
    by_story, by_burst = f.groupby("story"), f.groupby("burst")
    f["n"] = by_story["burst"].transform("size")
    f["story_pos"] = by_story.cumcount() / f["n"]
    f["bsize"] = by_burst["burst"].transform("size")
    f["bpos"] = by_burst.cumcount()
    f["brev"] = f["bsize"] - 1 - f["bpos"]
    first_burst = by_story["burst"].transform("min")  # burst ids run on through the stories
    f["burst_index"] = f["burst"] - first_burst
    f["n_bursts"] = by_story["burst"].transform("max") - first_burst + 1
    f["burst_index_rev"] = f["n_bursts"] - 1 - f["burst_index"]
    f["bsize_rank"] = by_story["bsize"].rank(ascending=False, method="dense")
    f["bsize_rel"] = f["bsize"] / by_story["bsize"].transform("max")
    return f


def ranking_matrix(vectorizer, stream: pd.DataFrame, layout: pd.DataFrame) -> sp.csr_matrix:
    """Ranker inputs: which words and character n-grams the title and gist contain, the shot's
    relative position in its burst, the burst's in its story, and a flag for single-shot bursts.
    """
    position = np.column_stack([
        layout["bpos"] / np.maximum(layout["bsize"] - 1, 1),
        layout["burst_index"] / np.maximum(layout["n_bursts"] - 1, 1),
        layout["bsize"] == 1,
    ]).astype(float)
    return sp.hstack([vectorizer.transform(stream["caption_text"]), sp.csr_matrix(position)], format="csr")


def key_scores(m: dict, stream: pd.DataFrame, layout: pd.DataFrame) -> np.ndarray:
    """Score each shot with the caption and preference models.

    The text-only within-burst score omits the three position columns of the ranking matrix.
    Column order matches KEY_SCORES.
    """
    X = ranking_matrix(m["key_vectorizer"], stream, layout)
    return np.column_stack([
        m["key_text"].predict_proba(stream["caption_text"])[:, 1],
        X @ m["key_rankers"][:, :1],
        X[:, :-3] @ m["key_rankers"][:-3, :1],
        X @ m["key_rankers"][:, 1:],
    ])


KEY_SCORES = ["p", "within", "within_text", "across", "ordinary"]
# Story-relative rank, mean/max differences, quota-cut margin and same-title rank.
# The conditional burst scorer uses the original four shot evidence channels.
BURST_SCORE_INDICES = [KEY_SCORES.index(name) for name in ("p", "within", "across", "ordinary")]
KEY_BURST_PARTS = ("srank", "smean_diff", "smax_diff", "cmargin", "trank")
KEY_BURST_COLUMNS = ["title_bursts", *(f"{s}_{p}" for s in KEY_SCORES for p in KEY_BURST_PARTS), "over_quota"]
KEY_COLUMNS = [
    *KEY_SCORES, *(f"{score}_{part}" for score in KEY_SCORES for part in ("margin", "rank", "max")),
    "prev_p", "next_p", "p_mean", "within_share", *KEY_BURST_COLUMNS,
    "n", "story_pos", "bsize", "bpos", "brev", "burst_index", "n_bursts", "burst_index_rev", "bsize_rank", "bsize_rel",
]
KEY_PHOTO_COLUMNS = ["gap_prev", "gap_next", "variant", "lower_entity", "album_style", "gist_len", "n_entities"]
KEY_CATEGORICAL = [len(KEY_COLUMNS) + len(KEY_PHOTO_COLUMNS) + i for i in range(3)]


def key_features(stream: pd.DataFrame, layout: pd.DataFrame, scores: np.ndarray,
                 story_type: np.ndarray, vocab: dict) -> np.ndarray:
    """Highlight-model features of the story photos in ``stream`` (time order).

    ``scores`` has one column per KEY_SCORES entry. Each score of a shot is compared with the best
    other shot of its burst (``margin``). A burst is represented by the shot the burst ranker
    prefers: for every score, bursts are ranked and centred inside their story, measured against
    the burst at the usual quota of one key photo per ten photos, and ranked among bursts whose
    best shots share a title, because a story never has two key photos with one title.
    """
    f = layout.assign(title=stream["title"].to_numpy(), **dict(zip(KEY_SCORES, scores.T)))
    by_burst = f.groupby("burst")
    for score in KEY_SCORES:
        f[f"{score}_rank"] = by_burst[score].rank(ascending=False, method="first")
        f[f"{score}_max"] = by_burst[score].transform("max")
        runner_up = f[score].where(f[f"{score}_rank"] == 2).groupby(f["burst"]).transform("max")
        f[f"{score}_margin"] = f[score] - np.where(f[f"{score}_rank"] == 1, runner_up, f[f"{score}_max"])
    f["prev_p"], f["next_p"], f["p_mean"] = by_burst["p"].shift(1), by_burst["p"].shift(-1), by_burst["p"].transform("mean")
    odds = np.exp(f["within"] - f["within_max"])
    f["within_share"] = odds / odds.groupby(f["burst"]).transform("sum")

    best = f[f["within_rank"] == 1].set_index("burst").copy()
    by_story, by_title = best.groupby("story"), best.groupby(["story", "title"])
    quota = np.maximum(1, np.round(best["n"] / 10))
    best["title_bursts"] = by_title["across_max"].transform("size")
    for score in KEY_SCORES:
        mc = f"{score}_max"
        best[f"{score}_srank"] = by_story[mc].rank(ascending=False, method="first")
        best[f"{score}_smean_diff"] = best[mc] - by_story[mc].transform("mean")
        best[f"{score}_smax_diff"] = best[mc] - by_story[mc].transform("max")
        cut = best[mc].where(best[f"{score}_srank"] <= quota).groupby(best["story"]).transform("min")
        best[f"{score}_cmargin"] = best[mc] - cut
        best[f"{score}_trank"] = by_title[mc].rank(ascending=False, method="first")
    best["over_quota"] = best["across_srank"] - quota
    f = f.join(best[KEY_BURST_COLUMNS], on="burst")
    return np.column_stack([
        f[KEY_COLUMNS].to_numpy(float), stream[KEY_PHOTO_COLUMNS].to_numpy(float),
        encode(stream["Labels"], vocab["Labels"]), encode(story_type, vocab["story_type"]),
        encode(stream["first_tag"], vocab["first_tag"]),
    ])


def story_shape(story: np.ndarray, burst: np.ndarray, lower_entity: pd.Series) -> np.ndarray:
    """Quota-model features (rows ordered by story code): photos, bursts and templated-caption share."""
    by_story = pd.DataFrame({"burst": burst, "lower": lower_entity.to_numpy()}).groupby(story, sort=True)
    return np.column_stack([by_story.size(), by_story["burst"].nunique(), by_story["lower"].mean()])


def burst_inclusion(log_odds: np.ndarray, count: int) -> np.ndarray:
    """Marginal probability of each burst given exactly count selected bursts in the story."""
    n = len(log_odds)
    if count >= n:
        return np.ones(n)
    # Prefix and suffix elementary symmetric polynomials in log space. To include a burst,
    # choose the other count - 1 bursts from the two sides of it.
    prefix = np.full((n + 1, count + 1), -np.inf)
    prefix[:, 0] = 0.0
    for i, weight in enumerate(log_odds):
        prefix[i + 1, 1:] = np.logaddexp(prefix[i, 1:], weight + prefix[i, :-1])
    suffix = np.full(count, -np.inf)
    suffix[0] = 0.0
    inclusion = np.empty(n)
    for i in reversed(range(n)):
        others = np.logaddexp.reduce(prefix[i, :count] + suffix[::-1])
        inclusion[i] = np.exp(log_odds[i] + others - prefix[n, count])
        suffix[1:] = np.logaddexp(suffix[1:], log_odds[i] + suffix[:-1])
    return inclusion


def burst_evidence(stream: pd.DataFrame, burst: np.ndarray, scores: np.ndarray, p: np.ndarray,
                   types: np.ndarray) -> tuple:
    """One row per contiguous burst, in chronological order."""
    first = np.r_[0, np.flatnonzero(burst[1:] != burst[:-1]) + 1]
    p = np.clip(p, 1e-8, 1 - 1e-8)
    peak = np.maximum.reduceat(p, first)
    size = np.diff(np.r_[first, len(p)])
    log_odds = np.log(np.add.reduceat(p / (1 - p), first))
    numeric = np.column_stack([log_odds, np.log(peak / (1 - peak)), np.log(size),
                               np.maximum.reduceat(scores[:, BURST_SCORE_INDICES], first, axis=0)])
    docs = stream["caption_text"].groupby(burst, sort=False).agg(lambda s: " . ".join(dict.fromkeys(s))).to_numpy()
    return numeric, docs, types[first]


def burst_priorities(model: dict, evidence: tuple) -> np.ndarray:
    """Geometric-mean blend of summed shot odds and the conditional model's burst weights."""
    numeric, docs, types = evidence
    weight = ((numeric - model["center"]) / model["scale"]) @ model["numeric"]
    words = model["words"].transform(docs)
    weight += words @ model["shared"]
    for label in np.unique(types):
        coef = model["by_type"].get(label)
        if coef is not None:
            rows = np.flatnonzero(types == label)
            weight[rows] += words[rows] @ coef
    return (weight + numeric[:, 0]) / 2


def select_keys(story: np.ndarray, burst: np.ndarray, proba: np.ndarray, quota: np.ndarray,
                burst_logw: np.ndarray | None = None) -> np.ndarray:
    """Estimate photo inclusion under the story quota and maximize plug-in F1 over the album."""
    inclusion = np.zeros(len(story))
    burst_code = pd.factorize(burst)[0] if burst_logw is not None else None
    for rows, size in zip(pd.Series(story).groupby(story, sort=True).indices.values(), quota):
        group = pd.factorize(burst[rows])[0]
        p = np.clip(proba[rows], 1e-8, 1 - 1e-8)
        if burst_logw is None:
            weights = np.log(np.bincount(group, weights=p / (1 - p)))
        else:
            weights = burst_logw[pd.unique(burst_code[rows])]
        burst_p = burst_inclusion(weights, max(1, round(float(size))))
        share = p ** 1.5
        inclusion[rows] = burst_p[group] * share / np.bincount(group, weights=share)[group]
    order = np.argsort(-inclusion, kind="stable")
    expected = inclusion.sum()
    best_n = 1 + np.argmax(np.cumsum(inclusion[order]) / (np.arange(1, len(order) + 1) + expected))
    chosen = np.zeros(len(story), dtype=bool)
    chosen[order[:best_n]] = True
    return chosen


class SolutionPipeline:
    def __init__(self, models: dict | None = None):
        self.m = models if models is not None else joblib.load(DATA / "models.joblib")
        self.fallback_type = self.m.get("fallback_type", NO_TYPE)
        self.fallbacks = 0  # albums answered by the fallback; validation expects none

    def process_album(self, album: pd.DataFrame) -> pd.DataFrame:
        out = album.copy()
        try:
            labels = self.predict(album)
        except Exception:  # a crash would void the album: fall back to one story without highlights
            logging.getLogger(__name__).exception("album of %d photos fell back", len(album))
            self.fallbacks += 1
            labels = pd.DataFrame({"story_id": "story_1", "story_type": self.fallback_type, "key_photo": NO_KEY}, index=album.index)
        for column in labels:
            out[column] = labels[column].to_numpy()
        return out

    def predict(self, album: pd.DataFrame) -> pd.DataFrame:
        """story_id, story_type and key_photo for every row of ``album`` (same index)."""
        frame = parse_album(album.assign(_row=np.arange(len(album))))
        labels = pd.DataFrame({"story_id": NOISE, "story_type": NO_TYPE, "key_photo": NO_KEY}, index=frame["_row"].to_numpy())
        story, types = self.stories(frame)
        kept = np.flatnonzero(story)
        if len(kept):
            chosen = self.highlights(frame.iloc[kept].reset_index(drop=True), story[kept], types[kept])
            labels.iloc[kept] = np.column_stack([[f"story_{s}" for s in story[kept]], types[kept], np.where(chosen, KEY, NO_KEY)])
        return labels.sort_index().set_axis(album.index)

    def stories(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Story number (1, 2, ...; 0 for noise) and story type of every photo of a parsed album."""
        m = self.m
        story, types = np.zeros(len(frame), dtype=int), np.full(len(frame), NO_TYPE, dtype=object)
        if len(frame):
            context = m["context_vectorizer"].transform(frame["context_text"])
            story = self.segment(frame, context)
            kept = np.flatnonzero(story)
            if len(kept):
                base_features = story_features(frame.iloc[kept].reset_index(drop=True), story[kept], context[kept], m["vocab"])
                docs = story_documents(frame.iloc[kept], story[kept])
                char_features = m["type_chars"].transform(docs)
                features = sp.hstack([base_features, char_features], format="csr")
                model = m["type_model"]
                scores = features @ model.weights.T + model.bias
                if "type_svd_model" in m:
                    svd_model = m["type_svd_model"]
                    wc = sp.hstack([m["type_words"].transform(docs), char_features], format="csr")
                    latent = normalize(wc @ svd_model.components.astype(np.float32).T)
                    ctx_block = base_features[:, context.shape[1]:].toarray()
                    svd_scores = np.hstack([latent, ctx_block]) @ svd_model.weights.T + svd_model.bias
                    scores = (scores / np.maximum(scores.std(axis=1, keepdims=True), 1e-6)
                              + TYPE_SVD_WEIGHT * svd_scores / np.maximum(svd_scores.std(axis=1, keepdims=True), 1e-6))
                predicted = model.classes_[np.argmax(scores, axis=1)]
                types[kept] = predicted[pd.factorize(story[kept], sort=True)[0]]
        return story, types

    def noise_proba(self, frame: pd.DataFrame, context: sp.csr_matrix) -> np.ndarray:
        """Probability that each photo is noise."""
        text_score = self.m["noise_text"].predict_proba(context)[:, 1]
        return self.m["noise_model"].predict_proba(noise_features(frame, text_score, self.m["vocab"]))[:, 1]

    def segment(self, frame: pd.DataFrame, context: sp.csr_matrix) -> np.ndarray:
        """Story number of every photo (1, 2, ...), 0 for noise."""
        m = self.m
        noise_proba = self.noise_proba(frame, context)
        kept = np.flatnonzero(noise_proba <= m["noise_threshold"])
        story = np.zeros(len(frame), dtype=int)
        if len(kept):
            stream = frame.iloc[kept].reset_index(drop=True)
            # longer than any pause between kept photos of one training story
            cut = np.diff(stream["t"].to_numpy(), prepend=-np.inf) > m["max_story_gap"]
            if len(kept) > 1:
                features = boundary_features(stream, context[kept], noise_proba[kept])[1:]
                cut[1:] |= m["boundary_model"].predict_proba(features)[:, 1] > 0.5
            story[kept] = np.cumsum(cut)
            story[np.bincount(story)[story] < m["min_story_size"]] = 0  # fragments too small to be a story
        return story

    def highlights(self, stream: pd.DataFrame, story: np.ndarray, types: np.ndarray) -> np.ndarray:
        """Boolean key-photo mask over the story photos in ``stream``."""
        m = self.m
        burst = burst_ids(story, stream, m["variations"])
        layout = shot_layout(story, burst)
        scores = key_scores(m, stream, layout)
        features = key_features(stream, layout, scores, types, m["vocab"])
        key_proba = m["key_model"].predict_proba(features)[:, 1]
        quota = m["quota_scale"] * m["quota_model"].predict(story_shape(story, burst, stream["lower_entity"]))
        weights = None
        if "burst_model" in m:
            evidence = burst_evidence(stream, burst, scores, key_proba, types)
            weights = burst_priorities(m["burst_model"], evidence)
        return select_keys(story, burst, key_proba, quota, weights)
