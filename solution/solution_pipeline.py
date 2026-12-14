"""Story segmentation, story typing and highlight selection for one photo album.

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

The event categorizer includes sentence-transformers/all-MiniLM-L6-v2, revision
1110a243fdf4706b3f48f1d95db1a4f5529b4d41, under the Apache License 2.0.
Source: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
The event encoder was fine-tuned for story categorization on the supplied training
albums, exported to ONNX and quantized to 8 bits for CPU inference. It is included
locally as pipeline_data/event_encoder.onnx.xz. The corresponding credit and license
are in pipeline_data/event_credit.json and pipeline_data/event_encoder_APACHE_LICENSE.txt.
Inference does not download the model or use a network connection.

Third-party runtime libraries:
    NumPy 2.5.4         https://numpy.org                   BSD-3-Clause
    pandas 3.1.0        https://pandas.pydata.org           BSD-3-Clause
    scikit-learn 1.9.1  https://scikit-learn.org            BSD-3-Clause
    SciPy 1.18.1        https://scipy.org                   BSD-3-Clause
    joblib 1.6.0        https://joblib.readthedocs.io       BSD-3-Clause
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # the evaluation machine has a single core

import json
import lzma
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
            weight[rows] += 2.0666666666666664 * (words[rows] @ coef)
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
            stream = frame.iloc[kept].reset_index(drop=True)
            chosen = self.highlights(stream, story[kept], types[kept], self._legacy_votes(album))
            story, types = self.refine_story_cuts(album, frame, story, types)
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

    def highlights(self, stream: pd.DataFrame, story: np.ndarray, types: np.ndarray, legacy_votes=None) -> np.ndarray:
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
        if weights is None:
            return select_keys(story, burst, key_proba, quota, weights)
        return select_phase_keys(story, burst, key_proba, quota, weights, stream, legacy_votes)


def _scene_photo_marginals(story, burst, probability, quota, burst_logw):
    """Calculate the inclusion probability of every photo."""
    photo = np.clip(probability, 1e-8, 1 - 1e-8)
    inclusion = np.zeros(len(story))
    for rows, size in zip(pd.Series(story).groupby(story, sort=True).indices.values(), quota):
        groups, inverse = np.unique(burst[rows], return_inverse=True)
        p = photo[rows]
        log_odds = np.log(np.bincount(inverse, weights=p / (1 - p)))
        # The stored burst score averages the caption model and the raw burst odds.
        # This blend gives the caption component more weight.
        weights = 1.5 * burst_logw[groups - 1] - .5 * log_odds
        count = max(1., float(size))
        low = int(count)
        fraction = count - low
        marginal = burst_inclusion(weights, low)
        if fraction:
            marginal = ((1 - fraction) * marginal
                        + fraction * burst_inclusion(weights, low + 1))
        inclusion[rows] = marginal[inverse] * p / np.bincount(inverse, weights=p)[inverse]

    return inclusion

def _scene_key_choice(inclusion, story, burst, titles, votes=None):
    used_bursts = set()
    used_titles = set()
    candidates = []
    for row in np.argsort(-inclusion, kind="stable"):
        title = titles[row].strip().casefold()
        title_group = (story[row], title)
        if burst[row] in used_bursts or (title and title_group in used_titles):
            continue
        used_bursts.add(burst[row])
        if title:
            used_titles.add(title_group)
        candidates.append(row)
    chosen = np.zeros(len(story), dtype=bool)
    if candidates:
        expected_count = inclusion.sum()
        cumulative = np.cumsum(inclusion[candidates])
        count = 1 + np.argmax(cumulative / (np.arange(1, len(candidates) + 1) + expected_count))
        if votes is not None:
            candidates = np.asarray(candidates)
            odds = log_odds(inclusion[candidates])
            near = np.clip(1. - np.abs(odds - odds[count - 1]) / 2.8, 0., 1.)
            candidates = candidates[np.argsort(-(odds + .52 * near * votes[candidates]), kind='stable')]
        chosen[candidates[:count]] = True
    return chosen


def select_calibrated_keys(story, burst, probability, quota, burst_logw, titles):
    inclusion = _scene_photo_marginals(story, burst, probability, quota, burst_logw)
    return _scene_key_choice(inclusion, story, burst, titles)


import unicodedata

class _ReviewTokenizer:
    def __init__(self, path):
        self.vocab = {w: i for i, w in enumerate(path.read_text("utf-8").splitlines())}
        self.word_cache = {}
    def token_ids(self,text,max_length=128):
     text=''.join(c for c in unicodedata.normalize('NFD',text.lower()) if unicodedata.category(c)!='Mn')
     pieces=[]
     for word in re.findall(r'[^\W_]+|[^\w\s]|_',text):
      if word in self.word_cache:encoded=self.word_cache[word]
      elif word in self.vocab:encoded=[self.vocab[word]];self.word_cache[word]=encoded
      else:
       encoded=[];start=0
       while start<len(word) and len(word)<=100:
        end=len(word);found=None
        while start<end:
         part=word[start:end] if not start else '##'+word[start:end]
         if part in self.vocab:found=self.vocab[part];break
         end-=1
        if found is None:encoded=[self.vocab['[UNK]']];break
        encoded.append(found);start=end
       if not encoded:encoded=[self.vocab['[UNK]']]
       self.word_cache[word]=encoded
      pieces.extend(encoded)
      if len(pieces)>=max_length-2:break
     return [self.vocab['[CLS]'],*pieces[:max_length-2],self.vocab['[SEP]']]


def original_scores(models, frame, context, groups):
    rows = np.concatenate(groups)
    codes = np.repeat(np.arange(len(groups)), [len(rr) for rr in groups])
    docs = story_documents(frame.iloc[rows], codes)
    base = story_features(frame.iloc[rows].reset_index(drop=True), codes, context[rows], models["vocab"])
    chars = models["type_chars"].transform(docs)
    features = sp.hstack([base, chars], format="csr")
    main = models["type_model"]
    score = np.asarray(features @ main.weights.T + main.bias)
    if "type_svd_model" in models:
        svd = models["type_svd_model"]
        wc = sp.hstack([models["type_words"].transform(docs), chars], format="csr")
        x = normalize(wc @ svd.components.astype(np.float32).T)
        struct = base[:, context.shape[1]:].toarray()
        second = np.hstack([x, struct]) @ svd.weights.T + svd.bias
        score = (score / np.maximum(score.std(1, keepdims=True), 1e-6)
                 + TYPE_SVD_WEIGHT * second / np.maximum(second.std(1, keepdims=True), 1e-6))
    return score


def event_summaries(album,order,records,rows):
 from collections import Counter
 unique=[];seen=set()
 for i in rows:
  title=records[i][0]
  if title not in seen:seen.add(title);unique.append(i)
 selected=[unique[j] for j in np.linspace(0,len(unique)-1,min(16,len(unique))).astype(int)]
 place=album.iloc[order[rows]][['POI_cat','AOI_cat']].fillna('').astype(str)
 category=Counter(place.POI_cat).most_common(1)[0][0]
 prefix='Photos of an event at '+category+'. '
 titles=prefix+'. '.join(records[i][0] for i in selected)
 gists=prefix+'. '.join(' '.join(records[i][1].split()[:20]) for i in selected[::2])
 return titles,gists


def normalize_scores(matrix):
    return (matrix - matrix.mean(1, keepdims=True)) / np.maximum(.5, matrix.std(1, keepdims=True))


def margin(matrix):
    top = np.sort(matrix, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def neural_scores(session, tokenizer, album, order, records, groups):
    texts = []
    for rr in groups:
        title, gist = event_summaries(album, order, records, rr)
        text = tokenizer.token_ids(title + " " + gist, max_length=512)
        if len(text) > 192:
            text = text[:143] + [tokenizer.vocab["[SEP]"]] + text[-48:]
        texts.append(text)
    result = []
    for start in range(0, len(groups), 16):
        x = texts[start:start + 16]
        tokens = np.zeros((len(x), max(map(len, x))), dtype=np.int64)
        for i, ids in enumerate(x):
            tokens[i, :len(ids)] = ids
        mask = (tokens != 0).astype(np.int64)
        result.append(session.run(None, {"input_ids": tokens, "attention_mask": mask})[0])
    return np.vstack(result)


_CalibratedPipeline = SolutionPipeline


class SolutionPipeline(_CalibratedPipeline):
    def __init__(self, models: dict | None = None):
        super().__init__(models)
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.event_session = ort.InferenceSession(
            lzma.decompress((DATA / "event_encoder.onnx.xz").read_bytes()), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.event_tokenizer = _ReviewTokenizer(DATA / "event_vocab.txt")
        encoder_classes = json.loads((DATA / "event_classes.json").read_text(encoding="utf-8"))
        self.event_classes = self.m["type_model"].classes_
        self.event_lookup = [encoder_classes.index(label) for label in self.event_classes]

    def refine_story_cuts(self, album, frame, story, types):
        kept = np.flatnonzero(story)
        if len(kept) < 24:
            return story, types
        context = self.m["context_vectorizer"].transform(frame["context_text"])
        noise = self.noise_proba(frame, context)
        stream = frame.iloc[kept].reset_index(drop=True)
        boundary = np.zeros(len(story))
        feats = boundary_features(stream, context[kept], noise[kept])[1:]
        boundary[kept[1:]] = self.m["boundary_model"].predict_proba(feats)[:, 1]
        gaps = np.zeros(len(story))
        gaps[kept[1:]] = np.diff(stream["t"].to_numpy())
        proposals = []
        for sid in np.unique(story[kept]):
            rows = np.flatnonzero(story == sid)
            interior = rows[12:-11]
            possible = interior[(boundary[interior] >= .15) & (gaps[interior] >= 75.)]
            for cut in possible[np.argsort(-boundary[possible], kind="stable")[:2]]:
                proposals.append((sid, cut, rows))
        if not proposals:
            return story, types
        budget = max(16, int(np.ceil(.012 * len(story))))
        if len(proposals) > budget:
            strongest = np.argsort([-boundary[cut] for _, cut, _ in proposals], kind="stable")[:budget]
            proposals = [proposals[i] for i in np.sort(strongest)]

        children = []
        for _, cut, rows in proposals:
            children.extend([rows[rows < cut], rows[rows >= cut]])
        order = frame["_row"].to_numpy()
        records = [(title, _text(_caption(raw).get("<GIST>")))
                   for title, raw in zip(frame["title"], frame["Caption"])]
        primary = normalize_scores(original_scores(self.m, frame, context, children))
        semantic = normalize_scores(
            neural_scores(self.event_session, self.event_tokenizer, album, order, records, children)
            [:, self.event_lookup]
        )
        primary_type = primary.argmax(1)
        semantic_type = semantic.argmax(1)
        confidence = np.minimum(margin(primary), margin(semantic))
        agreed = (primary_type == semantic_type) & (confidence >= .4)
        latest = int(story.max())
        used = set()
        for index, (sid, _, _) in enumerate(proposals):
            left, right = 2 * index, 2 * index + 1
            if sid in used or not (agreed[left] and agreed[right]):
                continue
            if primary_type[left] == primary_type[right]:
                continue
            latest += 1
            story[children[right]] = latest
            types[children[left]] = self.event_classes[primary_type[left]]
            types[children[right]] = self.event_classes[primary_type[right]]
            used.add(sid)
        return story, types


LOCATION = ('POI', 'POI_cat', 'AOI', 'AOI_cat', 'district', 'location', 'Labels', 'subject')

def describe(frame, text, rows, category):
    clock = frame["t"].to_numpy()
    metadata = [set(frame[column].iloc[rows].str.casefold()) - {""} for column in LOCATION]
    center = np.array([frame["lat"].iloc[rows].mean(), frame["lng"].iloc[rows].mean()])
    stop = frame[["lat", "lng"]].iloc[[rows[0], rows[-1]]].to_numpy(float)
    stats = []
    for rr in (rows, rows[:8], rows[-8:]):
        v = text[rr].sum(axis=0).A1
        indices = np.flatnonzero(v)
        values = v[indices]
        stats.append((indices, values / max(1e-8, float(np.linalg.norm(values)))))
    return dict(rows=rows, kind=category, start=clock[rows[0]], stop=clock[rows[-1]],
                place=metadata, center=center, ends=stop, text=stats)


def dot(left, right):
    _, a, b = np.intersect1d(left[0], right[0], assume_unique=True, return_indices=True)
    return float(left[1][a] @ right[1][b])


def distance(left, right):
    difference = right - left
    return float(111.2 * np.hypot(difference[0], np.cos(np.radians(left[0])) * difference[1]))


def relation(left, right):
    a, b = left["rows"], right["rows"]
    seconds = max(0., right["start"] - left["stop"])
    size_a, size_b = len(a), len(b)
    place = [len(x & y) / max(1, len(x | y)) for x, y in zip(left["place"], right["place"])]
    return [
        np.log1p(seconds), np.log1p(max(0, b[0] - a[-1] - 1)),
        np.log1p(size_a), np.log1p(size_b), min(size_a, size_b) / max(size_a, size_b),
        np.log1p(left["stop"] - left["start"]), np.log1p(right["stop"] - right["start"]),
        np.log1p(distance(left["center"], right["center"])),
        np.log1p(distance(left["ends"][-1], right["ends"][0])),
        float(left["kind"] == right["kind"]),
        dot(left["text"][0], right["text"][0]), dot(left["text"][2], right["text"][1]),
        dot(left["text"][1], right["text"][1]), dot(left["text"][2], right["text"][2]),
        *place,
    ]


def candidates(stories, horizon=7200):
    for j in range(len(stories)):
        for i in range(max(0, j - 4), j):
            elapsed = stories[j]["start"] - stories[i]["stop"]
            if 0 <= elapsed <= horizon:
                yield i, j


def inference_examples(frame, ids, types, text):
    names = pd.unique(ids[ids > 0])
    groups = [np.flatnonzero(ids == label) for label in names]
    docs = [describe(frame, text, rows, types[rows[0]]) for rows in groups]
    pairs, matrix = [], []
    for i, j in candidates(docs):
        a, b = docs[i], docs[j]
        if not (a["kind"] == b["kind"] and min(len(a["rows"]), len(b["rows"])) >= 4):
            continue
        pairs.append((int(names[i]), int(names[j]), j - i, b["start"] - a["stop"], i, j))
        matrix.append(relation(a, b))
    return np.asarray(pairs, float).reshape(-1, 6), np.asarray(matrix, np.float32).reshape(-1, 22)


def merge(ids, pairs, prob, threshold, max_gap, scope):
    parent = np.arange(int(ids.max()) + 1)
    members = np.ones(len(parent), int)

    def root(sid):
        while parent[sid] != sid:
            sid = parent[sid]
        return sid

    order = np.argsort(-prob, kind="stable")
    for k in order:
        a, b, steps, dt, _, _ = pairs[k]
        if prob[k] < threshold or dt > max_gap or (scope == "nonadjacent" and steps < 2):
            continue
        left, right = root(int(a)), root(int(b))
        if left == right or members[left] + members[right] > 3:
            continue
        parent[right] = left
        members[left] += members[right]
    return np.array([root(int(sid)) for sid in ids])


_ConsensusPipeline = SolutionPipeline


class SolutionPipeline(_ConsensusPipeline):
    def __init__(self, models: dict | None = None):
        super().__init__(models)
        from sklearn.feature_extraction.text import HashingVectorizer

        self.linker_text = HashingVectorizer(
            n_features=2 ** 16, ngram_range=(1, 2), norm="l2", alternate_sign=False, dtype=np.float32,
        )
        with np.load(DATA / "story_links.npz", allow_pickle=False) as weights:
            self.linker = tuple(weights[name] for name in ("features", "cut", "left", "right", "value"))

    def refine_story_cuts(self, album, frame, story, types):
        ids, kinds = super().refine_story_cuts(album, frame, story, types)
        retained = np.flatnonzero(ids)
        # A link requires two separate stories with the same predicted type.
        _, starts = np.unique(ids[retained], return_index=True)
        labels = kinds[retained[starts]]
        if len(np.unique(labels)) == len(labels):
            return ids, kinds
        text = self.linker_text.transform(frame["context_text"])
        pairs, X = inference_examples(frame, ids, kinds, text)
        if not len(X):
            return ids, kinds
        probabilities = _link_probability(self.linker, X)
        return merge(ids, pairs, probabilities, .95, 7200., "any"), kinds


def _link_probability(weights, features):
    feature, threshold, left, right, value = weights
    score = np.zeros(len(features))
    for columns, cut, descend_left, descend_right, leaves in zip(feature, threshold, left, right, value):
        node = np.zeros(len(features), int)
        while True:
            active = np.flatnonzero(columns[node] >= 0)
            if not len(active):
                break
            at = node[active]
            use_left = features[active, columns[at]] <= cut[at]
            node[active] = np.where(use_left, descend_left[at], descend_right[at])
        score += leaves[node]
    return 1 / (1 + np.exp(-np.clip(score, -60, 60)))


def clips(ids):
    borders = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    return [np.arange(a, b) for a, b in zip(borders[:-1], borders[1:])]


def phase_offsets_for_groups(p, scene, phases):
    starts, ends, story = (scene[key] for key in ("starts", "ends", "ids"))
    prior = np.add.reduceat(p, starts)
    local = np.array([prior[rr].sum() for rr in phases])
    target = np.array([max(.15, .10 * (ends[rr[-1]] - starts[rr[0]])) for rr in phases])
    ids = np.array([story[rr[0]] for rr in phases])
    effect = np.zeros(len(starts))
    for rr in clips(ids):
        if len(rr) == 1:
            continue
        expected = target[rr] * local[rr].sum() / target[rr].sum()
        delta = np.clip(np.log((expected + .10) / (local[rr] + .10)), -2., 2.)
        for i, change in zip(rr, delta):
            effect[phases[i]] = change
    return effect


def log_odds(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -60, 60)))


def preserve_count(p, logit, ids):
    out = np.empty(len(p))
    for sid in np.unique(ids):
        rr = np.flatnonzero(ids == sid)
        before = p[rr].sum()
        if len(rr) < 2:
            out[rr] = p[rr]
            continue
        low, high = -20., 20.
        local = logit[rr]
        for _ in range(22):
            middle = (low + high) / 2
            if sigmoid(local + middle).sum() < before:
                low = middle
            else:
                high = middle
        out[rr] = sigmoid(local + (low + high) / 2)
    return out


def rescore(p, a, residual, weight, mode):
    z = a["scene"]
    prior = np.add.reduceat(p, z["starts"])
    if mode == "conservative":
        residual = residual * np.clip((.85 - prior) / .70, 0, 1)
    updated = preserve_count(prior, log_odds(prior) + weight * residual, z["ids"])
    scale = updated / np.maximum(1e-10, prior)
    return p * np.repeat(scale, z["ends"] - z["starts"])


def phase_groups_by_time(scene, clock, place):
    starts, ends, ids = (scene[key] for key in ("starts", "ends", "ids"))
    result = []
    for rr in clips(ids):
        size = len(rr)
        if size < 12:
            result.append(rr)
            continue
        cuts = []
        gaps = np.maximum(0., clock[starts[rr[1:]]] - clock[ends[rr[:-1]] - 1])
        median = max(15., float(np.median(gaps)))
        for i in range(5, size - 4):
            left = place[starts[rr[i - 3:i]]]
            right = place[starts[rr[i:i + 3]]]
            travel = bool(left[-1] and right[0] and left[-1] != right[0]
                          and np.count_nonzero(left == left[-1]) >= 2
                          and np.count_nonzero(right == right[0]) >= 2)
            gap = gaps[i - 1]
            strength = np.log1p(gap / median) + .8 * travel
            if gap >= 360 or (travel and strength >= 1.65) or strength >= 2.55:
                cuts.append((float(strength), i))
        chosen = []
        allowed = np.ones(size, dtype=bool)
        for _, cut in sorted(cuts, reverse=True):
            if allowed[cut]:
                chosen.append(cut)
                allowed[cut - 4:cut + 5] = False
        result.extend(np.split(rr, sorted(chosen)))
    return result


def select_phase_keys(story, burst, probability, quota, burst_logw, stream, legacy_votes=None):
    p = _scene_photo_marginals(story, burst, probability, quota, burst_logw)
    ends = np.r_[np.flatnonzero(burst[1:] != burst[:-1]) + 1, len(burst)]
    starts = np.r_[0, ends[:-1]]
    scene = dict(starts=starts, ends=ends, ids=story[starts])
    groups = phase_groups_by_time(scene, stream["t"].to_numpy(), stream["POI"].to_numpy())
    offsets = phase_offsets_for_groups(p, scene, groups)
    p = rescore(p, {"scene": scene}, offsets, .2, "conservative")
    votes = None if legacy_votes is None else legacy_votes[stream['_row'].to_numpy(int)]
    return _scene_key_choice(p, story, burst, stream["title"].to_numpy(str), votes)


from sklearn.feature_extraction.text import HashingVectorizer
_TYPE_PAIR_PATTERNS = tuple(re.compile(value, re.I) for value in ('swim|swimmer|swimming pool|swim cap|swim lane|goggle|front crawl|underwater|dive|backstroke', 'sand|beach|coast|shore|shoreline|seaside|wave|sandcastle|sunbath|towel|beach umbrella|beach chair', 'pool|lap|stroke|chlorine|underwater|lane rope|pool edge|wading', 'wetsuit|swimsuit|swimwear|bikini|surfboard|lifeguard', 'ski|snowboard|gondola|chairlift|ski pole|goggle|ski lift|piste|slalom|snow plow', 'snow|ice|frost|avalanche|winter|frozen lake|sled|glacier', 'hiking|hiker|hike|backpack|trekking|trail|trailhead|gravel|footpath|summit|meadow', 'festival|fiesta|fairground|carnival|parade|procession|street fair|celebration|festivities', 'crowd|flag|banner|garland|costume|traditional|street performer|onlookers', 'dish|meal|restaurant|food|cake|plate|coffee|cup|drink|grilled', 'march|float|troupe|dance|dancer|stage|music|music stand|microphone|performer', 'temple|religio|ceremon|holy|shrine|church|altar|priest|bow|candle', 'gallery|exhibit|museum|artifact|painting|display case|plaque|artwork', 'market|merchant|stall|souvenir|vendor|booth|produce|shop', 'birthday|bride|groom|wedding|party|gift|present|guest'))
_TYPE_PAIR_WORD = HashingVectorizer(n_features=2 ** 16, ngram_range=(1, 2), norm="l2", dtype=np.float32)
_TYPE_PAIR_META = HashingVectorizer(n_features=2 ** 12, norm="l2", dtype=np.float32, token_pattern='(?u)\\b\\w+\\b')

def _type_pair_groups(ids):
    return [np.flatnonzero(ids == sid) for sid in pd.unique(ids) if sid not in (0, "Noise")]


def _type_pair_describe(frame, ids, kinds):
    partitions = _type_pair_groups(ids)
    if not partitions:
        return []
    caption = frame["caption_text"].to_numpy()
    full_text = frame["story_text"].to_numpy()
    time = frame["t"].to_numpy()
    kind = frame["POI_cat"].to_numpy()
    title = frame["title"].to_numpy()
    level = frame["album_style"].to_numpy()
    labels = frame["Labels"].to_numpy()
    good = []
    for rr in partitions:
        unique = list(dict.fromkeys(caption[rr]))
        match = np.array([[rx.search(cap) is not None for rx in _TYPE_PAIR_PATTERNS] for cap in unique])
        blocks = np.vstack([v.mean(0) for v in np.array_split(match, min(5, len(match)))])
        numerical = np.r_[np.log1p(len(rr)), np.log1p(max(0., time[rr[-1]] - time[rr[0]])), level[rr[0]],
                          len(set(kind[rr])) / len(rr), len(set(title[rr])) / len(rr), match.mean(0),
                          blocks.max(0), blocks.std(0), (blocks > .14).mean(0)]
        if len(rr) > 40:
            sample = rr[np.linspace(0, len(rr) - 1, 40, dtype=int)]
        else:
            sample = rr
        meta = " ".join(
            "poi_" + value.casefold().replace(" ", "_") for value in dict.fromkeys(kind[rr]) if value
        )
        meta += " " + " ".join(
            "lab_" + value.casefold().replace(" ", "_") for value in dict.fromkeys(labels[rr]) if value
        )
        good.append(dict(rows=rr, label=kinds[rr[0]], counts=numerical, hard=level[rr[0]] > .55,
                         doc=" . ".join(dict.fromkeys(full_text[sample])), meta=meta))
    return good


def _type_pair_features(items):
    docs = _TYPE_PAIR_WORD.transform([item["doc"] for item in items])
    meta = _TYPE_PAIR_META.transform([item["meta"] for item in items])
    dense = np.vstack([item["counts"] for item in items]).astype(np.float32)
    return sp.hstack([docs, .62 * meta], format="csr"), dense


def _type_pair_load(path):
    with np.load(path, allow_pickle=False) as data:
        pairs = data["pairs"]
        rows = []
        for i, labels in enumerate(pairs):
            rows.append((tuple(labels), *(data[key + str(i)] for key in (
                "center", "scale", "dense", "dense_bias", "terms", "lexical", "lexical_bias",
            ))))
    return rows


def _type_pair_probability(text, counts, model):
    from scipy.special import expit

    _, center, scale, dense, dense_bias, terms, lexical, lexical_bias = model
    numeric = counts.astype(np.float32, copy=True)
    np.subtract(numeric, center, out=numeric)
    np.divide(numeric, scale, out=numeric)
    numeric = np.clip(numeric, -5., 5.)
    a = expit(numeric @ dense + dense_bias)
    b = expit(text[:, terms] @ lexical + lexical_bias)
    return a, b


def _amend_type_pairs(frame, story, kinds, reference, models):
    if not len(story) or frame["album_style"].iat[0] <= .55:
        return kinds
    categories = {label for model in models for label in model[0]}
    if not any(label in categories for label in np.unique(kinds[np.flatnonzero(story)])):
        return kinds
    rows = _type_pair_describe(frame, story, kinds)
    text, numbers = _type_pair_features(rows)
    cluster = [entry["rows"] for entry in rows]
    context = reference["context_vectorizer"].transform(frame["context_text"])
    guide = normalize_scores(original_scores(reference, frame, context, cluster))
    lookup = {label: i for i, label in enumerate(reference["type_model"].classes_)}
    before = np.array([a["label"] for a in rows])
    benefit = np.zeros(len(rows))
    suggested = list(before)
    for model in models:
        a, b = model[0]
        if a not in lookup or b not in lookup:
            continue
        indices = np.flatnonzero((before == a) | (before == b))
        if not len(indices):
            continue
        dense, lexical = _type_pair_probability(text[indices], numbers[indices], model)
        from_a = before[indices] == a
        disagreement = guide[indices, lookup[a]] - guide[indices, lookup[b]]
        margin = np.where(from_a, disagreement, -disagreement)
        positive = .60 * dense + .40 * lexical
        wish = np.where(from_a, positive, 1. - positive)
        accept = (wish >= .69) & (margin <= .65) & (wish > benefit[indices])
        for i, label, strength in zip(indices[accept], np.where(from_a, b, a)[accept], wish[accept]):
            suggested[i] = label
            benefit[i] = strength
    if not benefit.any():
        return kinds
    output = kinds.copy()
    for i in np.flatnonzero(benefit):
        output[rows[i]["rows"]] = suggested[i]
    return output


_TypePairParent = SolutionPipeline


class SolutionPipeline(_TypePairParent):
    def __init__(self, models=None):
        super().__init__(models)
        self.type_pairs = _type_pair_load(DATA / "type_pairs.npz")
        self._legacy_highlights = _load_legacy_highlights()
        self.legacy_errors = 0

    def _legacy_votes(self, album):
        from copy import copy

        try:
            labels = copy(self._legacy_highlights).process_album(album)
            return labels['key_photo'].to_numpy() == 'Y'
        except Exception:
            self.legacy_errors += 1
            logging.getLogger(__name__).exception('Legacy highlight stage failed')
            return None

    def refine_story_cuts(self, album, frame, story, types):
        ids, kinds = super().refine_story_cuts(album, frame, story, types)
        return ids, _amend_type_pairs(frame, ids, kinds, self.m, self.type_pairs)


def _load_legacy_highlights():
    import importlib.util

    spec = importlib.util.spec_from_file_location("legacy_highlights", DATA / "legacy_stage.py")
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    return stage.load_legacy_highlights(DATA / "legacy_highlights.xz")


# Soft votes: instead of the second pipeline's yes/no key decision, use how far its key
# probability sits above or below its own cut-off (log-odds, clipped to +-2, scaled to +-1),
# taken per burst (the best shot of the burst), so a burst it ranks highly is lifted and one it
# clearly rejects is lowered. Only candidates near our own cut-off move, as before.
SOFT_VOTE_WEIGHT = 1.0


def _soft_decode(logit, ids, groups, pg, rf, scene_weight, frame_weight, temperature=1., linear_score=None, linear_weight=0.):
    """The second pipeline's _v9_decode, also returning photo marginals and its cut-off marginal."""
    p = 1 / (1 + np.exp(np.clip(-logit, -60, 60)))
    p[ids == 0] = 0
    marginal = np.zeros(len(p))
    eligible = np.zeros(len(p), bool)
    for gi, rr in enumerate(groups):
        old = np.clip(p[rr].sum(), 1e-6, 1 - 1e-6)
        new = np.clip(pg[gi], 1e-6, 1 - 1e-6)
        group_logit = (1 - scene_weight) * np.log(old / (1 - old)) + scene_weight * np.log(new / (1 - new))
        group_p = 1 / (1 + np.exp(-group_logit))
        r = rf[rr]
        v = logit[rr] + frame_weight * (r - r.mean()) / max(.5, r.std())
        if linear_score is not None:
            lin = linear_score[rr]
            v += linear_weight * (lin - lin.mean()) / max(.5, lin.std())
        v = v / temperature
        v = np.exp(v - v.max())
        marginal[rr] = group_p * v / v.sum()
        eligible[rr[np.argmax(v)]] = True
    rr = np.flatnonzero(eligible)
    rr = rr[np.argsort(-marginal[rr], kind='stable')]
    selected = np.zeros(len(p), bool)
    cut = np.nan
    if len(rr) and marginal.sum() > 0:
        f1 = 2 * np.cumsum(marginal[rr]) / (np.arange(len(rr)) + 1 + marginal.sum())
        count = int(np.argmax(f1)) + 1
        selected[rr[:count]] = True
        cut = marginal[rr[count - 1]]
    return selected, marginal, cut


def _legacy_process_with_marginals(self, album):
    stage = self._stage
    if not len(album):
        return album.copy().assign(story_id='Noise', story_type='-', key_photo='-')
    out = super(stage.SolutionPipeline, self).process_album(album)
    raw, ids, spans, kind, order = self._calibration_state
    X = stage.stack_features(raw, ids, spans, kind)
    logit = stage.tree_scores(self.calibration_forest, X)
    numeric, style = self._metadata_state
    extended = np.column_stack((X, numeric, style))
    metadata_logit = stage.tree_scores(self.metadata_forest, extended)
    logit = 0.5 * logit + 0.5 * metadata_logit
    del self._metadata_state
    groups = stage._v9_title_groups(self._v9_titles, ids)
    group_X, frame_X = stage._v9_group_features(extended, groups)
    group_probability = 1 / (1 + np.exp(np.clip(-stage.tree_scores(self.scene_forest, group_X), -60, 60))) if len(groups) else np.empty(0)
    frame_score = stage.tree_scores(self.frame_forest, frame_X)
    selected, marginal, cut = _soft_decode(logit, ids, groups, group_probability, frame_score, .25, .5, .7)
    del self._v9_titles
    back = np.argsort(order)
    out['key_photo'] = np.where(selected[back], 'Y', '-')
    del self._calibration_state
    self.soft_marginal = marginal[back]
    self.soft_cut = cut
    return out


_SoftVoteParent = SolutionPipeline


class SolutionPipeline(_SoftVoteParent):
    def __init__(self, models=None):
        super().__init__(models)
        import sys as _sys
        stage = _sys.modules.get(type(self._legacy_highlights).__module__)
        if stage is None:  # the stage module is not registered: find it through the class globals
            import types as _types
            stage = _types.SimpleNamespace(**type(self._legacy_highlights).process_album.__globals__)
        type(self._legacy_highlights)._stage = stage
        type(self._legacy_highlights).process_album = _legacy_process_with_marginals

    def _legacy_votes(self, album):
        from copy import copy

        try:
            legacy = copy(self._legacy_highlights)
            labels = legacy.process_album(album)
            hard = labels['key_photo'].to_numpy() == 'Y'
            marginal, cut = getattr(legacy, 'soft_marginal', None), getattr(legacy, 'soft_cut', np.nan)
            if marginal is None or not np.isfinite(cut) or len(marginal) != len(hard):
                return hard
            z = log_odds(np.clip(marginal, 1e-6, 1 - 1e-6)) - log_odds(np.clip(cut, 1e-6, 1 - 1e-6))
            return np.clip(z, -2., 2.) / 2.
        except Exception:
            self.legacy_errors += 1
            logging.getLogger(__name__).exception('Legacy highlight stage failed')
            return None


def _scene_key_choice(inclusion, story, burst, titles, votes=None):
    used_bursts = set()
    used_titles = set()
    candidates = []
    for row in np.argsort(-inclusion, kind="stable"):
        title = titles[row].strip().casefold()
        title_group = (story[row], title)
        if burst[row] in used_bursts or (title and title_group in used_titles):
            continue
        used_bursts.add(burst[row])
        if title:
            used_titles.add(title_group)
        candidates.append(row)
    chosen = np.zeros(len(story), dtype=bool)
    if candidates:
        expected_count = inclusion.sum()
        cumulative = np.cumsum(inclusion[candidates])
        count = 1 + np.argmax(cumulative / (np.arange(1, len(candidates) + 1) + expected_count))
        if votes is not None:
            candidates = np.asarray(candidates)
            odds = log_odds(inclusion[candidates])
            near = np.clip(1. - np.abs(odds - odds[count - 1]) / 2.8, 0., 1.)
            if np.asarray(votes).dtype == bool:
                strength = 1.2 * votes[candidates]
            else:  # soft votes: the best shot of each burst speaks for the burst
                burst_vote = pd.Series(np.asarray(votes, float)).groupby(burst).transform('max').to_numpy()
                strength = SOFT_VOTE_WEIGHT * burst_vote[candidates]
            candidates = candidates[np.argsort(-(odds + near * strength), kind='stable')]
        chosen[candidates[:count]] = True
    return chosen
