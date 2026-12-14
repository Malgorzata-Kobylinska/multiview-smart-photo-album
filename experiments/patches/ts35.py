

# Hand-written albums: a story whose two halves clearly read as different activities is split in
# two (the caption-model type scores of the halves must disagree with a large margin and fit their
# halves much better than the whole story's type). Applied after the story-link merges, before the
# type-pair amendments.
SPLIT_MIN_PHOTOS = 8
SPLIT_MIN_GAP = 20.0
SPLIT_MARGIN = 1.0
SPLIT_GAIN = 3.5
SPLIT_CANDIDATES = 4
SPLIT_GATE = 1.0  # cheap-search promise needed before the full type scores are computed
_TypeSplitParent = _TypePairParent
_type_split_refine = _TypeSplitParent.refine_story_cuts


def _split_by_type(pipe, frame, ids, kinds):
    if not len(ids) or frame["album_style"].iat[0] <= .55:
        return ids, kinds
    kept = np.flatnonzero(ids)
    if not len(kept):
        return ids, kinds
    t = frame["t"].to_numpy()
    context = pipe.m["context_vectorizer"].transform(frame["context_text"])
    classes = pipe.m["type_model"].classes_
    weights = pipe.m["type_model"].weights
    word_weights = np.asarray(weights[:, :context.shape[1]].todense() if sp.issparse(weights) else weights[:, :context.shape[1]]).T
    ids, kinds = ids.copy(), kinds.copy()
    latest = int(ids.max())
    for sid in np.unique(ids[kept]):
        rows = np.flatnonzero(ids == sid)
        if len(rows) < 2 * SPLIT_MIN_PHOTOS:
            continue
        gaps = np.diff(t[rows])
        positions = [j for j in range(SPLIT_MIN_PHOTOS, len(rows) - SPLIT_MIN_PHOTOS + 1) if gaps[j - 1] >= SPLIT_MIN_GAP]
        if not positions:
            continue
        positions = np.asarray(positions)
        # cheap search: word-pool part of the caption type model for every possible cut
        pooled = np.cumsum(context[rows].toarray(), axis=0)
        halves = (pooled[positions - 1], pooled[-1] - pooled[positions - 1], pooled[-1:])
        quick = [normalize_scores(normalize(h) @ word_weights) for h in halves]
        lt, rt, wt = quick[0].argmax(1), quick[1].argmax(1), quick[2].argmax(1)[0]
        at = np.arange(len(positions))
        promise = quick[0][at, lt] - quick[0][:, wt] + quick[1][at, rt] - quick[1][:, wt]
        promise = np.where(lt != rt, promise, -np.inf)
        if promise.max() < SPLIT_GATE:
            continue
        positions = positions[np.argsort(-promise, kind="stable")[:SPLIT_CANDIDATES]].tolist()
        groups = [rows] + [part for j in positions for part in (rows[:j], rows[j:])]
        scores = normalize_scores(original_scores(pipe.m, frame, context, groups))
        best = scores.argmax(1)
        top = np.sort(scores, axis=1)
        sure = top[:, -1] - top[:, -2]
        choice, choice_gain = None, SPLIT_GAIN
        for q, j in enumerate(positions):
            left, right = 1 + 2 * q, 2 + 2 * q
            if best[left] == best[right] or min(sure[left], sure[right]) < SPLIT_MARGIN:
                continue
            gain = (scores[left, best[left]] - scores[left, best[0]]) + (scores[right, best[right]] - scores[right, best[0]])
            if gain >= choice_gain:
                choice, choice_gain = (j, best[left], best[right]), gain
        if choice is None:
            continue
        j, left_type, right_type = choice
        latest += 1
        ids[rows[j:]] = latest
        kinds[rows[:j]] = classes[left_type]
        kinds[rows[j:]] = classes[right_type]
    return ids, kinds


def _refine_with_type_split(self, album, frame, story, types):
    ids, kinds = _type_split_refine(self, album, frame, story, types)
    try:
        return _split_by_type(self, frame, ids, kinds)
    except Exception:  # never let this layer void an album
        return ids, kinds


_TypeSplitParent.refine_story_cuts = _refine_with_type_split
