

# Albums whose captions retitle almost every shot of a burst (hand-written style; in training only
# "bologna" and "krakow"): the title-based bursts fall apart there, and the key photo is mostly the
# first shot of a burst. For such albums the bursts are rebuilt from time (same label, gaps of at
# most 90 s), each burst's key probability is the summed photo probability, the expected-F1 rule
# picks the bursts of every story and the first shot of each chosen burst becomes the key photo.
# Album-grouped cross-validation on those two albums: key-photo F1 22.2 -> 28.9 and 28.9 -> 29.9.
VB_TITLE_CHANGE = 0.45
VB_GAP = 90.0
_select_phase_keys_base = select_phase_keys


def _retitled_bursts(stream):
    t = stream["t"].to_numpy()
    labels = stream["Labels"].astype(str).to_numpy()
    titles = stream["title"].astype(str).to_numpy()
    same = (labels[1:] == labels[:-1]) & (np.diff(t) <= VB_GAP)
    if same.sum() < 50:
        return False
    return float((titles[1:] != titles[:-1])[same].mean()) > VB_TITLE_CHANGE


def _time_burst_keys(story, burst, probability, quota, burst_logw, stream):
    p = _scene_photo_marginals(story, burst, probability, quota, burst_logw)
    t = stream["t"].to_numpy()
    labels = stream["Labels"].astype(str).to_numpy()
    new = np.ones(len(story), dtype=bool)
    new[1:] = (story[1:] != story[:-1]) | (labels[1:] != labels[:-1]) | (np.diff(t) > VB_GAP)
    group = np.cumsum(new) - 1
    first = np.flatnonzero(new)
    mass = np.minimum(1.0, np.bincount(group, weights=p))
    owner = story[first]
    chosen = np.zeros(len(story), dtype=bool)
    for sid in np.unique(owner):
        index = np.flatnonzero(owner == sid)
        order = index[np.argsort(-mass[index], kind="stable")]
        expected = mass[index].sum()
        count = 1 + np.argmax(np.cumsum(mass[order]) / (np.arange(1, len(order) + 1) + expected))
        chosen[first[order[:count]]] = True
    return chosen


def select_phase_keys(story, burst, probability, quota, burst_logw, stream, types, pipe):
    try:
        if float(stream["album_style"].iat[0]) > .55 and _retitled_bursts(stream):
            return _time_burst_keys(story, burst, probability, quota, burst_logw, stream)
    except Exception:  # fall back to the standard selection
        pass
    return _select_phase_keys_base(story, burst, probability, quota, burst_logw, stream, types, pipe)
