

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
