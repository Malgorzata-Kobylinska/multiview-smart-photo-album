

# Story types: the second (legacy) pipeline also labels every photo with a story type. When it
# names another type for a final story and our caption-model scores rank that type close behind
# our own choice, its opinion breaks the near tie (the same idea as the key-photo votes).
LEGACY_TYPE_MARGIN = 0.5
_LegacyTypeParent = SolutionPipeline


class SolutionPipeline(_LegacyTypeParent):
    def _legacy_votes(self, album):
        from copy import copy

        self._legacy_types = None
        try:
            labels = copy(self._legacy_highlights).process_album(album)
            self._legacy_types = labels["story_type"].astype(str).to_numpy()
            return labels["key_photo"].to_numpy() == "Y"
        except Exception:
            self.legacy_errors += 1
            logging.getLogger(__name__).exception("Legacy highlight stage failed")
            return None

    def refine_story_cuts(self, album, frame, story, types):
        ids, kinds = super().refine_story_cuts(album, frame, story, types)
        try:
            return ids, self._legacy_type_ties(frame, ids, kinds)
        except Exception:  # never let this layer void an album
            return ids, kinds

    def _legacy_type_ties(self, frame, ids, kinds):
        legacy = getattr(self, "_legacy_types", None)
        if legacy is None or len(legacy) != len(frame) or not np.any(ids):
            return kinds
        rows_of = [np.flatnonzero(ids == sid) for sid in np.unique(ids[ids > 0])]
        classes = list(self.m["type_model"].classes_)
        context = self.m["context_vectorizer"].transform(frame["context_text"])
        scores = normalize_scores(original_scores(self.m, frame, context, rows_of))
        positions = frame["_row"].to_numpy(int)
        out = kinds.copy()
        for j, rows in enumerate(rows_of):
            votes = pd.Series(legacy[positions[rows]])
            votes = votes[votes.isin(classes)]
            if votes.empty:
                continue
            other = votes.value_counts().index[0]
            ours = out[rows[0]]
            if other == ours or ours not in classes:
                continue
            if scores[j, classes.index(ours)] - scores[j, classes.index(other)] < LEGACY_TYPE_MARGIN:
                out[rows] = other
        return out
