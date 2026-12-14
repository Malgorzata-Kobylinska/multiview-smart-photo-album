

# ---------------------------------------------------------------------------------------------
# Decisive words. Some words settle the story type on their own ("nativity", "fiesta", "wreath").
# pipeline_data/type_words.npz holds, for every word used in at least 3 training stories, the
# story-level log-odds of each type given the word (smoothed toward the type prior). A story's
# evidence is the mean of its 3 strongest words per type, added with weight TYPE_WORD_WEIGHT to the
# standardised type scores. Album-grouped cross-validation: story-type accuracy +0.9 points.
# ---------------------------------------------------------------------------------------------
TYPE_WORD_WEIGHT = 1.5
_TYPE_WORD_RE = re.compile(r"[a-z]{3,}")
_TYPE_WORD_STOP = frozenset("the and with for from into over under near its his her their this that one two "
                            "three are was were has have been out off onto".split())


def _type_word_evidence(captions, codes, n_stories, table):
    vocab, log_odds, columns = table
    evidence = np.zeros((n_stories, len(columns)))
    for j in range(n_stories):
        words = set()
        for text in captions[codes == j]:
            words.update(w for w in _TYPE_WORD_RE.findall(text.lower()) if w not in _TYPE_WORD_STOP)
        rows = [vocab[w] for w in words if w in vocab]
        if rows:
            evidence[j] = np.sort(log_odds[rows], axis=0)[-3:].mean(axis=0)
    return evidence[:, columns]


_TypeWordParent = SolutionPipeline


class SolutionPipeline(_TypeWordParent):
    def __init__(self, models=None):
        super().__init__(models)
        with np.load(DATA / "type_words.npz", allow_pickle=False) as data:
            vocab = {str(w): i for i, w in enumerate(data["words"])}
            log_odds = data["log_odds"].astype(np.float64)
            stored = [str(c) for c in data["classes"]]
        columns = np.array([stored.index(c) for c in self.m["type_model"].classes_])
        self.type_words = (vocab, log_odds, columns)

    def stories(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """As the base model, with decisive-word evidence added to the story-type scores."""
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
                codes = pd.factorize(story[kept], sort=True)[0]
                try:
                    scores = np.asarray(scores) + TYPE_WORD_WEIGHT * _type_word_evidence(
                        frame["caption_text"].to_numpy()[kept], codes, scores.shape[0], self.type_words)
                except Exception:  # keep the base type scores if the word table cannot be applied
                    scores = np.asarray(scores)
                predicted = model.classes_[np.argmax(scores, axis=1)]
                types[kept] = predicted[codes]
        return story, types
