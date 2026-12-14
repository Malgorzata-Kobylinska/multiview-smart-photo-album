

# Story types of hand-written albums: blend the caption-model type scores with the fine-tuned
# MiniLM event encoder (already part of this package) for every final story, before the type-pair
# amendments run. Templated albums keep the caption-model types.
EVENT_TYPE_WEIGHT = 0.75
_EventBlendParent = _TypePairParent
_event_blend_refine = _EventBlendParent.refine_story_cuts


def _blend_event_types(pipe, album, frame, ids, kinds):
    if not len(ids) or frame["album_style"].iat[0] <= .55:
        return kinds
    kept = np.flatnonzero(ids)
    if not len(kept):
        return kinds
    groups = [np.flatnonzero(ids == sid) for sid in np.unique(ids[kept])]
    context = pipe.m["context_vectorizer"].transform(frame["context_text"])
    order = frame["_row"].to_numpy()
    records = [(title, _text(_caption(raw).get("<GIST>"))) for title, raw in zip(frame["title"], frame["Caption"])]
    primary = original_scores(pipe.m, frame, context, groups)
    if hasattr(pipe, "type_words"):  # decisive-word evidence, when that layer is part of the package
        codes = np.repeat(np.arange(len(groups)), [len(rows) for rows in groups])
        order_rows = np.concatenate(groups)
        primary = np.asarray(primary) + TYPE_WORD_WEIGHT * _type_word_evidence(
            frame["caption_text"].to_numpy()[order_rows], codes, len(groups), pipe.type_words)
    primary = normalize_scores(primary)
    semantic = normalize_scores(
        neural_scores(pipe.event_session, pipe.event_tokenizer, album, order, records, groups)[:, pipe.event_lookup]
    )
    choice = np.argmax(primary + EVENT_TYPE_WEIGHT * semantic, axis=1)
    output = kinds.copy()
    for rows, index in zip(groups, choice):
        output[rows] = pipe.event_classes[index]
    return output


def _refine_with_event_types(self, album, frame, story, types):
    ids, kinds = _event_blend_refine(self, album, frame, story, types)
    try:
        return ids, _blend_event_types(self, album, frame, ids, kinds)
    except Exception:  # never let this layer void an album
        return ids, kinds


_EventBlendParent.refine_story_cuts = _refine_with_event_types
