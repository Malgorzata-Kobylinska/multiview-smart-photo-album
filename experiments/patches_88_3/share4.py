

# Sharper split of a burst's inclusion among its shots: share proportional to p**SHARE_POWER
# instead of p. Validated on album-grouped cross-validation of the core (key-photo F1 +0.4).
SHARE_POWER = 4.0


def _scene_photo_marginals(story, burst, probability, quota, burst_logw):
    """Calculate the inclusion probability of every photo."""
    photo = np.clip(probability, 1e-8, 1 - 1e-8)
    inclusion = np.zeros(len(story))
    for rows, size in zip(pd.Series(story).groupby(story, sort=True).indices.values(), quota):
        groups, inverse = np.unique(burst[rows], return_inverse=True)
        p = photo[rows]
        log_odds = np.log(np.bincount(inverse, weights=p / (1 - p)))
        weights = 1.5 * burst_logw[groups - 1] - .5 * log_odds
        count = max(1., float(size))
        low = int(count)
        fraction = count - low
        marginal = burst_inclusion(weights, low)
        if fraction:
            marginal = ((1 - fraction) * marginal
                        + fraction * burst_inclusion(weights, low + 1))
        share = p ** SHARE_POWER
        inclusion[rows] = marginal[inverse] * share / np.bincount(inverse, weights=share)[inverse]
    return inclusion
