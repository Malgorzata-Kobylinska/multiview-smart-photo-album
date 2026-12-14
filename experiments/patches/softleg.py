

# Soft key votes and legacy story types together: one call of the second pipeline gives both its
# per-photo story types (for the near-tie type layer) and its key probabilities (soft votes).
_SoftLegParent = SolutionPipeline


class SolutionPipeline(_SoftLegParent):
    def _legacy_votes(self, album):
        from copy import copy

        self._legacy_types = None
        try:
            legacy = copy(self._legacy_highlights)
            labels = legacy.process_album(album)
            try:
                self._legacy_types = labels['story_type'].astype(str).to_numpy()
            except Exception:
                self._legacy_types = None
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
