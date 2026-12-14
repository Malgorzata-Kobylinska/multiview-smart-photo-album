

# Tuned inference settings (the trained models are unchanged).
MODEL_OVERRIDES = {'noise_threshold': 0.6}
_TunedParent = SolutionPipeline


class SolutionPipeline(_TunedParent):
    def __init__(self, models=None):
        super().__init__(models)
        self.m = dict(self.m, **MODEL_OVERRIDES)
