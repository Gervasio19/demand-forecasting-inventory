"""The Phase 5 forecaster with frozen models: it never trains, even when the recent past was changed (D162, D164).

Under a demand shock the history differs from the one the models were trained on. Features, dormant
states, residuals and dispersions are recomputed from the shocked history, as usual. Only the lookup
of the trained model is redirected to the model of the same cutoff on the original history.
"""

from __future__ import annotations

import numpy as np

from dfio.forecasting.base import ForecastSpec, History, LeakageError, WindowBlock
from dfio.forecasting.lgbm import LightGBMForecaster, history_digests


class FrozenModelError(RuntimeError):
    """A trained model is missing and may not be trained here."""


def window_spec(windows: tuple[int, ...], levels: tuple[float, ...], horizon: int = 28) -> ForecastSpec:
    """One window per lead time, each starting on the first day after the review."""
    return ForecastSpec(horizon, tuple(levels), tuple(WindowBlock(f"{w}d", 1, 0, w) for w in windows))


class FrozenLightGBM(LightGBMForecaster):
    @classmethod
    def of(cls, model: LightGBMForecaster, remap: dict[bytes, bytes] | None = None) -> FrozenLightGBM:
        """The same forecaster; ``remap``: digest of a changed history -> digest of the original one."""
        out = cls.__new__(cls)
        out.__dict__.update(model.__dict__)
        out._models = {}
        out.remap = dict(remap or {})
        return out

    def _model_path(self, digest: bytes, bucket_index: int):
        return super()._model_path(self.remap.get(digest, digest), bucket_index)

    def ensure_models(self, history: History, cutoffs: list[int], buckets: list[int], digests: dict[int, bytes]) -> None:
        missing = [f"d_{c} bucket {b + 1}" for c in cutoffs for b in buckets if not self._model_path(digests[c], b).is_file()]
        if missing:
            raise FrozenModelError(f"no trained model for {', '.join(missing)}; Phase 7 never trains. Run the Phase 5 commands first")


def model_remap(model: LightGBMForecaster, original: History, changed: History, first_changed: int) -> dict[bytes, bytes]:
    """Digests of ``changed`` -> digests of ``original`` at every cutoff on or after ``first_changed``."""
    t = original.sales.shape[1]
    if changed.sales.shape[1] != t:
        raise ValueError("both histories must end on the same day")
    cuts = [c for c in range(model.cfg.cutoff(t), first_changed - 1, -model.cfg.step_days)]
    if not cuts:
        return {}
    a, b = history_digests(original, cuts), history_digests(changed, cuts)
    return {b[c]: a[c] for c in cuts}


def check_no_future(history: History, origin: int) -> None:
    if history.sales.shape[1] != origin or not np.isfinite(history.sales).all():
        raise LeakageError(f"the history does not end at the review d_{origin}")
