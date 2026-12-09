from __future__ import annotations
import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Dict





def _as_flat_array(x: Any):
    if np.isscalar(x):
        return np.asarray([x], dtype=np.float64), True, ()
    arr = np.asarray(x, dtype=np.float64)
    return arr.ravel(), False, arr.shape


def _reshape(flat: np.ndarray, is_scalar: bool, shape):
    return float(flat[0]) if is_scalar else flat.reshape(shape)





class _BaseNormalizer(ABC):

    def __init__(self, clip: float = 10.0, eps: float = 1e-8) -> None:
        self.clip, self.eps = clip, eps
        self.train()
        self.reset()


    def normalize(self, x, update: bool = True):
        if not self._updating or not update:

            return self._normalise_only(x)


        flat, is_scalar, shape = _as_flat_array(x)
        self._update_stats(flat)
        return _reshape(self._apply(flat), is_scalar, shape)

    __call__ = normalize

    def train(self): self._updating = True
    def eval(self):  self._updating = False

    def reset(self):
        self._count = 0.0
        self._mean  = 0.0
        self._var   = 1.0


    def state_dict(self) -> Dict[str, float]:
        return dict(count=self._count, mean=self._mean, var=self._var,
                    clip=self.clip, eps=self.eps)

    def load_state_dict(self, state: Dict[str, float]) -> None:
        self._count = state["count"]
        self._mean  = state["mean"]
        self._var   = state["var"]
        self.clip   = state["clip"]
        self.eps    = state["eps"]


    def _apply(self, flat: np.ndarray):
        out = (flat - self._mean) / (np.sqrt(self._var) + self.eps)
        return np.clip(out, -self.clip, self.clip) if self.clip else out

    def _normalise_only(self, x):
        flat, is_scalar, shape = _as_flat_array(x)
        return _reshape(self._apply(flat), is_scalar, shape)

    @abstractmethod
    def _update_stats(self, batch: np.ndarray) -> None:
        ...





class StandardNormalizer(_BaseNormalizer):

    def _update_stats(self, batch: np.ndarray) -> None:
        n_b   = batch.size
        m_b   = batch.mean()
        v_b   = batch.var()

        delta = m_b - self._mean
        tot_n = self._count + n_b

        self._mean += delta * n_b / tot_n
        m2_tot = self._var * self._count + v_b * n_b + delta**2 * self._count * n_b / tot_n
        self._var  = m2_tot / tot_n
        self._count = tot_n


class EMANormalizer(_BaseNormalizer):

    def __init__(self, decay: float = 0.9999, **kwargs):
        self.decay = float(decay)
        self._one_m = 1.0 - self.decay
        super().__init__(**kwargs)

    def _update_stats(self, batch: np.ndarray) -> None:
        m_b = batch.mean()
        delta = m_b - self._mean
        self._mean += self._one_m * delta

        target_var = delta * delta + batch.var()
        self._var  = self.decay * self._var + self._one_m * target_var


    def state_dict(self):
        s = super().state_dict()
        s["decay"] = self.decay
        return s

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.decay = state.get("decay", self.decay)
        self._one_m = 1.0 - self.decay





def normalise_shared_reward(rew: np.ndarray, norm):
    r_env  = rew[:, 0, 0]
    r_norm = norm.normalize(r_env)[:, None, None]
    return np.broadcast_to(r_norm, rew.shape)
