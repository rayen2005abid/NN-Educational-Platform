"""Gradient-descent family, written by hand.

All optimisers update parameters **in place** from the gradients the layers
stored.  ``weight_decay`` adds an L2 penalty gradient (wd * w) on weight
tensors (not biases).

  GradientDescent   w <- w - lr * g
  Momentum          v <- mu*v - lr*g ;              w <- w + v
  RMSprop           s <- rho*s + (1-rho)*g^2 ;      w <- w - lr * g / (sqrt(s)+eps)
  Adam              m <- b1*m + (1-b1)*g
                    v <- b2*v + (1-b2)*g^2
                    w <- w - lr * (m/(1-b1^t)) / (sqrt(v/(1-b2^t)) + eps)
"""
from typing import Dict, List

import numpy as np


class Optimizer:
    name = "optimizer"

    def __init__(self, lr: float = 0.01, weight_decay: float = 0.0):
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.t = 0

    def _grad(self, p: np.ndarray, g: np.ndarray) -> np.ndarray:
        if self.weight_decay and p.ndim > 1:
            return g + self.weight_decay * p
        return g

    def step(self, params: List[np.ndarray], grads: List[np.ndarray]) -> None:
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self._update(i, p, self._grad(p, g))

    def _update(self, i: int, p: np.ndarray, g: np.ndarray) -> None:
        raise NotImplementedError

    def hyperparams(self) -> Dict:
        return {"optimizer": self.name, "lr": self.lr, "weight_decay": self.weight_decay}


class GradientDescent(Optimizer):
    name = "gd"

    def _update(self, i, p, g):
        p -= self.lr * g


class Momentum(Optimizer):
    name = "momentum"

    def __init__(self, lr=0.01, momentum=0.9, weight_decay=0.0):
        super().__init__(lr, weight_decay)
        self.momentum = float(momentum)
        self.v: Dict[int, np.ndarray] = {}

    def _update(self, i, p, g):
        v = self.v.setdefault(i, np.zeros_like(p))
        v *= self.momentum
        v -= self.lr * g
        p += v

    def hyperparams(self):
        return {**super().hyperparams(), "momentum": self.momentum}


class RMSprop(Optimizer):
    name = "rmsprop"

    def __init__(self, lr=0.001, rho=0.9, eps=1e-8, weight_decay=0.0):
        super().__init__(lr, weight_decay)
        self.rho, self.eps = float(rho), float(eps)
        self.s: Dict[int, np.ndarray] = {}

    def _update(self, i, p, g):
        s = self.s.setdefault(i, np.zeros_like(p))
        s *= self.rho
        s += (1.0 - self.rho) * g * g
        p -= self.lr * g / (np.sqrt(s) + self.eps)

    def hyperparams(self):
        return {**super().hyperparams(), "rho": self.rho, "eps": self.eps}


class Adam(Optimizer):
    name = "adam"

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        super().__init__(lr, weight_decay)
        self.beta1, self.beta2, self.eps = float(beta1), float(beta2), float(eps)
        self.m: Dict[int, np.ndarray] = {}
        self.v: Dict[int, np.ndarray] = {}

    def _update(self, i, p, g):
        m = self.m.setdefault(i, np.zeros_like(p))
        v = self.v.setdefault(i, np.zeros_like(p))
        m *= self.beta1
        m += (1.0 - self.beta1) * g
        v *= self.beta2
        v += (1.0 - self.beta2) * g * g
        m_hat = m / (1.0 - self.beta1 ** self.t)
        v_hat = v / (1.0 - self.beta2 ** self.t)
        p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def hyperparams(self):
        return {**super().hyperparams(), "beta1": self.beta1, "beta2": self.beta2, "eps": self.eps}


OPTIMIZERS = {"gd": GradientDescent, "momentum": Momentum, "rmsprop": RMSprop, "adam": Adam}

# Sensible starting learning rates, used by the UI as defaults.
DEFAULT_LR = {"gd": 0.1, "momentum": 0.05, "rmsprop": 0.003, "adam": 0.003}


def make_optimizer(name: str, **kwargs) -> Optimizer:
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer '{name}'. Choose from {list(OPTIMIZERS)}.")
    return OPTIMIZERS[name](**kwargs)
