"""
rl/spaces.py
------------
Lightweight gymnasium-compatible observation & action space definitions.

Why this exists
---------------
This module provides the same interface as `gymnasium.spaces` so the
MarketCanvasEnv can be used:
  (a) stand-alone (no gymnasium installation required), and
  (b) as a drop-in gymnasium.Env subclass when gymnasium IS available.

The shim implements only the subset of the spaces API that
MarketCanvasEnv actually needs:
  - Box        : bounded continuous tensors  (visual RGB observation)
  - Discrete   : single integer              (not used by default, kept for completeness)
  - Dict       : named collection of spaces  (primary observation & action space)
  - Text       : unbounded string            (target_prompt)

All space objects expose:
  .sample()     → a random valid sample
  .contains(x)  → membership test
  .shape / .n   → dimension metadata
  .dtype        → numpy dtype (Box only)
"""

from __future__ import annotations

import random
import string
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Try to import real gymnasium first; fall back to this shim
# ---------------------------------------------------------------------------

try:
    import gymnasium as _gym

    Box      = _gym.spaces.Box
    Discrete = _gym.spaces.Discrete
    Dict     = _gym.spaces.Dict
    Text     = _gym.spaces.Text
    Space    = _gym.spaces.Space
    _USING_REAL_GYM = True

except ImportError:
    _USING_REAL_GYM = False

    # -----------------------------------------------------------------------
    # Base
    # -----------------------------------------------------------------------

    class Space:
        """Abstract base — mirrors gymnasium.spaces.Space."""
        def sample(self) -> Any:
            raise NotImplementedError
        def contains(self, x: Any) -> bool:
            raise NotImplementedError

    # -----------------------------------------------------------------------
    # Box
    # -----------------------------------------------------------------------

    class Box(Space):
        """
        Continuous tensor space bounded by [low, high].
        Mimics gymnasium.spaces.Box for RGB image arrays.
        """
        def __init__(
            self,
            low:   Any,
            high:  Any,
            shape: tuple,
            dtype: Any = np.float32,
        ):
            self.low   = np.full(shape, low,  dtype=dtype)
            self.high  = np.full(shape, high, dtype=dtype)
            self.shape = shape
            self.dtype = np.dtype(dtype)

        def sample(self) -> np.ndarray:
            return np.random.uniform(
                self.low, self.high
            ).astype(self.dtype)

        def contains(self, x: Any) -> bool:
            x = np.asarray(x)
            return (
                x.shape == self.shape
                and np.all(x >= self.low)
                and np.all(x <= self.high)
            )

        def __repr__(self) -> str:
            return f"Box(shape={self.shape}, dtype={self.dtype})"

    # -----------------------------------------------------------------------
    # Discrete
    # -----------------------------------------------------------------------

    class Discrete(Space):
        """Integer space {0, 1, …, n-1}."""
        def __init__(self, n: int):
            self.n = n

        def sample(self) -> int:
            return random.randint(0, self.n - 1)

        def contains(self, x: Any) -> bool:
            return isinstance(x, (int, np.integer)) and 0 <= int(x) < self.n

        def __repr__(self) -> str:
            return f"Discrete({self.n})"

    # -----------------------------------------------------------------------
    # Dict
    # -----------------------------------------------------------------------

    class Dict(Space):
        """
        Named dict of sub-spaces.
        Mirrors gymnasium.spaces.Dict — keys map to Space instances.
        """
        def __init__(self, spaces: dict[str, Space]):
            self.spaces = spaces

        def sample(self) -> dict[str, Any]:
            return {k: v.sample() for k, v in self.spaces.items()}

        def contains(self, x: Any) -> bool:
            if not isinstance(x, dict):
                return False
            return all(
                k in x and self.spaces[k].contains(x[k])
                for k in self.spaces
            )

        def __getitem__(self, key: str) -> Space:
            return self.spaces[key]

        def __repr__(self) -> str:
            inner = ", ".join(f"{k}: {v}" for k, v in self.spaces.items())
            return f"Dict({{{inner}}})"

    # -----------------------------------------------------------------------
    # Text
    # -----------------------------------------------------------------------

    class Text(Space):
        """Unbounded string space."""
        def __init__(self, min_length: int = 0, max_length: int = 512):
            self.min_length = min_length
            self.max_length = max_length

        def sample(self) -> str:
            length = random.randint(self.min_length, min(self.max_length, 32))
            return "".join(random.choices(string.ascii_letters + " ", k=length))

        def contains(self, x: Any) -> bool:
            return (
                isinstance(x, str)
                and self.min_length <= len(x) <= self.max_length
            )

        def __repr__(self) -> str:
            return f"Text(min={self.min_length}, max={self.max_length})"


# ---------------------------------------------------------------------------
# Env base class
# ---------------------------------------------------------------------------

try:
    import gymnasium as _gym
    _BaseEnv = _gym.Env
except ImportError:

    class _BaseEnv:
        """
        Minimal gymnasium.Env base.
        Subclasses must implement reset(), step(), and optionally render().
        """
        metadata: dict = {}
        render_mode: str | None = None

        observation_space: Space = None
        action_space:      Space = None

        def reset(self, *, seed=None, options=None):
            raise NotImplementedError

        def step(self, action):
            raise NotImplementedError

        def render(self):
            return None

        def close(self):
            pass

        def __repr__(self) -> str:
            return f"<{self.__class__.__name__}>"


# Public re-exports
__all__ = [
    "Space", "Box", "Discrete", "Dict", "Text",
    "_BaseEnv", "_USING_REAL_GYM",
]
