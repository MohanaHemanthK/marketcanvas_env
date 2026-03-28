"""
rl/environment.py
-----------------
Gymnasium-compatible RL environment wrapping the MarketCanvas engine.

  MarketCanvasEnv(gymnasium.Env)

The environment frames the marketing-asset design task as an episodic MDP:

  State   (observation)  — structured dict describing the current canvas
  Action               — a dict with a "type" key dispatched to the canvas
  Reward               — scalar ∈ [−1, 1] from RewardCalculator
  Terminal             — step budget exhausted OR agent calls "submit"

Observation Space
-----------------
  Dict {
    "semantic"  : Text(max_length=8192)    — JSON-serialised DOM tree
    "rgb"       : Box(600, 800, 3, uint8)  — rendered pixel array  (visual obs)
    "step"      : Box(1,  int32)           — steps taken so far
    "max_steps" : Box(1,  int32)           — episode budget
    "prompt"    : Text(max_length=512)     — target design prompt
  }

Action Space
------------
Two action modes are supported simultaneously; the agent picks one per step.

  High-level (semantic UI)  — dict with "type" matching a Canvas method name:
    {"type": "add_element",           "element_type": "text", ...}
    {"type": "move_element",          "element_id": "...", "new_x": 0, ...}
    {"type": "resize_element",        "element_id": "...", ...}
    {"type": "change_element_color",  "element_id": "...", ...}
    {"type": "delete_element",        "element_id": "..."}
    {"type": "update_content",        "element_id": "...", "content": "..."}
    {"type": "set_z_index",           "element_id": "...", "z_index": 0}
    {"type": "bring_to_front",        "element_id": "..."}
    {"type": "send_to_back",          "element_id": "..."}

  Low-level (computer use)  — mirrors real UI input:
    {"type": "mouse_move",    "x": 0, "y": 0}
    {"type": "mouse_click",   "button": "left"}
    {"type": "mouse_drag",    "x1": 0, "y1": 0, "x2": 100, "y2": 50}
    {"type": "keyboard_type", "text": "Hello"}

  Special:
    {"type": "submit"}  — agent signals design is complete; episode ends

The gymnasium.spaces.Dict action space below captures the high-level actions
only (low-level actions share the same dispatch path at runtime).

Episode Dynamics
----------------
  reset(target_prompt)  → obs, info
  step(action_dict)     → obs, reward, terminated, truncated, info

  terminated = True when:
    - agent sends {"type": "submit"}

  truncated = True when:
    - step_count >= max_steps

  Reward is dense: calculated at every step.
  The "shaping" reward is:
    reward(t) = R(t) − γ · R(t-1)
  where R(t) is the full heuristic reward at step t and γ is a small
  decay factor (default 0.99).  This gives the agent a positive signal
  whenever the design improves and a negative signal when it regresses.

  Episode reward = sum of shaped step rewards + terminal bonus if submitted.

Design Notes / Trade-offs
--------------------------
See WRITEUP.md §1 for the full reasoning.  Short version:
  • High-level actions make the credit-assignment problem tractable for LLMs
    and modern policy-gradient algorithms.
  • Low-level actions support computer-use style agents and multi-modal training.
  • Both coexist in one env — the researcher chooses which action space to expose
    to the policy by setting `action_mode` at construction.
"""

from __future__ import annotations

import copy
import json
import time
from typing import Any, Optional

import numpy as np

from canvas.canvas import Canvas, ActionResult, CANVAS_WIDTH, CANVAS_HEIGHT
from canvas.renderer import CanvasRenderer
from rl.reward import RewardCalculator, RewardBreakdown
from rl.spaces import Box, Dict, Text, _BaseEnv

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_STEPS = 50
DEFAULT_GAMMA     = 0.99   # shaped-reward decay
ACTION_MODE_HIGH  = "high_level"
ACTION_MODE_LOW   = "low_level"
ACTION_MODE_BOTH  = "both"

# Sample prompts used when no target_prompt is provided to reset()
_DEFAULT_PROMPTS = [
    "Create a Summer Sale email banner with a headline, a CTA button, and an image",
    "Design a product launch announcement with a headline and a buy-now button",
    "Build a minimal newsletter header with a headline and a subtitle",
    "Create a Black Friday banner with a bold headline, image, and shop-now button",
]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class MarketCanvasEnv(_BaseEnv):
    """
    MarketCanvas Gymnasium-compatible RL environment.

    Parameters
    ----------
    max_steps      : step budget per episode (default 50)
    render_mode    : "rgb_array" | "human" | None
    action_mode    : "high_level" | "low_level" | "both"
    canvas_width   : canvas width  in px (default 800)
    canvas_height  : canvas height in px (default 600)
    reward_weights : dict with keys constraint / aesthetics / accessibility
    gamma          : shaped-reward discount (default 0.99)
    seed           : RNG seed for reproducibility
    """

    metadata = {"render_modes": ["rgb_array", "human"]}

    # ── construction ──────────────────────────────────────────────────────

    def __init__(
        self,
        max_steps:      int             = DEFAULT_MAX_STEPS,
        render_mode:    Optional[str]   = "rgb_array",
        action_mode:    str             = ACTION_MODE_HIGH,
        canvas_width:   int             = CANVAS_WIDTH,
        canvas_height:  int             = CANVAS_HEIGHT,
        reward_weights: Optional[dict]  = None,
        gamma:          float           = DEFAULT_GAMMA,
        seed:           Optional[int]   = None,
    ):
        self.max_steps     = max_steps
        self.render_mode   = render_mode
        self.action_mode   = action_mode
        self.canvas_width  = canvas_width
        self.canvas_height = canvas_height
        self.gamma         = gamma

        # Core engine objects
        self._canvas   = Canvas(width=canvas_width, height=canvas_height)
        self._renderer = CanvasRenderer(debug=False, scale=1)

        # Reward calculator
        rw = reward_weights or {}
        self._reward_calc = RewardCalculator(
            weight_constraint    = rw.get("constraint",    0.40),
            weight_aesthetics    = rw.get("aesthetics",    0.35),
            weight_accessibility = rw.get("accessibility", 0.25),
        )

        # Episode state (initialised properly in reset())
        self._target_prompt:   str             = ""
        self._step_count:      int             = 0
        self._prev_reward:     float           = -1.0
        self._episode_reward:  float           = 0.0
        self._last_breakdown:  Optional[RewardBreakdown] = None
        self._last_action_result: Optional[ActionResult] = None
        self._done:            bool            = False
        self._episode_id:      int             = 0

        # RNG
        self._rng = np.random.default_rng(seed)

        # Build spaces
        self.observation_space = self._build_observation_space()
        self.action_space      = self._build_action_space()

    # ── space definitions ─────────────────────────────────────────────────

    def _build_observation_space(self) -> Dict:
        return Dict({
            # Full JSON DOM tree as a string
            "semantic":   Text(min_length=2,   max_length=16384),
            # Rendered pixel array (H, W, C)
            "rgb":        Box(
                              low=0, high=255,
                              shape=(self.canvas_height, self.canvas_width, 3),
                              dtype=np.uint8,
                          ),
            # Scalar step counters
            "step":       Box(low=0, high=self.max_steps,
                              shape=(1,), dtype=np.int32),
            "max_steps":  Box(low=0, high=self.max_steps,
                              shape=(1,), dtype=np.int32),
            # Target prompt
            "prompt":     Text(min_length=0, max_length=512),
        })

    def _build_action_space(self) -> Dict:
        """
        The action space captures *high-level* actions as a Dict.
        Low-level actions follow the same dispatch path at runtime but
        are not enumerated here (they are open-ended in coordinate space).

        In practice, a Dict action space is used for reference / MCP tooling.
        A PPO agent operating on this env would typically use a custom
        action encoder rather than sampling raw from this space.
        """
        return Dict({
            "type": Text(min_length=1, max_length=64),
        })

    # ── gymnasium API ─────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed:          Optional[int] = None,
        options:       Optional[dict] = None,
        target_prompt: Optional[str] = None,
    ) -> tuple[dict, dict]:
        """
        Reset the environment for a new episode.

        Parameters
        ----------
        seed          : optional RNG seed override
        options       : reserved for future use
        target_prompt : design specification string; randomly sampled
                        from defaults if not provided

        Returns
        -------
        (observation, info)
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Pick target prompt
        if target_prompt:
            self._target_prompt = target_prompt
        else:
            self._target_prompt = str(
                self._rng.choice(_DEFAULT_PROMPTS)
            )

        # Reset canvas and episode state
        self._canvas.clear()
        self._step_count     = 0
        self._prev_reward    = -1.0
        self._episode_reward = 0.0
        self._last_breakdown = None
        self._done           = False
        self._episode_id    += 1

        obs  = self._get_observation()
        info = self._build_info(action_result=None, breakdown=None, shaped_reward=0.0)
        return obs, info

    def step(
        self,
        action: dict,
    ) -> tuple[dict, float, bool, bool, dict]:
        """
        Execute one action and return the standard gymnasium 5-tuple.

        Parameters
        ----------
        action : dict with at minimum {"type": "<action_name>"}
                 All other keys are forwarded as kwargs to the canvas.

        Returns
        -------
        (observation, reward, terminated, truncated, info)
        """
        if self._done:
            raise RuntimeError(
                "Episode is finished. Call reset() before stepping again."
            )

        # ── special "submit" action ───────────────────────────────────────
        terminated = False
        if action.get("type") == "submit":
            terminated = True
        else:
            # Dispatch to canvas
            result = self._canvas.execute_action(action)
            self._last_action_result = result

        # ── compute reward ───────────────────────────────────────────────
        breakdown     = self._reward_calc.calculate(self._canvas, self._target_prompt)
        current_R     = breakdown.total
        shaped_reward = self._shaped_reward(current_R)

        self._last_breakdown  = breakdown
        self._prev_reward     = current_R
        self._step_count     += 1
        self._episode_reward += shaped_reward

        # ── terminal conditions ──────────────────────────────────────────
        truncated = self._step_count >= self.max_steps
        if terminated or truncated:
            self._done = True

        obs  = self._get_observation()
        info = self._build_info(
            action_result = self._last_action_result if not terminated else None,
            breakdown     = breakdown,
            shaped_reward = shaped_reward,
        )

        return obs, shaped_reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """
        Render the current canvas.

        Returns
        -------
        np.ndarray (H, W, 3) uint8 when render_mode == "rgb_array"
        None otherwise.
        """
        if self.render_mode == "rgb_array":
            return self._renderer.to_rgb_array(self._canvas)
        return None

    def save_png(self, path: str) -> str:
        """Save the current canvas state as a PNG file. Returns the path."""
        p = self._renderer.save_png(self._canvas, path)
        return str(p)

    def close(self) -> None:
        """Clean-up (nothing to release in this implementation)."""
        pass

    # ── reward shaping ────────────────────────────────────────────────────

    def _shaped_reward(self, current_R: float) -> float:
        """
        Potential-based reward shaping:
          r_shaped(t) = R(t) − γ · R(t−1)

        This preserves the optimal policy of the original MDP
        (Ng et al., 1999) while giving denser step-level feedback.
        When the design improves, shaped reward is positive.
        When it regresses, shaped reward is negative.
        """
        return float(current_R - self.gamma * self._prev_reward)

    # ── observation builder ───────────────────────────────────────────────

    def _get_observation(self) -> dict:
        semantic = json.dumps(self._canvas.get_semantic_state(), separators=(",", ":"))
        rgb      = self._renderer.to_rgb_array(self._canvas)
        return {
            "semantic":  semantic,
            "rgb":       rgb,
            "step":      np.array([self._step_count], dtype=np.int32),
            "max_steps": np.array([self.max_steps],   dtype=np.int32),
            "prompt":    self._target_prompt,
        }

    # ── info dict ─────────────────────────────────────────────────────────

    def _build_info(
        self,
        action_result: Optional[ActionResult],
        breakdown:     Optional[RewardBreakdown],
        shaped_reward: float,
    ) -> dict:
        info: dict[str, Any] = {
            "episode_id":      self._episode_id,
            "step":            self._step_count,
            "episode_reward":  round(self._episode_reward, 4),
            "target_prompt":   self._target_prompt,
        }
        if action_result is not None:
            info["action_success"]   = action_result.success
            info["action_message"]   = action_result.message
            info["action_element_id"] = action_result.element_id
        if breakdown is not None:
            info["reward_breakdown"] = breakdown.to_dict()
            info["shaped_reward"]    = round(shaped_reward, 4)
        return info

    # ── convenience accessors ─────────────────────────────────────────────

    @property
    def canvas(self) -> Canvas:
        """Direct access to the underlying Canvas (for MCP server / demo)."""
        return self._canvas

    @property
    def target_prompt(self) -> str:
        return self._target_prompt

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def episode_reward(self) -> float:
        return self._episode_reward

    @property
    def last_breakdown(self) -> Optional[RewardBreakdown]:
        return self._last_breakdown

    def get_reward_breakdown(self) -> Optional[dict]:
        """Return the last computed reward breakdown as a dict (MCP-friendly)."""
        if self._last_breakdown is None:
            bd = self._reward_calc.calculate(self._canvas, self._target_prompt)
            self._last_breakdown = bd
        return self._last_breakdown.to_dict()

    def get_canvas_state(self) -> dict:
        """Return the current semantic state dict (MCP-friendly)."""
        return self._canvas.get_semantic_state()

    # ── seeding ───────────────────────────────────────────────────────────

    def seed(self, seed: Optional[int] = None) -> list[int]:
        """Legacy gymnasium seed interface."""
        self._rng = np.random.default_rng(seed)
        return [seed]

    # ── string representation ─────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"MarketCanvasEnv("
            f"step={self._step_count}/{self.max_steps}, "
            f"elements={self._canvas.element_count}, "
            f"prompt={self._target_prompt[:40]!r})"
        )
