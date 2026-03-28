"""
tests/test_environment.py
-------------------------
Unit tests for rl/environment.py — MarketCanvasEnv.
"""

import sys, json
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from rl.environment import MarketCanvasEnv, DEFAULT_MAX_STEPS
from rl.spaces import Box, Dict, Text

PROMPT = "Create a Summer Sale banner with a headline, a CTA button, and an image"

# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def env():
    e = MarketCanvasEnv(max_steps=20, render_mode="rgb_array", seed=42)
    e.reset(target_prompt=PROMPT)
    return e


@pytest.fixture
def stepped_env(env):
    """Env with a background + headline + image + CTA already added."""
    env.step({"type": "add_element", "element_type": "shape",
              "x": 0, "y": 0, "width": 800, "height": 600,
              "color": "#FFFFFF", "role": "background", "z_index": 0})
    env.step({"type": "add_element", "element_type": "text",
              "x": 100, "y": 30, "width": 600, "height": 80,
              "color": "#FFFFFF", "text_color": "#1A1A2E",
              "content": "Summer Sale", "role": "headline",
              "font_size": 32, "z_index": 2})
    env.step({"type": "add_element", "element_type": "image",
              "x": 100, "y": 140, "width": 600, "height": 260,
              "color": "#88BBFF", "role": "image", "z_index": 1})
    env.step({"type": "add_element", "element_type": "shape",
              "x": 300, "y": 440, "width": 200, "height": 60,
              "color": "#FFD700", "text_color": "#000000",
              "content": "Shop Now", "role": "cta", "z_index": 3})
    return env


# ─────────────────────────────────────────────
# 1 · Construction & spaces
# ─────────────────────────────────────────────

class TestConstruction:

    def test_default_max_steps(self):
        e = MarketCanvasEnv()
        assert e.max_steps == DEFAULT_MAX_STEPS

    def test_custom_max_steps(self):
        e = MarketCanvasEnv(max_steps=10)
        assert e.max_steps == 10

    def test_observation_space_is_dict(self):
        e = MarketCanvasEnv()
        assert isinstance(e.observation_space, Dict)

    def test_observation_space_keys(self):
        e = MarketCanvasEnv()
        for key in ("semantic", "rgb", "step", "max_steps", "prompt"):
            assert key in e.observation_space.spaces

    def test_rgb_space_shape(self):
        e = MarketCanvasEnv()
        rgb = e.observation_space.spaces["rgb"]
        assert rgb.shape == (600, 800, 3)

    def test_rgb_space_dtype(self):
        e = MarketCanvasEnv()
        assert e.observation_space.spaces["rgb"].dtype == np.uint8

    def test_action_space_is_dict(self):
        e = MarketCanvasEnv()
        assert isinstance(e.action_space, Dict)

    def test_repr_works(self):
        e = MarketCanvasEnv()
        e.reset()
        assert len(repr(e)) > 0

    def test_canvas_property(self):
        e = MarketCanvasEnv()
        e.reset()
        from canvas.canvas import Canvas
        assert isinstance(e.canvas, Canvas)


# ─────────────────────────────────────────────
# 2 · reset()
# ─────────────────────────────────────────────

class TestReset:

    def test_reset_returns_obs_info(self):
        e = MarketCanvasEnv()
        result = e.reset(target_prompt=PROMPT)
        assert len(result) == 2
        obs, info = result
        assert isinstance(obs, dict)
        assert isinstance(info, dict)

    def test_reset_clears_canvas(self, stepped_env):
        assert stepped_env.canvas.element_count > 0
        stepped_env.reset(target_prompt=PROMPT)
        assert stepped_env.canvas.element_count == 0

    def test_reset_sets_step_zero(self, stepped_env):
        stepped_env.reset(target_prompt=PROMPT)
        assert stepped_env.step_count == 0

    def test_reset_obs_has_required_keys(self):
        e = MarketCanvasEnv()
        obs, _ = e.reset(target_prompt=PROMPT)
        for key in ("semantic", "rgb", "step", "max_steps", "prompt"):
            assert key in obs

    def test_reset_obs_step_is_zero(self):
        e = MarketCanvasEnv()
        obs, _ = e.reset(target_prompt=PROMPT)
        assert obs["step"][0] == 0

    def test_reset_obs_rgb_correct_shape(self):
        e = MarketCanvasEnv()
        obs, _ = e.reset(target_prompt=PROMPT)
        assert obs["rgb"].shape == (600, 800, 3)

    def test_reset_obs_semantic_is_json(self):
        e = MarketCanvasEnv()
        obs, _ = e.reset(target_prompt=PROMPT)
        parsed = json.loads(obs["semantic"])
        assert "canvas" in parsed

    def test_reset_sets_prompt(self):
        e = MarketCanvasEnv()
        obs, _ = e.reset(target_prompt=PROMPT)
        assert obs["prompt"] == PROMPT
        assert e.target_prompt == PROMPT

    def test_reset_without_prompt_uses_default(self):
        e = MarketCanvasEnv(seed=0)
        obs, _ = e.reset()
        assert len(obs["prompt"]) > 5

    def test_reset_info_has_episode_id(self):
        e = MarketCanvasEnv()
        _, info = e.reset()
        assert "episode_id" in info

    def test_reset_increments_episode_id(self):
        e = MarketCanvasEnv()
        _, i1 = e.reset()
        _, i2 = e.reset()
        assert i2["episode_id"] > i1["episode_id"]


# ─────────────────────────────────────────────
# 3 · step()
# ─────────────────────────────────────────────

class TestStep:

    def test_step_returns_5_tuple(self, env):
        result = env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert len(result) == 5

    def test_step_types(self, env):
        obs, reward, term, trunc, info = env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert isinstance(obs,    dict)
        assert isinstance(reward, float)
        assert isinstance(term,   bool)
        assert isinstance(trunc,  bool)
        assert isinstance(info,   dict)

    def test_step_increments_count(self, env):
        env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert env.step_count == 1

    def test_step_not_terminated_by_default(self, env):
        _, _, term, trunc, _ = env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert not term

    def test_step_obs_has_rgb(self, env):
        obs, *_ = env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert obs["rgb"].shape == (600, 800, 3)

    def test_step_info_has_reward_breakdown(self, env):
        _, _, _, _, info = env.step({"type": "add_element",
                                     "element_type": "shape",
                                     "x": 0, "y": 0, "width": 100, "height": 50})
        assert "reward_breakdown" in info

    def test_step_info_has_action_success(self, env):
        _, _, _, _, info = env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert "action_success" in info

    def test_successful_add_action(self, env):
        _, _, _, _, info = env.step({
            "type": "add_element", "element_type": "text",
            "x": 10, "y": 10, "width": 200, "height": 50,
            "content": "Hi", "color": "#FFF", "text_color": "#000",
        })
        assert info["action_success"]

    def test_failed_action_does_not_raise(self, env):
        obs, reward, term, trunc, info = env.step({"type": "bad_action"})
        assert not info["action_success"]   # graceful failure

    def test_episode_reward_accumulates(self, env):
        for _ in range(3):
            env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert env.episode_reward != 0.0

    def test_constraint_improves_after_adding_required_elements(self, env):
        # Initially all missing
        bd_before = env.get_reward_breakdown()
        c_before  = bd_before["scores"]["constraint"]["raw"]

        env.step({"type": "add_element", "element_type": "text",
                  "x": 100, "y": 30, "width": 600, "height": 80,
                  "content": "Headline", "role": "headline",
                  "color": "#FFF", "text_color": "#000"})

        bd_after = env.get_reward_breakdown()
        c_after  = bd_after["scores"]["constraint"]["raw"]
        assert c_after >= c_before


# ─────────────────────────────────────────────
# 4 · Termination and truncation
# ─────────────────────────────────────────────

class TestTermination:

    def test_submit_terminates(self, env):
        _, _, term, trunc, _ = env.step({"type": "submit"})
        assert term
        assert not trunc

    def test_truncation_at_max_steps(self):
        e = MarketCanvasEnv(max_steps=3, seed=0)
        e.reset(target_prompt=PROMPT)
        for _ in range(2):
            _, _, _, trunc, _ = e.step({"type": "mouse_move", "x": 0, "y": 0})
            assert not trunc
        _, _, _, trunc, _ = e.step({"type": "mouse_move", "x": 0, "y": 0})
        assert trunc

    def test_step_after_done_raises(self, env):
        env.step({"type": "submit"})
        with pytest.raises(RuntimeError):
            env.step({"type": "mouse_move", "x": 0, "y": 0})

    def test_reset_recovers_done_env(self, env):
        env.step({"type": "submit"})
        env.reset(target_prompt=PROMPT)
        obs, *_ = env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert env.step_count == 1


# ─────────────────────────────────────────────
# 5 · Reward shaping
# ─────────────────────────────────────────────

class TestRewardShaping:

    def test_shaped_reward_is_float(self, env):
        _, r, *_ = env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert isinstance(r, float)

    def test_shaped_reward_positive_when_design_improves(self):
        e = MarketCanvasEnv(max_steps=30, gamma=0.99, seed=1)
        e.reset(target_prompt=PROMPT)
        rewards = []
        for action in [
            {"type": "add_element", "element_type": "text",
             "x": 100, "y": 30, "width": 600, "height": 80,
             "content": "Headline", "role": "headline",
             "color": "#FFF", "text_color": "#000"},
            {"type": "add_element", "element_type": "shape",
             "x": 300, "y": 440, "width": 200, "height": 60,
             "content": "Shop Now", "role": "cta",
             "color": "#FFD700", "text_color": "#000"},
            {"type": "add_element", "element_type": "image",
             "x": 100, "y": 140, "width": 600, "height": 260,
             "color": "#88BBFF", "role": "image"},
        ]:
            _, r, *_ = e.step(action)
            rewards.append(r)
        # Overall trajectory should have positive shaped reward
        assert sum(rewards) > 0

    def test_episode_reward_tracks_sum(self):
        e = MarketCanvasEnv(max_steps=5, seed=2)
        e.reset(target_prompt=PROMPT)
        total = 0.0
        for _ in range(3):
            _, r, *_ = e.step({"type": "mouse_move", "x": 0, "y": 0})
            total += r
        assert abs(e.episode_reward - total) < 0.001


# ─────────────────────────────────────────────
# 6 · Render and visual output
# ─────────────────────────────────────────────

class TestRender:

    def test_render_rgb_array_returns_ndarray(self, env):
        frame = env.render()
        assert isinstance(frame, np.ndarray)

    def test_render_shape(self, env):
        assert env.render().shape == (600, 800, 3)

    def test_render_dtype_uint8(self, env):
        assert env.render().dtype == np.uint8

    def test_render_none_mode_returns_none(self):
        e = MarketCanvasEnv(render_mode=None, seed=0)
        e.reset()
        assert e.render() is None

    def test_save_png(self, env, tmp_path):
        path   = str(tmp_path / "test.png")
        saved  = env.save_png(path)
        assert Path(saved).exists()
        assert Path(saved).stat().st_size > 0

    def test_render_after_adding_elements(self, stepped_env):
        frame = stepped_env.render()
        assert frame.shape == (600, 800, 3)
        # Canvas should not be pure white — elements were drawn
        assert frame.min() < 255


# ─────────────────────────────────────────────
# 7 · Accessors (MCP-friendly)
# ─────────────────────────────────────────────

class TestAccessors:

    def test_get_canvas_state(self, stepped_env):
        state = stepped_env.get_canvas_state()
        assert isinstance(state, dict)
        assert "elements" in state

    def test_get_canvas_state_json_serialisable(self, stepped_env):
        state = stepped_env.get_canvas_state()
        raw   = json.dumps(state)
        assert len(raw) > 10

    def test_get_reward_breakdown(self, stepped_env):
        bd = stepped_env.get_reward_breakdown()
        assert isinstance(bd, dict)
        assert "total" in bd

    def test_last_breakdown_set_after_step(self, env):
        assert env.last_breakdown is None
        env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert env.last_breakdown is not None

    def test_step_count_property(self, env):
        env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert env.step_count == 1

    def test_episode_reward_property(self, env):
        env.step({"type": "mouse_move", "x": 0, "y": 0})
        assert isinstance(env.episode_reward, float)


# ─────────────────────────────────────────────
# 8 · Low-level actions via step()
# ─────────────────────────────────────────────

class TestLowLevelActions:

    def test_mouse_move(self, env):
        _, _, _, _, info = env.step({"type": "mouse_move", "x": 400, "y": 300})
        assert info["action_success"]

    def test_mouse_click(self, env):
        env.step({"type": "mouse_move", "x": 400, "y": 300})
        _, _, _, _, info = env.step({"type": "mouse_click"})
        assert info["action_success"]

    def test_mouse_drag(self, stepped_env):
        el = stepped_env.canvas.elements[1]   # headline
        _, _, _, _, info = stepped_env.step({
            "type": "mouse_drag",
            "x1": el.center_x, "y1": el.center_y,
            "x2": el.center_x + 10, "y2": el.center_y,
        })
        assert info["action_success"]

    def test_keyboard_type_after_focus(self, stepped_env):
        el = stepped_env.canvas.get_elements_by_role(
            __import__("canvas.elements", fromlist=["ElementRole"]).ElementRole.HEADLINE
        )[0]
        stepped_env.step({"type": "mouse_move", "x": el.center_x, "y": el.center_y})
        stepped_env.step({"type": "mouse_click"})
        _, _, _, _, info = stepped_env.step({"type": "keyboard_type", "text": " EXTRA"})
        assert info["action_success"]
