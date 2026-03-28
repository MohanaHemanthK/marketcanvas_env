"""
tests/test_reward.py
--------------------
Unit tests for rl/reward.py — all three sub-scorers + RewardCalculator.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from canvas.canvas import Canvas
from canvas.elements import ElementRole
from rl.reward import (
    contrast_ratio,
    passes_wcag_aa,
    _relative_luminance,
    _hex_to_rgb,
    ConstraintSatisfactionScorer,
    AestheticsScorer,
    AccessibilityScorer,
    RewardCalculator,
    RewardBreakdown,
    WCAG_AA_NORMAL,
    WCAG_AA_LARGE,
)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def near(a, b, tol=0.02):
    return abs(float(a) - float(b)) <= tol


def good_canvas() -> Canvas:
    """A well-designed canvas expected to score high on all axes."""
    c = Canvas()
    c.add_element("shape", x=0, y=0, width=800, height=600,
                  color="#FFFFFF", role="background", z_index=0)
    c.add_element("text",  x=100, y=30, width=600, height=80,
                  color="#FFFFFF", text_color="#1A1A2E",
                  content="Summer Sale", role="headline",
                  font_size=32, z_index=2)
    c.add_element("image", x=100, y=130, width=600, height=260,
                  color="#88BBFF", role="image", z_index=1)
    c.add_element("shape", x=300, y=440, width=200, height=60,
                  color="#FFD700", text_color="#000000",
                  content="Shop Now", role="cta", z_index=3)
    return c


PROMPT = "Create a Summer Sale banner with a headline, a CTA button, and an image"


# ─────────────────────────────────────────────
# 1 · WCAG utilities
# ─────────────────────────────────────────────

class TestWCAGUtils:

    def test_hex_to_rgb_6digit(self):
        assert _hex_to_rgb("#FF5733") == (255, 87, 51)

    def test_hex_to_rgb_3digit(self):
        r, g, b = _hex_to_rgb("#F53")
        assert r == 0xFF
        assert g == 0x55
        assert b == 0x33

    def test_hex_to_rgb_no_hash(self):
        r, g, b = _hex_to_rgb("000000")
        assert (r, g, b) == (0, 0, 0)

    def test_relative_luminance_black(self):
        assert near(_relative_luminance((0, 0, 0)), 0.0)

    def test_relative_luminance_white(self):
        assert near(_relative_luminance((255, 255, 255)), 1.0)

    def test_contrast_ratio_black_white(self):
        assert near(contrast_ratio("#000000", "#FFFFFF"), 21.0, tol=0.1)

    def test_contrast_ratio_white_white(self):
        assert near(contrast_ratio("#FFFFFF", "#FFFFFF"), 1.0)

    def test_contrast_ratio_symmetric(self):
        a = contrast_ratio("#FF5733", "#FFFFFF")
        b = contrast_ratio("#FFFFFF", "#FF5733")
        assert near(a, b)

    def test_contrast_ratio_range(self):
        r = contrast_ratio("#888888", "#FFFFFF")
        assert 1.0 <= r <= 21.0

    def test_passes_aa_normal_black_white(self):
        ok, ratio = passes_wcag_aa("#000000", "#FFFFFF", large_text=False)
        assert ok
        assert ratio >= WCAG_AA_NORMAL

    def test_passes_aa_large_lower_threshold(self):
        # A colour that fails normal (4.5) but passes large (3.0)
        ok_large, r = passes_wcag_aa("#767676", "#FFFFFF", large_text=True)
        ok_normal, _ = passes_wcag_aa("#767676", "#FFFFFF", large_text=False)
        assert ok_large or (not ok_normal)   # large threshold is easier

    def test_fails_aa_yellow_on_white(self):
        ok, _ = passes_wcag_aa("#FFFF00", "#FFFFFF", large_text=False)
        assert not ok

    def test_fails_aa_same_colour(self):
        ok, ratio = passes_wcag_aa("#FFFFFF", "#FFFFFF")
        assert not ok
        assert near(ratio, 1.0)

    def test_passes_aa_dark_blue_on_white(self):
        ok, _ = passes_wcag_aa("#003366", "#FFFFFF")
        assert ok


# ─────────────────────────────────────────────
# 2 · ConstraintSatisfactionScorer
# ─────────────────────────────────────────────

class TestConstraintScorer:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.scorer = ConstraintSatisfactionScorer()

    def test_empty_canvas_score_zero(self):
        s = self.scorer.score(Canvas(), PROMPT)
        assert near(s.raw, 0.0, tol=0.05)

    def test_empty_canvas_has_missing(self):
        s = self.scorer.score(Canvas(), PROMPT)
        assert len(s.missing) > 0

    def test_full_canvas_score_one(self):
        s = self.scorer.score(good_canvas(), PROMPT)
        assert near(s.raw, 1.0, tol=0.05)

    def test_full_canvas_no_missing(self):
        s = self.scorer.score(good_canvas(), PROMPT)
        assert s.missing == []

    def test_partial_canvas_between_zero_and_one(self):
        c = Canvas()
        c.add_element("text", x=0, y=0, width=400, height=80,
                      content="Sale!", role="headline",
                      color="#FFF", text_color="#000")
        s = self.scorer.score(c, PROMPT)
        assert 0.0 < s.raw < 1.0

    def test_role_match_by_role_field(self):
        c = Canvas()
        c.add_element("text",  x=0, y=0,  width=400, height=80,
                      content="X", role="headline",
                      color="#FFF", text_color="#000")
        c.add_element("shape", x=0, y=100, width=200, height=60,
                      content="Y", role="cta",
                      color="#F00", text_color="#FFF")
        s = self.scorer.score(c, "headline and CTA button")
        assert "headline" in s.found
        assert "cta"      in s.found

    def test_role_match_by_content_keyword(self):
        c = Canvas()
        c.add_element("text",  x=0, y=0,  width=400, height=80,
                      content="Big Headline Text", role="unassigned",
                      color="#FFF", text_color="#000")
        c.add_element("shape", x=0, y=100, width=200, height=60,
                      content="Shop Now CTA", role="unassigned",
                      color="#F00", text_color="#FFF")
        s = self.scorer.score(c, "headline and CTA")
        assert near(s.raw, 1.0, tol=0.1)

    def test_invisible_elements_not_counted(self):
        c = Canvas()
        c.add_element("text", x=0, y=0, width=400, height=80,
                      content="Sale", role="headline",
                      color="#FFF", text_color="#000")
        c.add_element("shape", x=0, y=100, width=200, height=60,
                      content="Buy", role="cta",
                      color="#F00", text_color="#FFF", visible=False)
        s = self.scorer.score(c, "headline and CTA button")
        assert "cta" in s.missing

    def test_always_requires_headline_and_cta(self):
        s = self.scorer.score(Canvas(), "just design something nice")
        assert "headline" in s.required
        assert "cta"      in s.required

    def test_image_extracted_from_prompt(self):
        s = self.scorer.score(good_canvas(), "headline image and CTA button")
        assert "image" in s.required

    def test_required_list_populated(self):
        s = self.scorer.score(good_canvas(), PROMPT)
        assert len(s.required) >= 2

    def test_found_list_populated_on_good_canvas(self):
        s = self.scorer.score(good_canvas(), PROMPT)
        assert len(s.found) >= 2


# ─────────────────────────────────────────────
# 3 · AestheticsScorer
# ─────────────────────────────────────────────

class TestAestheticsScorer:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.scorer = AestheticsScorer()

    def test_empty_canvas_score_zero(self):
        s = self.scorer.score(Canvas())
        assert s.raw == 0.0

    def test_good_canvas_score_above_half(self):
        s = self.scorer.score(good_canvas())
        assert s.raw > 0.5

    def test_overlap_score_no_content_overlaps(self):
        s = self.scorer.score(good_canvas())
        assert s.overlap_score > 0.8

    def test_overlap_score_stacked_elements(self):
        c = Canvas()
        for _ in range(4):
            c.add_element("text", x=0, y=0, width=400, height=300,
                          content="Stack", role="headline",
                          color="#F00", text_color="#000")
        s = self.scorer.score(c)
        assert s.overlap_score < 0.5

    def test_centering_score_centred_elements(self):
        c = Canvas()
        c.add_element("text",  x=100, y=30,  width=600, height=80,
                      content="Centered", role="headline",
                      color="#FFF", text_color="#000")
        c.add_element("shape", x=300, y=440, width=200, height=60,
                      content="CTA", role="cta",
                      color="#FFD700", text_color="#000")
        s = self.scorer.score(c)
        assert s.centering_score > 0.5

    def test_alignment_score_shared_left_edge(self):
        c = Canvas()
        c.add_element("text",  x=100, y=50,  width=600, height=60,
                      content="Title", role="headline",
                      color="#FFF", text_color="#000")
        c.add_element("shape", x=100, y=150, width=200, height=50,
                      content="CTA", role="cta",
                      color="#FFD700", text_color="#000")
        s = self.scorer.score(c)
        assert s.alignment_score > 0.5

    def test_density_single_tiny_element_low(self):
        c = Canvas()
        c.add_element("text", x=395, y=295, width=10, height=10,
                      content="T", role="headline",
                      color="#FFF", text_color="#000")
        s = self.scorer.score(c)
        assert s.density_score < 0.5

    def test_scores_are_in_unit_range(self):
        s = self.scorer.score(good_canvas())
        for val in (s.overlap_score, s.alignment_score,
                    s.centering_score, s.density_score, s.raw):
            assert 0.0 <= val <= 1.0, f"Score out of range: {val}"

    def test_background_excluded_from_overlap_penalty(self):
        """A background rect + content elements should NOT trigger overlap penalty
        against the background itself."""
        c = Canvas()
        c.add_element("shape", x=0, y=0, width=800, height=600,
                      color="#FFF", role="background", z_index=0)
        c.add_element("text", x=100, y=100, width=600, height=80,
                      content="Headline", role="headline",
                      color="#FFF", text_color="#000", z_index=1)
        s = self.scorer.score(c)
        assert s.overlap_score == 1.0   # background not counted


# ─────────────────────────────────────────────
# 4 · AccessibilityScorer
# ─────────────────────────────────────────────

class TestAccessibilityScorer:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.scorer = AccessibilityScorer()

    def test_no_text_vacuously_passes(self):
        c = Canvas()
        c.add_element("shape", x=0, y=0, width=800, height=600,
                      color="#000", role="background")
        s = self.scorer.score(c)
        assert near(s.raw, 1.0)

    def test_black_on_white_passes(self):
        c = Canvas()
        c.add_element("shape", x=0, y=0, width=800, height=600,
                      color="#FFFFFF", role="background", z_index=0)
        c.add_element("text", x=100, y=100, width=600, height=80,
                      content="Hello", role="headline",
                      color="#FFFFFF", text_color="#000000",
                      font_size=20, z_index=1)
        s = self.scorer.score(c)
        assert s.pass_count == 1
        assert near(s.raw, 1.0)

    def test_yellow_on_white_fails(self):
        c = Canvas()
        c.add_element("shape", x=0, y=0, width=800, height=600,
                      color="#FFFFFF", role="background", z_index=0)
        c.add_element("text", x=100, y=100, width=600, height=80,
                      content="Hello", role="headline",
                      color="#FFFFFF", text_color="#FFFF00",
                      font_size=20, z_index=1)
        s = self.scorer.score(c)
        assert s.fail_count == 1
        assert near(s.raw, 0.0)

    def test_white_on_white_fails(self):
        c = Canvas()
        c.add_element("shape", x=0, y=0, width=800, height=600,
                      color="#FFFFFF", role="background", z_index=0)
        c.add_element("text", x=100, y=100, width=600, height=80,
                      content="Invisible", role="headline",
                      color="#FFFFFF", text_color="#FFFFFF",
                      font_size=20, z_index=1)
        s = self.scorer.score(c)
        assert s.fail_count == 1

    def test_mixed_pass_fail(self):
        c = Canvas()
        c.add_element("shape", x=0, y=0, width=800, height=600,
                      color="#FFFFFF", role="background", z_index=0)
        c.add_element("text", x=50, y=50, width=300, height=60,
                      content="Good", role="headline",
                      color="#FFFFFF", text_color="#000000",
                      font_size=20, z_index=1)
        c.add_element("text", x=50, y=150, width=300, height=60,
                      content="Bad",  role="body",
                      color="#FFFFFF", text_color="#CCCCCC",
                      font_size=14, z_index=1)
        s = self.scorer.score(c)
        assert s.pass_count == 1
        assert s.fail_count == 1
        assert near(s.raw, 0.5)

    def test_detects_background_behind_text(self):
        c = Canvas()
        c.add_element("shape", x=0, y=0, width=800, height=600,
                      color="#003366", role="background", z_index=0)
        c.add_element("text", x=100, y=100, width=600, height=80,
                      content="On Dark", role="headline",
                      color="#003366", text_color="#FFFFFF",
                      font_size=24, z_index=1)
        s = self.scorer.score(c)
        pair = s.pairs[0]
        assert pair["bg_color"] == "#003366"
        assert pair["passes_aa"]

    def test_pairs_contain_required_fields(self):
        c = Canvas()
        c.add_element("shape", x=0, y=0, width=800, height=600,
                      color="#FFFFFF", role="background", z_index=0)
        c.add_element("text", x=100, y=100, width=600, height=80,
                      content="Test", role="headline",
                      color="#FFFFFF", text_color="#000000",
                      z_index=1)
        s = self.scorer.score(c)
        pair = s.pairs[0]
        for key in ("text_id", "text_color", "bg_color", "ratio",
                    "threshold", "passes_aa"):
            assert key in pair, f"Missing key: {key}"

    def test_raw_score_in_unit_range(self):
        s = self.scorer.score(good_canvas())
        assert 0.0 <= s.raw <= 1.0


# ─────────────────────────────────────────────
# 5 · RewardCalculator
# ─────────────────────────────────────────────

class TestRewardCalculator:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.calc = RewardCalculator()

    def test_empty_canvas_negative_reward(self):
        bd = self.calc.calculate(Canvas(), PROMPT)
        assert bd.total < 0

    def test_good_canvas_positive_reward(self):
        bd = self.calc.calculate(good_canvas(), PROMPT)
        assert bd.total > 0

    def test_reward_in_range(self):
        for c in (Canvas(), good_canvas()):
            bd = self.calc.calculate(c, PROMPT)
            assert -1.0 <= bd.total <= 1.0, f"Reward out of range: {bd.total}"

    def test_good_better_than_empty(self):
        bd_empty = self.calc.calculate(Canvas(), PROMPT)
        bd_good  = self.calc.calculate(good_canvas(), PROMPT)
        assert bd_good.total > bd_empty.total

    def test_weights_sum_to_one(self):
        assert near(sum(self.calc.weights.values()), 1.0)

    def test_custom_weights_normalised(self):
        c = RewardCalculator(weight_constraint=2, weight_aesthetics=1,
                              weight_accessibility=1)
        assert near(sum(c.weights.values()), 1.0)

    def test_to_dict_structure(self):
        bd = self.calc.calculate(good_canvas(), PROMPT)
        d  = bd.to_dict()
        assert "total"         in d
        assert "scores"        in d
        assert "weights"       in d
        assert "canvas_summary" in d
        assert "constraint"    in d["scores"]
        assert "aesthetics"    in d["scores"]
        assert "accessibility" in d["scores"]

    def test_pretty_is_string(self):
        bd = self.calc.calculate(good_canvas(), PROMPT)
        p  = bd.pretty()
        assert isinstance(p, str)
        assert "TOTAL REWARD" in p

    def test_callable_interface(self):
        score = self.calc(good_canvas(), PROMPT)
        assert isinstance(score, float)
        assert -1.0 <= score <= 1.0

    def test_callable_matches_calculate(self):
        bd    = self.calc.calculate(good_canvas(), PROMPT)
        score = self.calc(good_canvas(), PROMPT)
        # Both operate on independent Canvas instances but same config →
        # results should be identical (deterministic)
        assert near(bd.total, score, tol=0.001)

    def test_breakdown_has_sub_scores(self):
        bd = self.calc.calculate(good_canvas(), PROMPT)
        assert hasattr(bd, "constraint")
        assert hasattr(bd, "aesthetics")
        assert hasattr(bd, "accessibility")

    def test_constraint_raw_in_range(self):
        bd = self.calc.calculate(good_canvas(), PROMPT)
        assert 0.0 <= bd.constraint.raw <= 1.0

    def test_aesthetics_raw_in_range(self):
        bd = self.calc.calculate(good_canvas(), PROMPT)
        assert 0.0 <= bd.aesthetics.raw <= 1.0

    def test_accessibility_raw_in_range(self):
        bd = self.calc.calculate(good_canvas(), PROMPT)
        assert 0.0 <= bd.accessibility.raw <= 1.0
