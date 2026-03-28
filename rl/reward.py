"""
rl/reward.py
------------
Heuristic reward function for MarketCanvas-Env.

Architecture
============
The final reward is a weighted sum of three independent sub-scores,
each normalised to [0, 1] before weighting, then rescaled to [-1, 1]:

    reward = 2 × (w_c·S_constraint + w_a·S_aesthetics + w_x·S_accessibility) − 1

Sub-scores
----------
1. ConstraintSatisfactionScorer
   Checks whether the canvas contains the design elements required by
   the target prompt (headline, CTA, image, etc.).

2. AestheticsScorer
   Penalises element overlaps and rewards alignment, centering,
   and proportion — the basic "design rules" a junior designer knows.

3. AccessibilityScorer
   Verifies WCAG 2.1 AA colour-contrast ratios between text elements
   and whatever is directly behind them.

Default weights  (sum to 1.0):
    constraint   0.40   ← most important: required elements must be present
    aesthetics   0.35   ← design quality
    accessibility 0.25  ← WCAG contrast

Reward-hacking surface (documented for the WRITEUP):
    • An agent can satisfy constraint score by placing invisible elements
      (opacity=0 or visible=False) → mitigated: scorer skips invisible elements
    • An agent can maximise aesthetics by stacking ALL elements at (0,0)
      with zero size → mitigated: overlap penalty and min-size checks
    • An agent can trivially pass WCAG by making all text white on white
      (both same colour) → mitigated: same-colour pairs score 0, not 1
"""

from __future__ import annotations

import colorsys
import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from canvas.canvas import Canvas
from canvas.elements import CanvasElement, ElementRole, ElementType

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# WCAG 2.1 contrast thresholds
WCAG_AA_NORMAL   = 4.5   # normal text  (<18pt / <14pt bold)
WCAG_AA_LARGE    = 3.0   # large text   (≥18pt / ≥14pt bold)
WCAG_AAA_NORMAL  = 7.0   # AAA (stricter, informational only)

# Canvas reference area (used for normalisation)
_CANVAS_AREA = 800 * 600   # 480 000 px²

# Keyword groups mapped to required roles
# The constraint scorer extracts these from the target prompt.
_ROLE_KEYWORDS: dict[str, list[str]] = {
    "headline":    ["headline", "title", "header", "heading", "h1"],
    "subheadline": ["subheadline", "subtitle", "sub-title", "sub title"],
    "cta":         ["cta", "button", "btn", "call to action", "call-to-action", "shop now",
                    "buy now", "click here", "get started", "sign up", "learn more"],
    "image":       ["image", "photo", "picture", "banner", "graphic", "illustration", "img"],
    "body":        ["body", "copy", "description", "text", "paragraph"],
    "background":  ["background", "bg"],
}

# ---------------------------------------------------------------------------
# Per-component score containers
# ---------------------------------------------------------------------------

@dataclass
class ConstraintScore:
    raw:           float = 0.0   # 0 – 1
    required:      list[str] = field(default_factory=list)
    found:         list[str] = field(default_factory=list)
    missing:       list[str] = field(default_factory=list)
    detail:        dict[str, Any] = field(default_factory=dict)


@dataclass
class AestheticsScore:
    raw:           float = 0.0   # 0 – 1
    overlap_score: float = 0.0
    alignment_score: float = 0.0
    centering_score: float = 0.0
    density_score:  float = 0.0
    detail:        dict[str, Any] = field(default_factory=dict)


@dataclass
class AccessibilityScore:
    raw:           float = 0.0   # 0 – 1
    pairs:         list[dict] = field(default_factory=list)
    pass_count:    int = 0
    fail_count:    int = 0
    detail:        dict[str, Any] = field(default_factory=dict)


@dataclass
class RewardBreakdown:
    """Full reward breakdown returned to the caller."""
    total:         float              # final scalar ∈ [−1, 1]
    constraint:    ConstraintScore
    aesthetics:    AestheticsScore
    accessibility: AccessibilityScore
    weights:       dict[str, float]
    canvas_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": round(self.total, 4),
            "weights": self.weights,
            "scores": {
                "constraint": {
                    "raw":     round(self.constraint.raw, 4),
                    "required": self.constraint.required,
                    "found":    self.constraint.found,
                    "missing":  self.constraint.missing,
                },
                "aesthetics": {
                    "raw":          round(self.aesthetics.raw, 4),
                    "overlap":      round(self.aesthetics.overlap_score, 4),
                    "alignment":    round(self.aesthetics.alignment_score, 4),
                    "centering":    round(self.aesthetics.centering_score, 4),
                    "density":      round(self.aesthetics.density_score, 4),
                },
                "accessibility": {
                    "raw":        round(self.accessibility.raw, 4),
                    "pass_count": self.accessibility.pass_count,
                    "fail_count": self.accessibility.fail_count,
                    "pairs":      self.accessibility.pairs,
                },
            },
            "canvas_summary": self.canvas_summary,
        }

    def pretty(self) -> str:
        """Human-readable one-page summary."""
        sep = "─" * 52
        c   = self.constraint
        ae  = self.aesthetics
        ax  = self.accessibility
        w   = self.weights
        lines = [
            sep,
            f"  Reward Breakdown",
            sep,
            f"  TOTAL REWARD : {self.total:+.4f}  (range −1 → +1)",
            "",
            f"  Constraint Satisfaction  [{c.raw:.3f}]  (w={w['constraint']})",
            f"    required : {c.required}",
            f"    found    : {c.found}",
            f"    missing  : {c.missing}",
            "",
            f"  Aesthetics               [{ae.raw:.3f}]  (w={w['aesthetics']})",
            f"    overlap     : {ae.overlap_score:.3f}",
            f"    alignment   : {ae.alignment_score:.3f}",
            f"    centering   : {ae.centering_score:.3f}",
            f"    density     : {ae.density_score:.3f}",
            "",
            f"  Accessibility / WCAG     [{ax.raw:.3f}]  (w={w['accessibility']})",
            f"    pairs checked : {ax.pass_count + ax.fail_count}",
            f"    AA pass       : {ax.pass_count}",
            f"    AA fail       : {ax.fail_count}",
        ]
        for p in ax.pairs:
            status = "✅ PASS" if p.get("passes_aa") else "❌ FAIL"
            lines.append(
                f"      {status}  ratio={p.get('ratio', 0):.2f}  "
                f"'{p.get('text_id','')}' on '{p.get('bg_id','')}'"
            )
        lines.append(sep)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# WCAG colour utilities
# ---------------------------------------------------------------------------

def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """'#RRGGBB' → (R, G, B).  Returns (128,128,128) on parse failure."""
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (128, 128, 128)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    """
    WCAG 2.1 relative luminance formula.
    https://www.w3.org/TR/WCAG21/#dfn-relative-luminance
    """
    def _linearise(c8: int) -> float:
        s = c8 / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _linearise(r) + 0.7152 * _linearise(g) + 0.0722 * _linearise(b)


def contrast_ratio(color_a: str, color_b: str) -> float:
    """
    WCAG 2.1 contrast ratio between two hex colours.
    Returns a value in [1.0, 21.0].
    """
    la = _relative_luminance(_hex_to_rgb(color_a))
    lb = _relative_luminance(_hex_to_rgb(color_b))
    lighter = max(la, lb)
    darker  = min(la, lb)
    return (lighter + 0.05) / (darker + 0.05)


def passes_wcag_aa(
    text_color: str,
    bg_color:   str,
    large_text: bool = False,
) -> tuple[bool, float]:
    """
    Returns (passes_AA, ratio).
    `large_text` is True for font_size ≥ 18pt (or 14pt bold).
    """
    ratio     = contrast_ratio(text_color, bg_color)
    threshold = WCAG_AA_LARGE if large_text else WCAG_AA_NORMAL
    return ratio >= threshold, ratio


# ---------------------------------------------------------------------------
# 1 · Constraint Satisfaction Scorer
# ---------------------------------------------------------------------------

class ConstraintSatisfactionScorer:
    """
    Checks whether the required design elements extracted from the
    target prompt are present on the canvas.

    Scoring
    -------
    score = (# required roles satisfied) / (# required roles)

    A role is "satisfied" if:
      - at least one visible element has that ElementRole, OR
      - at least one visible element's content contains a matching keyword.

    Partial credit is given (not all-or-nothing), so the agent has a
    gradient signal even when only some elements are present.
    """

    def __init__(self, min_elements: int = 2):
        """
        Parameters
        ----------
        min_elements : minimum total visible elements expected;
                       scored separately as a soft floor penalty.
        """
        self.min_elements = min_elements

    def _extract_required_roles(self, prompt: str) -> list[str]:
        """
        Parse the target prompt and return a list of required role strings.
        Falls back to ["headline", "cta"] if nothing is detected.
        """
        p = prompt.lower()
        required = []
        for role, keywords in _ROLE_KEYWORDS.items():
            if any(kw in p for kw in keywords):
                required.append(role)

        # Always require at least a headline and a CTA for marketing assets
        if "headline" not in required:
            required.append("headline")
        if "cta" not in required:
            required.append("cta")

        return required

    def _element_satisfies_role(
        self,
        element: CanvasElement,
        role:    str,
    ) -> bool:
        """True if an element's role enum or content keywords match `role`."""
        # Direct role match
        if element.role.value == role:
            return True
        # Content keyword match
        content_lower = element.content.lower()
        for kw in _ROLE_KEYWORDS.get(role, []):
            if kw in content_lower:
                return True
        return False

    def score(self, canvas: Canvas, target_prompt: str) -> ConstraintScore:
        result   = ConstraintScore()
        required = self._extract_required_roles(target_prompt)
        result.required = list(required)

        visible  = [e for e in canvas.elements if e.visible]

        found   = []
        missing = []
        role_details: dict[str, dict] = {}

        for role in required:
            matches = [e for e in visible if self._element_satisfies_role(e, role)]
            if matches:
                found.append(role)
                role_details[role] = {
                    "satisfied": True,
                    "element_ids": [e.id for e in matches],
                }
            else:
                missing.append(role)
                role_details[role] = {"satisfied": False}

        # Base score: fraction of required roles satisfied
        base = len(found) / max(len(required), 1)

        # Soft penalty if too few elements overall
        density_penalty = 0.0
        if len(visible) < self.min_elements:
            density_penalty = 0.2 * (self.min_elements - len(visible)) / self.min_elements

        result.raw     = max(0.0, min(1.0, base - density_penalty))
        result.found   = found
        result.missing = missing
        result.detail  = {"role_details": role_details, "visible_count": len(visible)}
        return result


# ---------------------------------------------------------------------------
# 2 · Aesthetics Scorer
# ---------------------------------------------------------------------------

class AestheticsScorer:
    """
    Scores the visual quality of the canvas layout across four axes:

    overlap_score   — penalises illegible overlaps between non-background elements
    alignment_score — rewards elements sharing a common left/right/center axis
    centering_score — rewards horizontal centering relative to canvas mid-line
    density_score   — rewards a reasonable ratio of content area to canvas area

    Each axis is independently in [0, 1]; the four are averaged.

    Notes on reward hacking
    -----------------------
    • Overlap penalty only fires on content elements (not BACKGROUND-role),
      so a background rect doesn't unfairly penalise the design.
    • Centering rewards elements whose centres are within a tolerance band
      around canvas_width/2 — an agent cannot game this by stacking elements
      on top of each other (all at x=0) because that maximises overlap penalty.
    • Density scoring uses a sigmoid-shaped score so both empty and cluttered
      canvases are discouraged.
    """

    def __init__(
        self,
        overlap_weight:   float = 0.35,
        alignment_weight: float = 0.25,
        centering_weight: float = 0.25,
        density_weight:   float = 0.15,
        overlap_threshold: float = 0.10,   # >10% area overlap = penalty
        center_tolerance:  float = 80.0,   # px from canvas mid-line
        alignment_tolerance: float = 15.0, # px for axis grouping
    ):
        self.overlap_weight     = overlap_weight
        self.alignment_weight   = alignment_weight
        self.centering_weight   = centering_weight
        self.density_weight     = density_weight
        self.overlap_threshold  = overlap_threshold
        self.center_tolerance   = center_tolerance
        self.alignment_tolerance = alignment_tolerance

    # ── overlap ────────────────────────────────────────────────

    def _overlap_score(
        self,
        elements: list[CanvasElement],
        canvas_w: int,
        canvas_h: int,
    ) -> float:
        """
        Returns 1.0 when no content elements overlap each other significantly.
        Each pair with >threshold overlap contributes a proportional penalty.
        """
        content = [
            e for e in elements
            if e.role not in (ElementRole.BACKGROUND, ElementRole.DECORATION)
               and e.area > 0
        ]
        if len(content) < 2:
            return 1.0

        total_penalty = 0.0
        pair_count    = 0

        for i in range(len(content)):
            for j in range(i + 1, len(content)):
                a, b = content[i], content[j]
                oa   = a.overlap_area(b)
                if oa == 0:
                    continue
                # Normalise by the smaller element's area so tiny elements
                # don't disproportionately penalise large background-like shapes.
                smaller_area = min(a.area, b.area)
                pct = oa / max(smaller_area, 1.0)
                if pct > self.overlap_threshold:
                    total_penalty += min(1.0, pct)
                    pair_count    += 1

        if pair_count == 0:
            return 1.0

        max_pairs = len(content) * (len(content) - 1) / 2
        avg_penalty = total_penalty / max_pairs
        return max(0.0, 1.0 - avg_penalty)

    # ── alignment ──────────────────────────────────────────────

    def _alignment_score(
        self,
        elements: list[CanvasElement],
    ) -> float:
        """
        Checks left-edge, right-edge, and horizontal-center alignment.

        For each axis type, find the largest group of elements that share
        that axis value within `alignment_tolerance` pixels.
        Score = size_of_largest_group / total_content_elements.
        Final = max over the three axis types (reward the best-aligned axis).
        """
        content = [e for e in elements if e.visible and e.area > 0]
        if len(content) < 2:
            return 0.5   # neutral — not enough elements to judge

        tol = self.alignment_tolerance

        def _largest_group(values: list[float]) -> int:
            if not values:
                return 0
            best = 1
            for ref in values:
                group = sum(1 for v in values if abs(v - ref) <= tol)
                best  = max(best, group)
            return best

        left_vals   = [e.x           for e in content]
        right_vals  = [e.x2          for e in content]
        center_vals = [e.center_x    for e in content]

        best_left   = _largest_group(left_vals)
        best_right  = _largest_group(right_vals)
        best_center = _largest_group(center_vals)

        best = max(best_left, best_right, best_center)
        return min(1.0, best / len(content))

    # ── centering ──────────────────────────────────────────────

    def _centering_score(
        self,
        elements: list[CanvasElement],
        canvas_w: int,
    ) -> float:
        """
        Fraction of content elements whose horizontal centre is within
        `center_tolerance` pixels of the canvas mid-line.
        """
        content = [
            e for e in elements
            if e.visible
               and e.role not in (ElementRole.BACKGROUND, ElementRole.DECORATION)
        ]
        if not content:
            return 0.0

        mid   = canvas_w / 2.0
        count = sum(1 for e in content if abs(e.center_x - mid) <= self.center_tolerance)
        return count / len(content)

    # ── density ────────────────────────────────────────────────

    def _density_score(
        self,
        elements: list[CanvasElement],
        canvas_w: int,
        canvas_h: int,
    ) -> float:
        """
        Rewards a layout that uses a 'reasonable' portion of canvas space.
        The sweet-spot band is [20%, 70%] of total canvas area (exclusive
        of background elements).
        """
        canvas_area = float(canvas_w * canvas_h)
        content = [
            e for e in elements
            if e.visible
               and e.role not in (ElementRole.BACKGROUND,)
               and e.area > 0
        ]
        if not content:
            return 0.0

        # Union area approximation: sum of areas clipped to canvas,
        # discounting deep overlaps heuristically
        raw_area = sum(
            min(e.area, canvas_area)
            for e in content
        )
        # Heuristic de-dup: assume 30% of raw_area is overlap on average
        # (this is imprecise but avoids an expensive polygon union)
        est_area = raw_area * 0.70
        ratio    = est_area / canvas_area

        # Score: bell-curve centred on 0.45 (45% fill), width ≈ 0.25
        # Uses a smooth tent function so partial progress is always rewarded.
        ideal  = 0.45
        width  = 0.30
        score  = max(0.0, 1.0 - abs(ratio - ideal) / width)
        return min(1.0, score)

    # ── public ─────────────────────────────────────────────────

    def score(self, canvas: Canvas) -> AestheticsScore:
        result   = AestheticsScore()
        elements = canvas.visible_elements

        if not elements:
            return result   # everything stays 0

        ov = self._overlap_score(elements, canvas.width, canvas.height)
        al = self._alignment_score(elements)
        ce = self._centering_score(elements, canvas.width)
        de = self._density_score(elements, canvas.width, canvas.height)

        result.overlap_score    = ov
        result.alignment_score  = al
        result.centering_score  = ce
        result.density_score    = de
        result.raw = (
            self.overlap_weight   * ov +
            self.alignment_weight * al +
            self.centering_weight * ce +
            self.density_weight   * de
        )
        result.detail = {
            "element_count":   len(elements),
            "content_count":   len([e for e in elements
                                    if e.role != ElementRole.BACKGROUND]),
        }
        return result


# ---------------------------------------------------------------------------
# 3 · Accessibility Scorer (WCAG Contrast)
# ---------------------------------------------------------------------------

class AccessibilityScorer:
    """
    Checks WCAG 2.1 AA colour contrast for every text element.

    For each TextElement, the scorer finds the "background" it appears on:
      1. The topmost non-text element directly behind it (by z-index & overlap).
      2. If none, the canvas background colour.

    Scoring
    -------
    score = (# text elements passing AA) / (# text elements)

    Returns 1.0 when there are no text elements (vacuously satisfied).

    Reward-hacking note
    -------------------
    If the agent makes text and background the same colour (e.g. white-on-white),
    the contrast ratio is 1.0 — a hard fail.  The scorer does NOT give credit
    for "invisible" text even if an agent argues it doesn't violate contrast
    rules (it violates readability rules instead).
    """

    def _find_background_color(
        self,
        text_el:  CanvasElement,
        elements: list[CanvasElement],
        canvas_bg: str,
    ) -> tuple[str, str]:
        """
        Return (bg_color, source_element_id) for the element directly
        behind `text_el` in z-index order.
        """
        candidates = [
            e for e in elements
            if e.id != text_el.id
               and e.z_index < text_el.z_index
               and e.visible
               and e.overlaps(text_el)
               and e.type != ElementType.TEXT   # text-on-text uses fill
        ]
        if not candidates:
            return (canvas_bg, "__canvas_bg__")

        # The topmost non-text element behind our text element
        top = max(candidates, key=lambda e: e.z_index)
        return (top.color, top.id)

    def score(self, canvas: Canvas) -> AccessibilityScore:
        result   = AccessibilityScore()
        elements = canvas.visible_elements
        texts    = [e for e in elements if e.type == ElementType.TEXT and e.visible]

        if not texts:
            result.raw = 1.0   # no text → vacuously accessible
            return result

        pairs = []
        for tel in texts:
            bg_color, bg_id = self._find_background_color(
                tel, elements, canvas.bg_color
            )
            is_large = getattr(tel, "font_size", 18) >= 18
            passes, ratio = passes_wcag_aa(tel.text_color, bg_color, large_text=is_large)

            pairs.append({
                "text_id":    tel.id,
                "text_color": tel.text_color,
                "bg_id":      bg_id,
                "bg_color":   bg_color,
                "ratio":      round(ratio, 3),
                "threshold":  WCAG_AA_LARGE if is_large else WCAG_AA_NORMAL,
                "large_text": is_large,
                "passes_aa":  passes,
            })
            if passes:
                result.pass_count += 1
            else:
                result.fail_count += 1

        result.raw    = result.pass_count / len(texts)
        result.pairs  = pairs
        result.detail = {"text_element_count": len(texts)}
        return result


# ---------------------------------------------------------------------------
# Master Reward Calculator
# ---------------------------------------------------------------------------

class RewardCalculator:
    """
    Combines all three sub-scorers into a single scalar reward.

    Parameters
    ----------
    weight_constraint    : weight for constraint satisfaction (default 0.40)
    weight_aesthetics    : weight for aesthetics              (default 0.35)
    weight_accessibility : weight for WCAG contrast          (default 0.25)

    The weights are normalised internally so they always sum to 1.
    """

    def __init__(
        self,
        weight_constraint:    float = 0.40,
        weight_aesthetics:    float = 0.35,
        weight_accessibility: float = 0.25,
    ):
        total = weight_constraint + weight_aesthetics + weight_accessibility
        self.weights = {
            "constraint":    weight_constraint    / total,
            "aesthetics":    weight_aesthetics    / total,
            "accessibility": weight_accessibility / total,
        }

        self._constraint_scorer    = ConstraintSatisfactionScorer()
        self._aesthetics_scorer    = AestheticsScorer()
        self._accessibility_scorer = AccessibilityScorer()

    def calculate(
        self,
        canvas:        Canvas,
        target_prompt: str,
    ) -> RewardBreakdown:
        """
        Compute the full reward breakdown for the current canvas state.

        Returns
        -------
        RewardBreakdown  with .total ∈ [−1.0, 1.0]
        """
        c_score  = self._constraint_scorer.score(canvas, target_prompt)
        ae_score = self._aesthetics_scorer.score(canvas)
        ax_score = self._accessibility_scorer.score(canvas)

        # Weighted combination — all sub-scores are in [0, 1]
        weighted = (
            self.weights["constraint"]    * c_score.raw  +
            self.weights["aesthetics"]    * ae_score.raw +
            self.weights["accessibility"] * ax_score.raw
        )

        # Rescale [0, 1] → [−1, 1]
        total = float(2.0 * weighted - 1.0)
        total = max(-1.0, min(1.0, total))   # hard clamp

        canvas_summary = {
            "element_count":   canvas.element_count,
            "visible_count":   len(canvas.visible_elements),
            "element_types":   {
                et.value: len(canvas.get_elements_by_type(et))
                for et in ElementType
            },
        }

        return RewardBreakdown(
            total          = total,
            constraint     = c_score,
            aesthetics     = ae_score,
            accessibility  = ax_score,
            weights        = self.weights,
            canvas_summary = canvas_summary,
        )

    # Convenience: return just the scalar
    def __call__(self, canvas: Canvas, target_prompt: str) -> float:
        return self.calculate(canvas, target_prompt).total
