#!/usr/bin/env python3
"""
demo.py — MarketCanvas-Env End-to-End Demonstration
=====================================================

Simulates an RL agent building a "Summer Sale" email banner from scratch,
step by step, on the MarketCanvasEnv.

What this script shows
-----------------------
  1.  Environment initialisation with a target prompt
  2.  Programmatic actions (high-level semantic + low-level computer-use)
  3.  Per-step reward breakdown printed to the terminal
  4.  Final canvas rendered and saved as a PNG

Run
---
  python demo.py                        # default Summer Sale prompt
  python demo.py --prompt "..."         # custom prompt
  python demo.py --save outputs/out.png # custom output path
  python demo.py --steps                # show full state at each step
  python demo.py --no-color             # plain ASCII output

Output
------
  outputs/final_canvas.png   — rendered 800×600 canvas image
  (terminal)                 — per-step reward table + final breakdown
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rl.environment import MarketCanvasEnv
from rl.reward import RewardCalculator

# ---------------------------------------------------------------------------
# Terminal colours (degrade gracefully if unsupported)
# ---------------------------------------------------------------------------

USE_COLOR = sys.stdout.isatty()   # overridden by --no-color

class C:
    """ANSI colour helpers — all return plain strings when colour disabled."""
    @staticmethod
    def _wrap(code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if USE_COLOR else text

    green   = staticmethod(lambda t: C._wrap("92", t))
    red     = staticmethod(lambda t: C._wrap("91", t))
    yellow  = staticmethod(lambda t: C._wrap("93", t))
    cyan    = staticmethod(lambda t: C._wrap("96", t))
    bold    = staticmethod(lambda t: C._wrap("1",  t))
    dim     = staticmethod(lambda t: C._wrap("2",  t))
    magenta = staticmethod(lambda t: C._wrap("95", t))


# ---------------------------------------------------------------------------
# Reward bar renderer
# ---------------------------------------------------------------------------

def reward_bar(value: float, width: int = 20) -> str:
    """Render a small ASCII progress bar for a score in [0, 1]."""
    filled = max(0, min(width, int(value * width)))
    bar    = "█" * filled + "░" * (width - filled)
    pct    = f"{value * 100:5.1f}%"
    if value >= 0.8:
        return C.green(f"[{bar}] {pct}")
    elif value >= 0.5:
        return C.yellow(f"[{bar}] {pct}")
    else:
        return C.red(f"[{bar}] {pct}")


def total_bar(value: float, width: int = 20) -> str:
    """Render a bar for the total reward in [−1, 1], centred at 0."""
    norm   = (value + 1.0) / 2.0   # map −1..1 → 0..1
    filled = max(0, min(width, int(norm * width)))
    bar    = "█" * filled + "░" * (width - filled)
    sign   = "+" if value >= 0 else ""
    label  = f"{sign}{value:.4f}"
    if value >= 0.5:
        return C.green(f"[{bar}] {label}")
    elif value >= 0.0:
        return C.yellow(f"[{bar}] {label}")
    else:
        return C.red(f"[{bar}] {label}")


# ---------------------------------------------------------------------------
# Pretty printers
# ---------------------------------------------------------------------------

SEP  = C.dim("─" * 62)
SEP2 = C.dim("═" * 62)

def print_header(prompt: str) -> None:
    print()
    print(SEP2)
    print(C.bold(C.cyan("  MarketCanvas-Env  ·  End-to-End Demo")))
    print(SEP2)
    print(f"  {C.bold('Target prompt:')}")
    # Word-wrap at 56 chars
    words, line = prompt.split(), ""
    for w in words:
        if len(line) + len(w) + 1 > 56:
            print(f"    {C.yellow(line)}")
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        print(f"    {C.yellow(line)}")
    print(SEP2)


def print_step_header(step: int, action: dict) -> None:
    atype = action.get("type", "?")
    role  = action.get("role", "")
    etype = action.get("element_type", "")
    label_parts = [atype]
    if etype:
        label_parts.append(etype)
    if role:
        label_parts.append(f"role={role}")
    label = " · ".join(label_parts)
    print(f"\n{SEP}")
    print(f"  {C.bold(f'Step {step:>2}')}  {C.cyan(label)}")
    print(SEP)


def print_reward_table(bd: dict, shaped: float) -> None:
    scores = bd.get("scores", {})
    c  = scores.get("constraint",    {})
    ae = scores.get("aesthetics",    {})
    ax = scores.get("accessibility", {})

    print(f"  {C.bold('Reward breakdown')}")
    print(f"    {'Constraint satisfaction':28s}  {reward_bar(c.get('raw', 0))}")

    # Show missing roles if any
    missing = c.get("missing", [])
    if missing:
        print(f"    {C.dim('  missing roles: ' + ', '.join(missing))}")
    else:
        print(f"    {C.dim('  required roles: ' + ', '.join(c.get('found', [])))}")

    print(f"    {'Aesthetics (layout quality)':28s}  {reward_bar(ae.get('raw', 0))}")
    ov_val = f"{ae.get('overlap',   0):.3f}"
    al_val = f"{ae.get('alignment', 0):.3f}"
    ce_val = f"{ae.get('centering', 0):.3f}"
    print(f"    {C.dim('  overlap'):28s}  {C.dim(ov_val)}")
    print(f"    {C.dim('  alignment'):28s}  {C.dim(al_val)}")
    print(f"    {C.dim('  centering'):28s}  {C.dim(ce_val)}")
    print(f"    {'Accessibility (WCAG AA)':28s}  {reward_bar(ax.get('raw', 0))}")

    # Show contrast pairs
    for p in ax.get("pairs", []):
        icon  = C.green("✅") if p.get("passes_aa") else C.red("❌")
        ratio = p.get("ratio", 0)
        tc = p.get('text_color', '')
        bc = p.get('bg_color', '')
        pair_str = f'  {icon} ratio {ratio:.2f}:1  text={tc}  bg={bc}'
        print(f"    {C.dim(pair_str)}")

    print(f"    {'─'*54}")
    print(f"    {'Total reward':28s}  {total_bar(bd.get('total', 0))}")
    print(f"    {'Shaped step reward':28s}  {C.magenta(f'{shaped:+.4f}')}")


def print_element_list(canvas_state: dict, highlight_id: str = "") -> None:
    elements = canvas_state.get("elements", [])
    if not elements:
        print(f"  {C.dim('  (no elements yet)')}")
        return
    for el in sorted(elements, key=lambda e: e.get("z_index", 0)):
        marker = C.green("▶ ") if el["id"] == highlight_id else "  "
        role   = el.get("role", "?")
        etype  = el.get("type", "?")
        x, y   = el.get("x", 0), el.get("y", 0)
        w, h   = el.get("width", 0), el.get("height", 0)
        color  = el.get("color", "")
        content = el.get("content", "")[:28]
        print(
            f"  {marker}{C.bold(el['id'])}  "
            f"{C.cyan(f'{etype:5s}')}  "
            f"{C.yellow(f'{role:12s}')}  "
            f"{C.dim(f'({x:.0f},{y:.0f}) {w:.0f}×{h:.0f}  {color}')}"
            + (f"  {C.dim(repr(content))}" if content else "")
        )


def print_canvas_summary(state: dict) -> None:
    canvas   = state.get("canvas", {})
    elements = state.get("elements", [])
    rels     = state.get("spatial_relationships", [])
    overlaps = [r for r in rels if r.get("relationship") == "overlaps"]
    print(
        f"  {C.dim('canvas')} {canvas.get('width')}×{canvas.get('height')}  "
        f"{C.bold(str(canvas.get('element_count', 0)))} elements  "
        f"{C.dim(str(len(rels)))} relationships  "
        + (C.red(f"{len(overlaps)} overlaps") if overlaps else C.green("no overlaps"))
    )


# ---------------------------------------------------------------------------
# Episode steps
# ---------------------------------------------------------------------------

EPISODE_STEPS = [
    # ── Step 1: white background ────────────────────────────────────────
    {
        "action": {
            "type":         "add_element",
            "element_type": "shape",
            "x": 0, "y": 0, "width": 800, "height": 600,
            "color":        "#FAFAF8",
            "text_color":   "#000000",
            "content":      "",
            "role":         "background",
            "z_index":      0,
        },
        "note": "Lay down a clean off-white background first.",
    },
    # ── Step 2: sky-blue image placeholder ──────────────────────────────
    {
        "action": {
            "type":         "add_element",
            "element_type": "image",
            "x": 0, "y": 0, "width": 800, "height": 340,
            "color":        "#5BA4CF",
            "text_color":   "#FFFFFF",
            "content":      "Summer beach scene",
            "role":         "image",
            "alt_text":     "A bright summer beach scene with golden sand",
            "z_index":      1,
        },
        "note": "Hero image occupies the top half — classic email-banner layout.",
    },
    # ── Step 3: dark overlay strip for headline legibility ──────────────
    {
        "action": {
            "type":         "add_element",
            "element_type": "shape",
            "x": 0, "y": 220, "width": 800, "height": 120,
            "color":        "#0D1B2A",
            "text_color":   "#FFFFFF",
            "content":      "",
            "role":         "background",
            "opacity":      0.78,
            "z_index":      2,
        },
        "note": "Dark overlay strip makes the headline text legible over the image.",
    },
    # ── Step 4: main headline ────────────────────────────────────────────
    {
        "action": {
            "type":         "add_element",
            "element_type": "text",
            "x": 80, "y": 238, "width": 640, "height": 84,
            "color":        "#0D1B2A",
            "text_color":   "#FFFFFF",
            "content":      "☀  SUMMER SALE  —  Up to 60% Off",
            "role":         "headline",
            "font_size":    34,
            "font_weight":  "bold",
            "text_align":   "center",
            "z_index":      3,
        },
        "note": "White headline on dark strip → contrast ratio ~18:1 (AAA grade).",
    },
    # ── Step 5: sub-headline ─────────────────────────────────────────────
    {
        "action": {
            "type":         "add_element",
            "element_type": "text",
            "x": 160, "y": 358, "width": 480, "height": 44,
            "color":        "#FAFAF8",
            "text_color":   "#444444",
            "content":      "Curated styles for the season",
            "role":         "subheadline",
            "font_size":    16,
            "font_weight":  "normal",
            "text_align":   "center",
            "z_index":      3,
        },
        "note": "Sub-headline gives breathing room between headline and CTA.",
    },
    # ── Step 6: golden CTA button ────────────────────────────────────────
    {
        "action": {
            "type":         "add_element",
            "element_type": "shape",
            "x": 300, "y": 420, "width": 200, "height": 58,
            "color":        "#F5A623",
            "text_color":   "#1A1A1A",
            "content":      "Shop the Sale",
            "role":         "cta",
            "border_radius": 6,
            "z_index":      4,
        },
        "note": "Golden CTA on white → contrast ~7.2:1 (AAA). Centred at x=400.",
    },
    # ── Step 7: fine-print / body copy ────────────────────────────────────
    {
        "action": {
            "type":         "add_element",
            "element_type": "text",
            "x": 200, "y": 498, "width": 400, "height": 32,
            "color":        "#FAFAF8",
            "text_color":   "#888888",
            "content":      "Offer valid through August 31 · T&Cs apply",
            "role":         "body",
            "font_size":    11,
            "font_weight":  "normal",
            "text_align":   "center",
            "z_index":      3,
        },
        "note": "Legal fine-print — small, muted, centred at the bottom.",
    },
    # ── Step 8: low-level tweak — nudge CTA 2px right via mouse drag ─────
    {
        "action": {
            "type": "mouse_drag",
            "x1": 400, "y1": 449,   # centre of CTA button
            "x2": 402, "y2": 449,   # 2px right
        },
        "note": "Low-level tweak: mouse_drag nudges CTA pixel-perfectly.",
    },
    # ── Step 9: keyboard update — append emoji to headline ───────────────
    {
        "action": {
            "type": "mouse_move",
            "x": 400, "y": 270,   # over the headline element
        },
        "note": "Mouse move — preparing for a keyboard interaction.",
    },
    {
        "action": {
            "type": "mouse_click",
        },
        "note": "Click focuses the headline element.",
    },
    # ── Step 10: submit ───────────────────────────────────────────────────
    {
        "action": {"type": "submit"},
        "note": "Agent signals the design is complete.",
    },
]


# ---------------------------------------------------------------------------
# Main demo
# ---------------------------------------------------------------------------

def run_demo(
    prompt:     str,
    save_path:  str,
    show_state: bool,
) -> None:

    global USE_COLOR

    env = MarketCanvasEnv(
        max_steps   = len(EPISODE_STEPS) + 5,
        render_mode = "rgb_array",
        reward_weights = {
            "constraint":    0.40,
            "aesthetics":    0.35,
            "accessibility": 0.25,
        },
        seed = 42,
    )

    obs, info = env.reset(target_prompt=prompt)

    print_header(prompt)
    print(f"\n  Environment  : {C.bold(repr(env))}")
    print(f"  Max steps    : {C.bold(str(env.max_steps))}")
    print(f"  Reward range : {C.bold('[−1.0 → +1.0]')}")
    print(f"  Canvas       : {C.bold('800 × 600 px')}")

    episode_log: list[dict[str, Any]] = []

    for i, step_spec in enumerate(EPISODE_STEPS, start=1):
        action = step_spec["action"]
        note   = step_spec.get("note", "")

        print_step_header(i, action)
        if note:
            print(f"  {C.dim('Note: ' + note)}")

        obs, shaped_reward, terminated, truncated, info = env.step(action)

        # Action result
        if action.get("type") != "submit":
            ok  = info.get("action_success", False)
            msg = info.get("action_message", "")
            eid = info.get("action_element_id", "")
            status = C.green("✓  " + msg) if ok else C.red("✗  " + msg)
            print(f"\n  Action result : {status}")
            if eid:
                print(f"  Element ID    : {C.bold(eid)}")

        # Canvas state
        canvas_state = env.get_canvas_state()
        print()
        print_canvas_summary(canvas_state)

        if show_state:
            print(f"\n  {C.bold('Elements:')}")
            new_id = info.get("action_element_id", "")
            print_element_list(canvas_state, highlight_id=new_id)

        # Reward table
        bd = info.get("reward_breakdown")
        if bd:
            print()
            print_reward_table(bd, shaped_reward)
            episode_log.append({
                "step":   i,
                "action": action.get("type"),
                "role":   action.get("role", ""),
                "reward_total": bd.get("total", 0),
                "shaped":       shaped_reward,
            })

        if terminated or truncated:
            break

    # ── Final summary ──────────────────────────────────────────────────
    print(f"\n{SEP2}")
    print(C.bold(C.cyan("  Final Design Summary")))
    print(SEP2)

    # Compute final breakdown fresh (no shaping)
    calc     = RewardCalculator()
    final_bd = calc.calculate(env.canvas, prompt)

    print(f"\n  {C.bold('Element inventory:')}")
    print_element_list(env.get_canvas_state())

    print(f"\n  {C.bold('Final reward breakdown:')}")
    print(final_bd.pretty())

    print(f"\n  {C.bold('Episode stats:')}")
    print(f"    Steps taken       : {env.step_count}")
    print(f"    Cumulative reward  : {C.bold(f'{env.episode_reward:+.4f}')}")
    print(f"    Final total reward : {total_bar(final_bd.total)}")

    # ── Reward progression table ───────────────────────────────────────
    if episode_log:
        print(f"\n  {C.bold('Reward progression:')}")
        print(f"  {'Step':>4}  {'Action':<22}  {'Role':<12}  {'Total':>8}  {'Shaped':>8}")
        print(f"  {'─'*4}  {'─'*22}  {'─'*12}  {'─'*8}  {'─'*8}")
        for entry in episode_log:
            total_r = entry["reward_total"]
            shaped  = entry["shaped"]
            t_str   = C.green(f"{total_r:+.4f}") if total_r > 0 else C.red(f"{total_r:+.4f}")
            s_str   = C.green(f"{shaped:+.4f}") if shaped > 0 else C.red(f"{shaped:+.4f}")
            print(
                f"  {entry['step']:>4}  {entry['action']:<22}  "
                f"{entry['role']:<12}  {t_str}  {s_str}"
            )

    # ── Save PNG ───────────────────────────────────────────────────────
    out_path = Path(save_path)
    saved    = env.save_png(str(out_path))
    print(f"\n  {C.bold('Canvas PNG saved:')} {C.green(saved)}")
    size_kb = Path(saved).stat().st_size // 1024
    print(f"  File size: {size_kb} KB")

    # ── Semantic state snippet ─────────────────────────────────────────
    print(f"\n  {C.bold('Semantic state (excerpt):')}")
    state = env.get_canvas_state()
    excerpt = {
        "canvas":   state["canvas"],
        "elements": [
            {k: v for k, v in e.items()
             if k in ("id", "type", "role", "x", "y", "width", "height",
                      "color", "text_color", "content", "z_index")}
            for e in state["elements"]
        ],
    }
    print(json.dumps(excerpt, indent=4, ensure_ascii=False)[:2000])

    print(f"\n{SEP2}")
    print(C.bold(C.green("  Demo complete.")))
    print(SEP2)
    print()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="MarketCanvas-Env end-to-end demo",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--prompt", "-p",
        default=(
            "Create a Summer Sale email banner with a bold headline, "
            "a golden CTA button, a hero image, and WCAG-compliant contrast"
        ),
        help="Target design prompt (default: Summer Sale banner)",
    )
    parser.add_argument(
        "--save", "-o",
        default="outputs/final_canvas.png",
        help="Output PNG path (default: outputs/final_canvas.png)",
    )
    parser.add_argument(
        "--steps", "-s",
        action="store_true",
        help="Print full element list after each step",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colour output",
    )
    args = parser.parse_args()

    global USE_COLOR
    if args.no_color:
        USE_COLOR = False

    run_demo(
        prompt     = args.prompt,
        save_path  = args.save,
        show_state = args.steps,
    )


if __name__ == "__main__":
    main()
