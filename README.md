# MarketCanvas-Env

A minimalist 2D design-canvas RL environment with an MCP server interface.
LLM agents and RL policies can iteratively design marketing assets (email
banners, landing-page headers, product announcements) and receive structured
reward signals based on constraint satisfaction, layout aesthetics, and WCAG
accessibility compliance.

```
┌──────────────────────────────────────────────────────┐
│             MarketCanvas  800 × 600 px               │
│  ┌──────────────────────────────────────────────┐   │
│  │  ☀  SUMMER SALE — Up to 60% Off             │   │  ← headline (TextElement)
│  ├──────────────────────────────────────────────┤   │
│  │           [ hero image placeholder ]         │   │  ← ImageElement
│  ├──────────────────────────────────────────────┤   │
│  │              [ Shop Now ]                    │   │  ← CTA (ShapeElement)
│  └──────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────┘
   Reward: +0.9558  Constraint 1.0 · Aesthetics 0.94 · WCAG 1.0
```

---

## Quick start

```bash
# 1. Clone / unzip the project
cd marketcanvas_env

# 2. Install dependencies  (Pillow + numpy are the only hard requirements)
pip install pillow numpy

# 3. Run the end-to-end demo
python demo.py

# 4. Run the full test suite
python tests/run_tests.py
```

---

## Project structure

```
marketcanvas_env/
│
├── canvas/                  # Core 2D canvas engine
│   ├── elements.py          #   CanvasElement dataclasses (Text, Shape, Image)
│   ├── canvas.py            #   800×600 canvas with CRUD + action dispatcher
│   └── renderer.py          #   PIL painter's-algorithm renderer → RGB / PNG
│
├── rl/                      # Reinforcement Learning layer
│   ├── spaces.py            #   gymnasium-compatible space shim (no dependency)
│   ├── environment.py       #   MarketCanvasEnv — full gymnasium.Env wrapper
│   └── reward.py            #   Heuristic reward: constraint + aesthetics + WCAG
│
├── mcp/                     # Model Context Protocol server
│   ├── protocol.py          #   JSON-RPC 2.0 over stdio (no mcp SDK needed)
│   └── server.py            #   MCPServer — 5 tools, full lifecycle
│
├── tests/                   # Unit test suite (186 tests)
│   ├── test_canvas.py       #   75 canvas engine tests
│   ├── test_reward.py       #   57 reward function tests
│   ├── test_environment.py  #   54 gymnasium env tests
│   └── run_tests.py         #   Self-contained runner (no pytest needed)
│
├── outputs/                 # Generated PNGs (git-ignored)
├── demo.py                  # End-to-end demo script
├── WRITEUP.md               # Design rationale + scaling analysis
└── requirements.txt         # Dependencies (annotated)
```

---

## Canvas engine (`canvas/`)

### Element types

| Type | Class | Key extra properties |
|------|-------|----------------------|
| `text` | `TextElement` | `font_size`, `font_weight`, `text_align` |
| `shape` | `ShapeElement` | `border_radius`, `border_color`, `border_width` |
| `image` | `ImageElement` | `alt_text`, `asset_url`, `object_fit` |

All elements share: `id`, `type`, `role`, `x`, `y`, `width`, `height`,
`z_index`, `color`, `text_color`, `content`, `opacity`, `visible`.

### Semantic roles

`headline` · `subheadline` · `body` · `cta` · `image` · `background` · `decoration` · `unassigned`

Roles drive both the constraint scorer and the spatial-relationship tree.

### Canvas actions

**High-level (semantic UI):**

```python
canvas.add_element("text", x=100, y=30, width=600, height=80,
                   content="Summer Sale", role="headline",
                   color="#FFFFFF", text_color="#1A1A2E", font_size=32)

canvas.move_element(element_id, new_x=200, new_y=50)
canvas.resize_element(element_id, new_width=500, new_height=100)
canvas.change_element_color(element_id, color="#FF5733", text_color="#FFF")
canvas.update_content(element_id, "New headline text")
canvas.delete_element(element_id)
canvas.set_z_index(element_id, 5)
canvas.bring_to_front(element_id)
canvas.send_to_back(element_id)
canvas.set_visibility(element_id, False)
```

**Low-level (computer use):**

```python
canvas.mouse_move(x=400, y=300)
canvas.mouse_click(button="left")          # focuses element under cursor
canvas.mouse_drag(x1=200, y1=450,
                  x2=250, y2=450)          # moves element under (x1,y1)
canvas.keyboard_type("new text")           # appends to focused element
```

**Unified dispatcher** (used by the Gym env and MCP server):

```python
canvas.execute_action({
    "type": "add_element",
    "element_type": "shape",
    "x": 300, "y": 440, "width": 200, "height": 60,
    "color": "#FFD700", "text_color": "#000000",
    "content": "Shop Now", "role": "cta",
})
```

### Semantic state (observation)

```python
state = canvas.get_semantic_state()
# {
#   "canvas": {"width": 800, "height": 600, "element_count": 4, ...},
#   "cursor": {"x": 0.0, "y": 0.0},
#   "elements": [
#     {"id": "a1b2c3d4", "type": "shape", "role": "background",
#      "x": 0, "y": 0, "width": 800, "height": 600, ...},
#     ...
#   ],
#   "spatial_relationships": [
#     {"element_a": "...", "element_b": "...", "relationship": "below", "gap_px": 20},
#     ...
#   ]
# }
```

---

## Reward function (`rl/reward.py`)

```
R = 2 × (0.40·S_constraint + 0.35·S_aesthetics + 0.25·S_accessibility) − 1
```

| Sub-score | Range | What it measures |
|-----------|-------|-----------------|
| Constraint | 0–1 | Required roles (headline, CTA, image) present and visible |
| Aesthetics | 0–1 | No overlaps · alignment · centering · density |
| Accessibility | 0–1 | WCAG 2.1 AA contrast ratio for every text element |

```python
from rl.reward import RewardCalculator

calc = RewardCalculator(
    weight_constraint=0.40,
    weight_aesthetics=0.35,
    weight_accessibility=0.25,
)

breakdown = calc.calculate(canvas, target_prompt="headline and CTA button")
print(breakdown.pretty())
# ────────────────────────────────────────────
#   TOTAL REWARD : +0.9558  (range −1 → +1)
#   Constraint   [1.000]   found: headline, cta, image
#   Aesthetics   [0.937]   overlap 1.0 · align 1.0 · center 1.0
#   Accessibility [1.000]  ratio 17.06:1  ✅ PASS
# ────────────────────────────────────────────

scalar = calc(canvas, target_prompt)   # callable shorthand → float
```

---

## Gymnasium environment (`rl/environment.py`)

```python
from rl.environment import MarketCanvasEnv

env = MarketCanvasEnv(
    max_steps=50,
    render_mode="rgb_array",   # or None
    reward_weights={           # optional — defaults shown
        "constraint":    0.40,
        "aesthetics":    0.35,
        "accessibility": 0.25,
    },
    seed=42,
)

# Episode lifecycle
obs, info = env.reset(target_prompt="Summer Sale banner with headline and CTA")

while True:
    action = {"type": "add_element", "element_type": "text", ...}
    obs, reward, terminated, truncated, info = env.step(action)

    print(f"step={env.step_count}  reward={reward:+.4f}")
    print(info["reward_breakdown"])   # full breakdown dict

    if terminated or truncated:
        break

# Render current state
frame = env.render()           # numpy (600, 800, 3) uint8
env.save_png("outputs/my_design.png")
```

### Observation space

```python
Dict({
    "semantic":   Text(max_length=16384),       # JSON DOM string
    "rgb":        Box(0, 255, (600, 800, 3), uint8),  # pixel array
    "step":       Box(0, max_steps, (1,), int32),
    "max_steps":  Box(0, max_steps, (1,), int32),
    "prompt":     Text(max_length=512),
})
```

### Reward shaping

At every step, the environment applies potential-based shaping (Ng et al., 1999):

```
r_shaped(t) = R(t) − γ · R(t−1)     (default γ = 0.99)
```

Positive when the design improves; negative when it regresses. This preserves the optimal policy while densifying the reward signal.

---

## MCP server (`mcp/server.py`)

### Run the server

```bash
python mcp/server.py
```

The server communicates over stdio using the standard
[MCP wire protocol](https://modelcontextprotocol.io/specification)
(Content-Length framed JSON-RPC 2.0). It is compatible with Claude Desktop
and any other MCP-compliant client.

### Claude Desktop configuration

Add to `~/.claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "marketcanvas": {
      "command": "python",
      "args": ["/absolute/path/to/marketcanvas_env/mcp/server.py"]
    }
  }
}
```

### Available tools

| Tool | Description |
|------|-------------|
| `get_canvas_state` | Full JSON DOM tree of the current canvas |
| `execute_action` | Run any canvas action; returns updated state + reward |
| `get_current_reward` | Compute reward breakdown without modifying canvas |
| `reset_canvas` | Clear canvas, start new episode with a prompt |
| `list_elements` | Compact element list with optional role filter |

### Example LLM session

```
User: Design a Summer Sale banner

Claude calls: reset_canvas(target_prompt="Summer Sale banner with headline, image, and CTA")
Claude calls: execute_action({type: add_element, element_type: shape, role: background, ...})
Claude calls: execute_action({type: add_element, element_type: text, role: headline, ...})
Claude calls: execute_action({type: add_element, element_type: image, role: image, ...})
Claude calls: execute_action({type: add_element, element_type: shape, role: cta, ...})
Claude calls: get_current_reward()
→ {"total": 0.9558, "constraint": 1.0, "aesthetics": 0.937, "accessibility": 1.0}
Claude calls: execute_action({type: submit})
```

---

## Demo script

```bash
# Default Summer Sale prompt, saves to outputs/final_canvas.png
python demo.py

# Custom prompt
python demo.py --prompt "Black Friday sale with headline and urgent CTA"

# Show full element list at each step
python demo.py --steps

# Save to a specific path
python demo.py --save my_output/banner.png

# Plain ASCII (no ANSI colours)
python demo.py --no-color
```

---

## Test suite

```bash
# Run all 186 tests (no pytest required)
python tests/run_tests.py

# Verbose output
python tests/run_tests.py -v

# Single file
python tests/run_tests.py test_reward

# With pytest (if installed)
pytest tests/ -v
```

**Coverage:** 75 canvas engine tests · 57 reward function tests · 54 gymnasium env tests

---

## Dependencies

| Package | Purpose | Required? |
|---------|---------|-----------|
| `Pillow` | PIL rendering, PNG export | **Yes** |
| `numpy` | RGB array observations | **Yes** |
| `gymnasium` | RL env base class | No — built-in shim used if missing |
| `mcp` | MCP SDK (FastMCP) | No — built-in protocol.py used if missing |
| `uvicorn` | SSE transport for MCP | No — only needed for HTTP transport |
| `pytest` | Test runner | No — `tests/run_tests.py` used if missing |

Install all:
```bash
pip install pillow numpy gymnasium mcp uvicorn pytest
```

Install minimum:
```bash
pip install pillow numpy
```

---

## Design decisions (summary)

See [WRITEUP.md](WRITEUP.md) for the full analysis. Key choices:

- **Dict action space** over flat Discrete/Box — keeps the space factored and human-interpretable; required for MCP tool compatibility.
- **Dual action modes** (high-level semantic + low-level computer use) — supports both LLM agents and computer-use style RL policies without changing the environment API.
- **Potential-based reward shaping** — dense per-step signal without changing the optimal policy (Ng et al., 1999).
- **Built-in MCP protocol** — implements the JSON-RPC 2.0 wire format from scratch; no SDK dependency; directly auditable.
- **Built-in gymnasium shim** — environment runs standalone with only Pillow + numpy; drops in as a real `gymnasium.Env` when gymnasium is installed.
