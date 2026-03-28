# MarketCanvas-Env — Design Writeup

## 1. State and Action Space Design

### Observation Space

The agent observes the canvas through two complementary representations served simultaneously:

**Semantic State (primary)** — A JSON DOM tree that mirrors a browser's Accessibility Tree. Every element carries its full property set: `id`, `type`, `role`, `x/y/width/height`, `z_index`, `color`, `text_color`, `content`, `opacity`, `visible`, and a derived `bbox`/`center`. The tree also includes pairwise spatial relationships (`overlaps`, `right_of`, `below`, etc.) between all visible elements. This representation is directly consumable by an LLM agent with no preprocessing and is cheap to compute (O(n²) in element count, negligible for n < 100).

**Visual State (RGB array, bonus)** — A rendered `(600, 800, 3) uint8` numpy array produced by the PIL renderer at every step. This enables multimodal training with Vision-Language Models, which can perceive contrast failures, misalignment, and aesthetic issues that are hard to capture heuristically. The two representations are kept independent — a policy can consume either or both.

**Design trade-offs:**
The semantic state has perfect recall but no sense of *gestalt*. A layout where headline text is white on a white background has `text_color="#FFFFFF"` visible in the JSON, but only the RGB frame makes the invisible text perceptually obvious. For training a VLM-based agent, the visual state is essential; for training a text-based LLM, the semantic state alone is sufficient and far cheaper.

### Action Space

Two action spaces are implemented simultaneously and both exposed through the same `step()` dispatcher:

**High-level (Semantic UI) — default and recommended:**
```
add_element(type, x, y, w, h, color, role, …)
move_element(id, new_x, new_y)
resize_element(id, new_w, new_h)
change_element_color(id, color, text_color)
delete_element(id)
update_content(id, content)
set_z_index / bring_to_front / send_to_back
```

**Low-level (Computer Use):**
```
mouse_move(x, y)
mouse_click(button)
mouse_drag(x1, y1, x2, y2)
keyboard_type(text)
```

**Why both?** High-level actions give any policy a tractable credit-assignment problem — each action has a direct, interpretable effect on a named element. Low-level actions support agents trained in the style of computer-use models (e.g., GPT-4o with screen control), where the policy operates on pixel coordinates without knowledge of the DOM. The two modes coexist because the MCP server needs high-level actions (LLMs call named tools) while an RL policy trained with PPO on raw observations might prefer low-level actions for generality across applications.

**Why dict actions instead of a flat integer/continuous space?** A flat Discrete space would require enumerating every (action_type × element_id × parameter) combination — exponential in canvas size. A Dict action space keeps the space factored and human-interpretable, which is essential for LLM compatibility.

---

## 2. Reward Function Design and Loopholes

### Architecture

The reward is a weighted sum of three independent sub-scores, each normalised to [0, 1]:

```
R = 2 × (0.40 · S_constraint + 0.35 · S_aesthetics + 0.25 · S_accessibility) − 1
```

The linear rescaling maps [0, 1] → [−1, 1] so the agent has a negative signal on empty canvases and a positive signal as it improves.

**At every step**, the Gymnasium environment applies potential-based reward shaping (Ng et al., 1999):
```
r_shaped(t) = R(t) − γ · R(t−1)     (γ = 0.99)
```
This gives a dense gradient at every step — positive when the design improves, negative when it regresses — while provably preserving the optimal policy of the original MDP.

### Sub-scores

**S_constraint (weight 0.40)** — The most important signal. Extracts required design roles from the target prompt using a keyword dictionary (headline, cta, image, subheadline, body, background). A role is "satisfied" if at least one *visible* element has a matching `ElementRole` enum or content keyword. Score = fraction of required roles satisfied. Partial credit is given so the gradient is non-zero even with a half-built layout.

**S_aesthetics (weight 0.35)** — Four orthogonal axes averaged with internal weights:
- *Overlap* (35%): penalises content element pairs with >10% bounding-box intersection, normalised by the smaller element's area. Background-role elements are excluded — a background rect correctly covers everything beneath it.
- *Alignment* (25%): finds the largest group of elements sharing a common left/right/centre axis (within ±15px tolerance). Score = group_size / total_content_elements.
- *Centering* (25%): fraction of content elements whose horizontal centre is within 80px of canvas mid-line (x=400).
- *Density* (15%): smooth tent function centred at 45% canvas fill. Both empty (0%) and cluttered (90%+) canvases score low.

**S_accessibility (weight 0.25)** — For every `TextElement`, the scorer traces the z-index stack to find the topmost non-text element directly behind it, then computes the WCAG 2.1 relative luminance formula to get the contrast ratio. Normal text (<18pt) must pass 4.5:1; large text (≥18pt) must pass 3.0:1. Score = fraction of text elements passing AA.

### Known Reward Hacking Surface

| Attack | Mitigation |
|--------|-----------|
| Place invisible elements (opacity=0 or visible=False) to satisfy constraint scorer | Constraint scorer explicitly filters `el.visible == False` |
| Stack all elements at (0,0) to maximise alignment/centering | Overlap penalty fires heavily on any co-located content elements |
| Use white text on white background (ratio=1.0) to "pass" accessibility | Same-colour pairs produce ratio 1.0 — hard fail regardless of element size |
| Satisfy constraint with tiny (1×1 px) elements | Density scorer penalises near-zero canvas fill; tiny elements contribute negligibly to fill score |
| Repeat a single element type (e.g., 50 headlines) to max constraint score | Constraint is binary per role, not count-sensitive; duplicates yield no additional score |
| Add one enormous background-colored shape to inflate density | Background-role elements excluded from density calculation |

**Remaining open attack surfaces (documented for future work):**
- The constraint scorer can be satisfied by content keywords in hidden text (e.g., content="headline cta image" in a single invisible element is already mitigated by visibility check, but a visible 1×1 element with those keywords would satisfy it).
- An agent that learns to produce off-brand colour palettes (e.g., entirely grey) can pass all three scorers while producing an aesthetically poor but technically compliant banner. Fixing this would require a learned aesthetic scorer (e.g., CLIP similarity to a reference image).

---

## 3. Scaling to PPO with 10,000 Parallel Rollouts + VLM

### Anticipated Bottlenecks

**1. VLM inference latency (dominant bottleneck)**
A Vision-Language Model used as a policy requires a forward pass per environment step. At 10,000 parallel workers, even batching 256 observations together yields ~40 sequential batches per step. A 7B-parameter VLM on A100 takes ~50ms per batch → ~2 seconds of inference per global step. With a 50-step episode budget, this compounds to ~100s of wall-clock time per episode — roughly 100× slower than a CNN policy on the same environment.

*Mitigation:* Decouple environment steps from VLM inference using an **async rollout architecture** (e.g., RLlib's async PPO, IMPALA). Workers post observations to a shared queue; a separate VLM inference server (e.g., vLLM with continuous batching) processes them at maximum GPU throughput and returns actions. Workers never block on each other.

**2. Observation serialisation**
Each step produces a `(600, 800, 3) uint8` RGB frame = 1.44 MB. At 10,000 workers × 50 steps = 500,000 observations per epoch, this is **720 GB of raw pixel data** to serialise, transmit, and store in replay buffers per epoch.

*Mitigation:* 
- Use **shared memory** (Python `multiprocessing.shared_memory` or Ray Plasma store) — workers write frames in-place; the learner reads without copying.
- Resize observations to `(224, 224, 3)` for VLM input (standard ViT resolution) — 6× reduction.
- For the semantic state channel, JSON strings average ~2 KB per step — negligible vs. pixel data.

**3. PIL rendering throughput**
The current PIL renderer is single-threaded Python. At 10,000 environments, even 1ms per render = 10s per global step wasted purely in rendering.

*Mitigation:* 
- **Vectorise environments**: run 10,000 envs in subprocesses, each rendering locally (no IPC for images — only the final observation is sent to the learner).
- **Lazy rendering**: only render when the VLM policy actually consumes the RGB observation. For text-only policy evaluation, skip rendering entirely and use the JSON semantic state.
- **Offload to GPU**: replace PIL with a GPU-resident renderer (e.g., a custom CUDA kernel or a WebGL headless context via `pyopengl`). For a 2D canvas with simple primitives, a GPU can render 10,000 frames simultaneously.

**4. Reward function compute**
The heuristic reward includes O(n²) pairwise spatial relationships and WCAG contrast calculations per step. For n=10 elements, this is negligible; for n=50 it becomes ~1,250 pair comparisons × 10,000 workers = 12.5M comparisons per step.

*Mitigation:* 
- Pre-compute bounding-box overlap with a vectorised numpy or CUDA spatial index (e.g., k-d tree or grid hash). 
- Cache the reward until the canvas state actually changes (many low-level steps like `mouse_move` don't alter element geometry).

**5. MCP server as a bottleneck**
The current stdio MCP server is single-threaded and designed for one LLM client. Running 10,000 RL workers through it would immediately saturate it.

*Mitigation:* The MCP server is **not part of the training loop**. For PPO training, workers call `env.step()` directly on their local `MarketCanvasEnv` instance — no network hop. The MCP server is only used for interactive LLM evaluation (human-in-the-loop tool calling). Keep these two paths strictly separated.

### Recommended Architecture for 10k PPO + VLM

```
┌─────────────────────────────────────────────────────┐
│                   Learner Node (A100×8)              │
│   PPO learner ──► gradient update ──► param broadcast│
│   VLM inference server (vLLM, continuous batching)   │
└────────────┬────────────────────────────────────────┘
             │  async gRPC  (actions → workers, obs ← workers)
┌────────────▼────────────────────────────────────────┐
│   10,000 × MarketCanvasEnv workers (CPU cluster)     │
│   Each: local Canvas + Renderer + RewardCalc         │
│   Observations written to shared Plasma store        │
│   Rendering: lazy (skip if text-only policy step)    │
└─────────────────────────────────────────────────────┘
```

**Key design changes needed in the environment for this scale:**
1. Replace PIL renderer with a GPU-batched renderer (or skip entirely for text-only observations).
2. Add `env.step_no_render()` that returns only the semantic state (for steps where VLM doesn't need visual input).
3. Expose a C extension or Cython reward calculator for the hot O(n²) path.
4. Make `Canvas` and all sub-objects picklable for Ray/multiprocessing serialisation (currently they are, since all state is plain Python dicts/dataclasses).
5. Implement a `VectorizedMarketCanvasEnv` that stacks N environments and steps them in a single call, amortising Python interpreter overhead.
