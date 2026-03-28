"""
mcp/server.py
-------------
MarketCanvas MCP Server.

Implements the Model Context Protocol (MCP) over stdio transport so that
any MCP-compatible LLM client — including Claude Desktop — can connect,
discover tools, and interact with the MarketCanvasEnv via tool calls.

Architecture
============
                    ┌─────────────────────────────┐
  LLM Client        │     MarketCanvas MCP Server  │
  (Claude Desktop)  │                              │
       │            │  ┌─────────────────────────┐ │
       │─JSON-RPC──►│  │  MCPServer (dispatcher) │ │
       │◄────────── │  │                         │ │
       │            │  │  tools/                 │ │
       │            │  │   get_canvas_state      │ │
       │            │  │   execute_action        │ │
       │            │  │   get_current_reward    │ │
       │            │  │   reset_canvas          │ │
       │            │  │   list_elements         │ │
       │            │  └────────┬────────────────┘ │
       │            │           │                  │
       │            │  ┌────────▼────────────────┐ │
       │            │  │  MarketCanvasEnv         │ │
       │            │  │  (singleton instance)    │ │
       │            │  └─────────────────────────┘ │
       │            └─────────────────────────────┘
       │
   stdio / SSE transport

Exposed Tools
=============
get_canvas_state
    Returns the full JSON DOM tree (semantic state) of the canvas.
    Use this to "see" the current design before making changes.

execute_action
    Performs any canvas action (add_element, move_element, etc.).
    Returns the updated canvas state + action result.

get_current_reward
    Computes and returns the current reward breakdown without
    modifying the canvas.

reset_canvas
    Clears the canvas and starts a new design episode with a
    given target prompt.

list_elements
    Returns a simplified list of current elements — lighter than
    get_canvas_state, useful for quick element lookup.

MCP Lifecycle
=============
Client sends:  initialize   → server responds with capabilities
Client sends:  tools/list   → server responds with tool schemas
Client sends:  tools/call   → server dispatches & responds
Client sends:  shutdown     → server exits cleanly

Claude Desktop Config (~/.claude/claude_desktop_config.json)
=============================================================
{
  "mcpServers": {
    "marketcanvas": {
      "command": "python",
      "args": ["/path/to/marketcanvas_env/mcp/server.py"],
      "env": {}
    }
  }
}
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Any, Optional

# Ensure project root is on path when run directly
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.protocol import (
    ErrorCode,
    StdioTransport,
    make_error_response,
    make_notification,
    make_response,
)
from rl.environment import MarketCanvasEnv

# ---------------------------------------------------------------------------
# Server metadata
# ---------------------------------------------------------------------------

SERVER_NAME    = "marketcanvas-env"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"    # MCP spec version

# ---------------------------------------------------------------------------
# Tool schema definitions  (JSON Schema subset)
# ---------------------------------------------------------------------------

TOOLS: list[dict] = [

    # ── 1. get_canvas_state ────────────────────────────────────────────────
    {
        "name": "get_canvas_state",
        "description": (
            "Return the complete semantic state of the MarketCanvas as a JSON "
            "DOM tree. Use this tool first to understand the current design "
            "before making any changes. The state includes all elements with "
            "their positions, sizes, colours, roles, and spatial relationships."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_spatial_relationships": {
                    "type": "boolean",
                    "description": "Whether to include pairwise spatial relationships. Default true.",
                    "default": True,
                },
            },
            "required": [],
        },
    },

    # ── 2. execute_action ─────────────────────────────────────────────────
    {
        "name": "execute_action",
        "description": (
            "Execute a canvas action and return the updated state + reward.\n\n"
            "High-level actions (recommended):\n"
            "  add_element          — add a text, shape, or image element\n"
            "  move_element         — move an element to a new position\n"
            "  resize_element       — change an element's width/height\n"
            "  change_element_color — update fill or text colour\n"
            "  delete_element       — remove an element by id\n"
            "  update_content       — change an element's text content\n"
            "  set_z_index          — control stacking order\n"
            "  bring_to_front       — move element to top of stack\n"
            "  send_to_back         — move element to bottom of stack\n\n"
            "Low-level actions (computer-use style):\n"
            "  mouse_move           — move cursor to (x, y)\n"
            "  mouse_click          — click at current cursor position\n"
            "  mouse_drag           — drag from (x1,y1) to (x2,y2)\n"
            "  keyboard_type        — append text to focused element\n\n"
            "Special:\n"
            "  submit               — signal design is complete (ends episode)"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "object",
                    "description": (
                        "Action dict with 'type' key and type-specific fields.\n"
                        "Examples:\n"
                        '  {"type":"add_element","element_type":"text","x":100,"y":50,"width":600,"height":80,'
                        '"color":"#FFFFFF","text_color":"#000000","content":"Summer Sale","role":"headline","font_size":32}\n'
                        '  {"type":"add_element","element_type":"shape","x":300,"y":440,"width":200,"height":60,'
                        '"color":"#FFD700","text_color":"#000000","content":"Shop Now","role":"cta"}\n'
                        '  {"type":"add_element","element_type":"image","x":100,"y":150,"width":600,"height":260,'
                        '"color":"#88BBFF","role":"image","alt_text":"Product image"}\n'
                        '  {"type":"move_element","element_id":"<id>","new_x":200,"new_y":300}\n'
                        '  {"type":"change_element_color","element_id":"<id>","color":"#FF5733"}\n'
                        '  {"type":"submit"}'
                    ),
                    "required": ["type"],
                },
            },
            "required": ["action"],
        },
    },

    # ── 3. get_current_reward ─────────────────────────────────────────────
    {
        "name": "get_current_reward",
        "description": (
            "Compute and return the current reward breakdown for the canvas "
            "WITHOUT modifying anything. Returns:\n"
            "  total              — scalar ∈ [−1.0, 1.0]\n"
            "  constraint score   — are the required elements present?\n"
            "  aesthetics score   — overlap, alignment, centering, density\n"
            "  accessibility score — WCAG AA contrast ratios\n\n"
            "Use this tool to evaluate the design at any point."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_prompt": {
                    "type": "string",
                    "description": (
                        "Override the target prompt for this reward calculation. "
                        "If omitted, the current episode prompt is used."
                    ),
                },
            },
            "required": [],
        },
    },

    # ── 4. reset_canvas ───────────────────────────────────────────────────
    {
        "name": "reset_canvas",
        "description": (
            "Clear the canvas and start a new design episode.\n"
            "All existing elements are removed. "
            "Returns the empty canvas state and the active target prompt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_prompt": {
                    "type": "string",
                    "description": (
                        "The design brief for this episode. Example:\n"
                        '"Create a Summer Sale email banner with a headline, '
                        'a yellow CTA button, and good contrast"'
                    ),
                    "default": "Create a Summer Sale email banner with a headline, a CTA button, and an image",
                },
            },
            "required": [],
        },
    },

    # ── 5. list_elements ──────────────────────────────────────────────────
    {
        "name": "list_elements",
        "description": (
            "Return a lightweight list of current canvas elements.\n"
            "Cheaper than get_canvas_state — use this to look up element IDs "
            "before calling move_element, change_element_color, etc."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "role_filter": {
                    "type": "string",
                    "description": "Optional role to filter by (e.g. 'headline', 'cta', 'image').",
                },
            },
            "required": [],
        },
    },
]


# ---------------------------------------------------------------------------
# MCP Server
# ---------------------------------------------------------------------------

class MCPServer:
    """
    MarketCanvas MCP server.

    Maintains a single MarketCanvasEnv instance.  All tool calls operate
    on this shared environment so the LLM can iterate on a design across
    multiple tool calls within one conversation.

    Parameters
    ----------
    transport      : StdioTransport instance (or compatible mock for tests)
    max_steps      : step budget for each episode
    default_prompt : prompt used when reset_canvas is called without one
    """

    def __init__(
        self,
        transport:      StdioTransport,
        max_steps:      int = 50,
        default_prompt: str = (
            "Create a Summer Sale email banner with a headline, "
            "a CTA button, and an image"
        ),
    ):
        self._transport      = transport
        self._default_prompt = default_prompt

        # Singleton environment
        self._env = MarketCanvasEnv(
            max_steps   = max_steps,
            render_mode = "rgb_array",
            seed        = 0,
        )
        # Initialise episode
        self._env.reset(target_prompt=default_prompt)

        self._running    = False
        self._request_id = 0   # for server-initiated messages (unused in basic MCP)

    # ── main loop ─────────────────────────────────────────────────────────

    def run(self) -> None:
        """Block forever, processing messages from stdin."""
        self._running = True
        self._log("MarketCanvas MCP server started — waiting for messages")

        while self._running:
            try:
                msg = self._transport.read_message()
            except Exception as exc:
                self._log(f"Read error: {exc}")
                break

            if msg is None:
                self._log("Client disconnected (EOF)")
                break

            self._handle_message(msg)

        self._log("Server stopped")

    # ── message dispatcher ────────────────────────────────────────────────

    def _handle_message(self, msg: dict) -> None:
        method = msg.get("method", "")
        msg_id = msg.get("id")          # None for notifications

        self._log(f"← {method}  id={msg_id}")

        try:
            if method == "initialize":
                self._on_initialize(msg_id, msg.get("params", {}))
            elif method == "initialized":
                pass    # notification — no response needed
            elif method == "tools/list":
                self._on_tools_list(msg_id)
            elif method == "tools/call":
                self._on_tools_call(msg_id, msg.get("params", {}))
            elif method == "ping":
                self._send(make_response(msg_id, {}))
            elif method == "shutdown":
                self._send(make_response(msg_id, None))
                self._running = False
            else:
                if msg_id is not None:      # only reply to requests, not notifications
                    self._send(make_error_response(
                        msg_id,
                        ErrorCode.METHOD_NOT_FOUND,
                        f"Unknown method: {method!r}",
                    ))
        except Exception as exc:
            self._log(f"Unhandled exception in {method!r}: {exc}\n{traceback.format_exc()}")
            if msg_id is not None:
                self._send(make_error_response(
                    msg_id,
                    ErrorCode.INTERNAL_ERROR,
                    str(exc),
                ))

    # ── MCP lifecycle handlers ────────────────────────────────────────────

    def _on_initialize(self, msg_id: Any, params: dict) -> None:
        client_info = params.get("clientInfo", {})
        self._log(
            f"Client: {client_info.get('name','unknown')} "
            f"v{client_info.get('version','?')}"
        )
        result = {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {
                "tools": {"listChanged": False},
            },
            "serverInfo": {
                "name":    SERVER_NAME,
                "version": SERVER_VERSION,
            },
            "instructions": (
                "You are connected to MarketCanvas-Env, a 2D design canvas RL environment. "
                "Use get_canvas_state to see the current canvas, execute_action to modify it, "
                "and get_current_reward to evaluate your design. "
                "Start by calling reset_canvas with a design brief, then iteratively add elements "
                "and check the reward until you're satisfied. "
                "Canvas is 800×600 px. Element roles: headline, subheadline, cta, image, background, body."
            ),
        }
        self._send(make_response(msg_id, result))

    def _on_tools_list(self, msg_id: Any) -> None:
        self._send(make_response(msg_id, {"tools": TOOLS}))

    def _on_tools_call(self, msg_id: Any, params: dict) -> None:
        tool_name  = params.get("name", "")
        tool_input = params.get("arguments", {})

        self._log(f"  tool={tool_name!r}  input={json.dumps(tool_input)[:120]}")

        handler = {
            "get_canvas_state":  self._tool_get_canvas_state,
            "execute_action":    self._tool_execute_action,
            "get_current_reward": self._tool_get_current_reward,
            "reset_canvas":      self._tool_reset_canvas,
            "list_elements":     self._tool_list_elements,
        }.get(tool_name)

        if handler is None:
            self._send(make_error_response(
                msg_id,
                ErrorCode.TOOL_NOT_FOUND,
                f"Unknown tool: {tool_name!r}. "
                f"Available: {[t['name'] for t in TOOLS]}",
            ))
            return

        try:
            result_text = handler(tool_input)
            self._send(make_response(msg_id, {
                "content": [{"type": "text", "text": result_text}],
                "isError": False,
            }))
        except Exception as exc:
            self._log(f"Tool error in {tool_name!r}: {exc}")
            self._send(make_response(msg_id, {
                "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                "isError": True,
            }))

    # ── tool implementations ──────────────────────────────────────────────

    def _tool_get_canvas_state(self, args: dict) -> str:
        """
        Return the full semantic canvas state as formatted JSON.
        """
        include_rels = args.get("include_spatial_relationships", True)
        state = self._env.get_canvas_state()

        if not include_rels:
            state = {k: v for k, v in state.items()
                     if k != "spatial_relationships"}

        return json.dumps(state, indent=2, ensure_ascii=False)

    def _tool_execute_action(self, args: dict) -> str:
        """
        Dispatch an action to the canvas and return result + updated state.
        """
        action = args.get("action")
        if not action or not isinstance(action, dict):
            raise ValueError(
                "Missing or invalid 'action' argument. "
                "Must be a dict with at least a 'type' key."
            )

        action_type = action.get("type", "")

        # Handle submit separately (goes through env.step)
        if action_type == "submit":
            _, reward, terminated, truncated, info = self._env.step({"type": "submit"})
            return json.dumps({
                "action_type":     "submit",
                "success":         True,
                "message":         "Design submitted. Episode ended.",
                "terminated":      terminated,
                "truncated":       truncated,
                "episode_reward":  round(self._env.episode_reward, 4),
                "final_reward":    round(reward, 4),
                "reward_breakdown": info.get("reward_breakdown", {}),
                "canvas_state":    self._env.get_canvas_state(),
            }, indent=2)

        # All other actions go through env.step() for reward tracking
        _, reward, terminated, truncated, info = self._env.step(action)

        result = {
            "action_type":    action_type,
            "success":        info.get("action_success", False),
            "message":        info.get("action_message", ""),
            "element_id":     info.get("action_element_id", ""),
            "shaped_reward":  round(reward, 4),
            "step":           self._env.step_count,
            "steps_remaining": self._env.max_steps - self._env.step_count,
            "terminated":     terminated,
            "truncated":      truncated,
            "canvas_state":   self._env.get_canvas_state(),
        }

        # Include a brief reward summary (not full breakdown to save tokens)
        bd = info.get("reward_breakdown", {})
        if bd:
            scores = bd.get("scores", {})
            result["reward_summary"] = {
                "total":         round(bd.get("total", 0.0), 4),
                "constraint":    round(scores.get("constraint", {}).get("raw", 0.0), 3),
                "aesthetics":    round(scores.get("aesthetics", {}).get("raw", 0.0), 3),
                "accessibility": round(scores.get("accessibility", {}).get("raw", 0.0), 3),
                "missing_roles": scores.get("constraint", {}).get("missing", []),
            }

        return json.dumps(result, indent=2, ensure_ascii=False)

    def _tool_get_current_reward(self, args: dict) -> str:
        """
        Compute reward WITHOUT stepping the environment.
        Optionally override target prompt for evaluation.
        """
        prompt = args.get("target_prompt") or self._env.target_prompt

        from rl.reward import RewardCalculator
        calc      = RewardCalculator()
        breakdown = calc.calculate(self._env.canvas, prompt)

        result = breakdown.to_dict()
        result["pretty"] = breakdown.pretty()
        result["canvas_summary"] = {
            "element_count": self._env.canvas.element_count,
            "target_prompt": prompt,
            "step":          self._env.step_count,
        }
        return json.dumps(result, indent=2, ensure_ascii=False)

    def _tool_reset_canvas(self, args: dict) -> str:
        """
        Clear the canvas and begin a new episode.
        """
        prompt = (
            args.get("target_prompt")
            or self._default_prompt
        )
        obs, info = self._env.reset(target_prompt=prompt)
        return json.dumps({
            "success":       True,
            "message":       "Canvas cleared. New episode started.",
            "target_prompt": prompt,
            "episode_id":    info.get("episode_id", 0),
            "canvas_state":  self._env.get_canvas_state(),
            "hint": (
                "Canvas is 800×600 px. "
                "Suggested workflow: add a background shape first (x=0,y=0,width=800,height=600), "
                "then add a headline (role='headline'), image (role='image'), "
                "and CTA button (role='cta'). "
                "Call get_current_reward to check your score at any time."
            ),
        }, indent=2, ensure_ascii=False)

    def _tool_list_elements(self, args: dict) -> str:
        """
        Return a compact element list — cheaper than full canvas state.
        """
        from canvas.elements import ElementRole
        role_filter = args.get("role_filter")

        elements = self._env.canvas.elements
        if role_filter:
            try:
                role_enum = ElementRole(role_filter.lower())
                elements  = [e for e in elements if e.role == role_enum]
            except ValueError:
                pass    # unknown role → return all

        compact = [
            {
                "id":        e.id,
                "type":      e.type.value,
                "role":      e.role.value,
                "content":   e.content[:60] + ("…" if len(e.content) > 60 else ""),
                "x":         round(e.x, 1),
                "y":         round(e.y, 1),
                "width":     round(e.width, 1),
                "height":    round(e.height, 1),
                "z_index":   e.z_index,
                "color":     e.color,
                "text_color": e.text_color,
                "visible":   e.visible,
            }
            for e in elements
        ]

        return json.dumps({
            "element_count": len(compact),
            "elements":      compact,
            "target_prompt": self._env.target_prompt,
            "step":          self._env.step_count,
        }, indent=2, ensure_ascii=False)

    # ── helpers ───────────────────────────────────────────────────────────

    def _send(self, message: dict) -> None:
        self._transport.send_message(message)
        self._log(f"→ id={message.get('id')}  "
                  f"{'result' if 'result' in message else 'error'}")

    @staticmethod
    def _log(msg: str) -> None:
        print(f"[MCPServer] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Run the MCP server over stdio.

    Usage
    -----
    python mcp/server.py

    Claude Desktop configuration
    ----------------------------
    Add to ~/.claude/claude_desktop_config.json:
    {
      "mcpServers": {
        "marketcanvas": {
          "command": "python",
          "args": ["/absolute/path/to/marketcanvas_env/mcp/server.py"]
        }
      }
    }
    """
    transport = StdioTransport()
    server    = MCPServer(transport=transport)
    server.run()


if __name__ == "__main__":
    main()
