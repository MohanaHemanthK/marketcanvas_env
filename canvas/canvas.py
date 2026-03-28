"""
canvas/canvas.py
----------------
Core 2D canvas engine for MarketCanvas-Env.

Responsibilities
----------------
- Maintain an ordered, z-indexed list of CanvasElement objects
- Expose high-level semantic actions (add, move, resize, recolor, delete, update)
- Expose low-level computer-use actions (mouse_move, mouse_click, mouse_drag, keyboard_type)
- Produce a semantic state (JSON DOM tree) consumed by the RL observation space
- Track action history for debugging / reward shaping

Canvas coordinate system
-------------------------
  (0,0) ──────────────────► x  (WIDTH  = 800)
    │
    │
    ▼
    y  (HEIGHT = 600)
"""

from __future__ import annotations

import json
import math
import time
from copy import deepcopy
from typing import Any, Optional

from canvas.elements import (
    CanvasElement,
    ElementRole,
    ElementType,
    ImageElement,
    ShapeElement,
    TextElement,
    make_element,
)

# ---------------------------------------------------------------------------
# Canvas dimensions
# ---------------------------------------------------------------------------
CANVAS_WIDTH  = 800
CANVAS_HEIGHT = 600


# ---------------------------------------------------------------------------
# Action result dataclass (lightweight)
# ---------------------------------------------------------------------------

class ActionResult:
    """Lightweight result object returned by every action method."""

    __slots__ = ("success", "element_id", "message", "data")

    def __init__(
        self,
        success: bool,
        element_id: str = "",
        message: str = "",
        data: Any = None,
    ):
        self.success    = success
        self.element_id = element_id
        self.message    = message
        self.data       = data

    def to_dict(self) -> dict:
        return {
            "success":    self.success,
            "element_id": self.element_id,
            "message":    self.message,
            "data":       self.data,
        }

    def __repr__(self) -> str:
        status = "OK" if self.success else "FAIL"
        return f"ActionResult({status}, id={self.element_id!r}, msg={self.message!r})"


# ---------------------------------------------------------------------------
# Canvas
# ---------------------------------------------------------------------------

class Canvas:
    """
    The core 2D canvas — a flat list of elements sorted by z-index.

    Parameters
    ----------
    width       : canvas width  in pixels  (default 800)
    height      : canvas height in pixels  (default 600)
    bg_color    : hex background color     (default "#FFFFFF")
    max_elements: hard cap on element count (default 50)
    """

    def __init__(
        self,
        width:        int = CANVAS_WIDTH,
        height:       int = CANVAS_HEIGHT,
        bg_color:     str = "#FFFFFF",
        max_elements: int = 50,
    ):
        self.width        = width
        self.height       = height
        self.bg_color     = bg_color
        self.max_elements = max_elements

        # Ordered dict: id → element  (preserves insertion order, O(1) lookup)
        self._elements: dict[str, CanvasElement] = {}

        # Low-level state: simulated cursor & focused element
        self._cursor_x: float = 0.0
        self._cursor_y: float = 0.0
        self._focused_id: Optional[str] = None

        # Action history (kept for info / debugging)
        self._history: list[dict] = []

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def element_count(self) -> int:
        return len(self._elements)

    @property
    def elements(self) -> list[CanvasElement]:
        """Elements sorted by z_index (ascending — painter's order)."""
        return sorted(self._elements.values(), key=lambda e: (e.z_index, e.id))

    @property
    def visible_elements(self) -> list[CanvasElement]:
        return [e for e in self.elements if e.visible]

    @property
    def cursor_pos(self) -> tuple[float, float]:
        return (self._cursor_x, self._cursor_y)

    # ------------------------------------------------------------------
    # Lookup helpers
    # ------------------------------------------------------------------

    def get_element(self, element_id: str) -> Optional[CanvasElement]:
        return self._elements.get(element_id)

    def get_elements_by_role(self, role: ElementRole) -> list[CanvasElement]:
        return [e for e in self._elements.values() if e.role == role]

    def get_elements_by_type(self, etype: ElementType) -> list[CanvasElement]:
        return [e for e in self._elements.values() if e.type == etype]

    def element_at(self, x: float, y: float) -> Optional[CanvasElement]:
        """
        Return the topmost visible element that contains (x, y),
        i.e., the last in z-order that passes the hit test.
        """
        hit = None
        for el in self.visible_elements:
            if el.x <= x < el.x2 and el.y <= y < el.y2:
                hit = el
        return hit

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _clamp_x(self, x: float, w: float = 0) -> float:
        return max(0.0, min(float(x), self.width  - w))

    def _clamp_y(self, y: float, h: float = 0) -> float:
        return max(0.0, min(float(y), self.height - h))

    def _log(self, action: str, **kwargs) -> None:
        self._history.append({
            "t":      time.time(),
            "action": action,
            **kwargs,
        })

    def _next_z(self) -> int:
        """Auto z-index: one above the current maximum."""
        if not self._elements:
            return 0
        return max(e.z_index for e in self._elements.values()) + 1

    # ------------------------------------------------------------------
    # HIGH-LEVEL SEMANTIC ACTIONS
    # ------------------------------------------------------------------

    def add_element(
        self,
        element_type: str,
        x:            float = 0.0,
        y:            float = 0.0,
        width:        float = 150.0,
        height:       float = 50.0,
        color:        str   = "#CCCCCC",
        text_color:   str   = "#000000",
        content:      str   = "",
        role:         str   = "unassigned",
        z_index:      Optional[int] = None,
        **extra,
    ) -> ActionResult:
        """
        Create a new element and add it to the canvas.

        Parameters
        ----------
        element_type : "text" | "shape" | "image"
        x, y         : top-left position (pixels)
        width, height: size (pixels)
        color        : hex fill / background color
        text_color   : hex text / foreground color
        content      : display text or asset description
        role         : semantic role string (see ElementRole)
        z_index      : explicit z-index; auto-assigned if None
        **extra      : type-specific extra kwargs (font_size, border_radius, …)

        Returns
        -------
        ActionResult with the new element's id on success.
        """
        if self.element_count >= self.max_elements:
            return ActionResult(False, message=f"Canvas full ({self.max_elements} elements max).")

        try:
            el = make_element(
                element_type,
                x=self._clamp_x(x, width),
                y=self._clamp_y(y, height),
                width=max(1.0, float(width)),
                height=max(1.0, float(height)),
                color=color,
                text_color=text_color,
                content=content,
                role=role,
                z_index=z_index if z_index is not None else self._next_z(),
                **extra,
            )
        except (ValueError, TypeError) as exc:
            return ActionResult(False, message=str(exc))

        self._elements[el.id] = el
        self._log("add_element", element_id=el.id, type=element_type)
        return ActionResult(True, element_id=el.id, message="Element added.", data=el.to_dict())

    def move_element(
        self,
        element_id: str,
        new_x:      float,
        new_y:      float,
    ) -> ActionResult:
        """Move element to (new_x, new_y), clamped to canvas bounds."""
        el = self._elements.get(element_id)
        if el is None:
            return ActionResult(False, message=f"Element {element_id!r} not found.")

        el.x = self._clamp_x(new_x, el.width)
        el.y = self._clamp_y(new_y, el.height)
        self._log("move_element", element_id=element_id, x=el.x, y=el.y)
        return ActionResult(True, element_id=element_id, message=f"Moved to ({el.x:.1f}, {el.y:.1f}).")

    def resize_element(
        self,
        element_id: str,
        new_width:  float,
        new_height: float,
    ) -> ActionResult:
        """Resize element; position is clamped so it stays on canvas."""
        el = self._elements.get(element_id)
        if el is None:
            return ActionResult(False, message=f"Element {element_id!r} not found.")

        el.width  = max(1.0, float(new_width))
        el.height = max(1.0, float(new_height))
        # Re-clamp position in case new size pushes it off-canvas
        el.x = self._clamp_x(el.x, el.width)
        el.y = self._clamp_y(el.y, el.height)
        self._log("resize_element", element_id=element_id, w=el.width, h=el.height)
        return ActionResult(True, element_id=element_id,
                            message=f"Resized to {el.width:.0f}×{el.height:.0f}.")

    def change_element_color(
        self,
        element_id: str,
        color:      Optional[str] = None,
        text_color: Optional[str] = None,
    ) -> ActionResult:
        """
        Change fill color and/or text color of an element.
        At least one of `color` or `text_color` must be supplied.
        """
        el = self._elements.get(element_id)
        if el is None:
            return ActionResult(False, message=f"Element {element_id!r} not found.")
        if color is None and text_color is None:
            return ActionResult(False, message="Supply at least one of color / text_color.")

        if color:
            el.color = color
        if text_color:
            el.text_color = text_color
        self._log("change_color", element_id=element_id, color=color, text_color=text_color)
        return ActionResult(True, element_id=element_id, message="Color updated.")

    def delete_element(self, element_id: str) -> ActionResult:
        """Remove element from the canvas."""
        if element_id not in self._elements:
            return ActionResult(False, message=f"Element {element_id!r} not found.")
        self._elements.pop(element_id)
        if self._focused_id == element_id:
            self._focused_id = None
        self._log("delete_element", element_id=element_id)
        return ActionResult(True, element_id=element_id, message="Element deleted.")

    def update_content(self, element_id: str, content: str) -> ActionResult:
        """Update the text / description content of an element."""
        el = self._elements.get(element_id)
        if el is None:
            return ActionResult(False, message=f"Element {element_id!r} not found.")
        el.content = content
        self._log("update_content", element_id=element_id)
        return ActionResult(True, element_id=element_id, message="Content updated.")

    def set_z_index(self, element_id: str, z_index: int) -> ActionResult:
        """Directly set the z-index of an element."""
        el = self._elements.get(element_id)
        if el is None:
            return ActionResult(False, message=f"Element {element_id!r} not found.")
        el.z_index = z_index
        self._log("set_z_index", element_id=element_id, z_index=z_index)
        return ActionResult(True, element_id=element_id, message=f"z-index set to {z_index}.")

    def bring_to_front(self, element_id: str) -> ActionResult:
        el = self._elements.get(element_id)
        if el is None:
            return ActionResult(False, message=f"Element {element_id!r} not found.")
        el.z_index = self._next_z()
        return ActionResult(True, element_id=element_id, message="Brought to front.")

    def send_to_back(self, element_id: str) -> ActionResult:
        el = self._elements.get(element_id)
        if el is None:
            return ActionResult(False, message=f"Element {element_id!r} not found.")
        min_z = min(e.z_index for e in self._elements.values())
        el.z_index = min_z - 1
        return ActionResult(True, element_id=element_id, message="Sent to back.")

    def set_visibility(self, element_id: str, visible: bool) -> ActionResult:
        el = self._elements.get(element_id)
        if el is None:
            return ActionResult(False, message=f"Element {element_id!r} not found.")
        el.visible = visible
        return ActionResult(True, element_id=element_id, message=f"Visibility set to {visible}.")

    # ------------------------------------------------------------------
    # LOW-LEVEL COMPUTER-USE ACTIONS
    # ------------------------------------------------------------------

    def mouse_move(self, x: float, y: float) -> ActionResult:
        """Move the simulated cursor to (x, y)."""
        self._cursor_x = max(0.0, min(float(x), self.width  - 1))
        self._cursor_y = max(0.0, min(float(y), self.height - 1))
        self._log("mouse_move", x=self._cursor_x, y=self._cursor_y)
        return ActionResult(True, message=f"Cursor → ({self._cursor_x:.1f}, {self._cursor_y:.1f}).")

    def mouse_click(self, button: str = "left") -> ActionResult:
        """
        Simulate a mouse click at the current cursor position.
        Selects (focuses) the topmost element under the cursor.
        """
        el = self.element_at(self._cursor_x, self._cursor_y)
        if el is not None:
            self._focused_id = el.id
            msg = f"Clicked element {el.id!r} ({el.type.value})."
        else:
            self._focused_id = None
            msg = f"Clicked empty canvas at ({self._cursor_x:.0f}, {self._cursor_y:.0f})."
        self._log("mouse_click", button=button, focused=self._focused_id)
        return ActionResult(True, element_id=self._focused_id or "", message=msg)

    def mouse_drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> ActionResult:
        """
        Simulate a drag from (x1,y1) to (x2,y2).
        If an element is under (x1,y1), it is moved by the delta.
        """
        # Place cursor at start and "press"
        self.mouse_move(x1, y1)
        el = self.element_at(self._cursor_x, self._cursor_y)
        if el is None:
            self._log("mouse_drag", result="no_target")
            return ActionResult(False, message="No element under drag start point.")

        dx = x2 - x1
        dy = y2 - y1
        result = self.move_element(el.id, el.x + dx, el.y + dy)
        self._cursor_x = self._clamp_x(x2)
        self._cursor_y = self._clamp_y(y2)
        self._log("mouse_drag", element_id=el.id, dx=dx, dy=dy)
        return result

    def keyboard_type(self, text: str) -> ActionResult:
        """
        Simulate keyboard input.
        Appends text to the focused element's content (if any).
        """
        if self._focused_id is None:
            return ActionResult(False, message="No element focused. Click an element first.")
        el = self._elements.get(self._focused_id)
        if el is None:
            return ActionResult(False, message="Focused element no longer exists.")
        el.content += text
        self._log("keyboard_type", element_id=el.id, appended=text)
        return ActionResult(True, element_id=el.id, message=f"Typed {text!r} into {el.id!r}.")

    # ------------------------------------------------------------------
    # BATCH ACTIONS  (dispatcher used by MCP and Gym step())
    # ------------------------------------------------------------------

    def execute_action(self, action: dict) -> ActionResult:
        """
        Unified dispatcher.  Accepts a dict with at minimum {"type": "<action_name>"}.

        High-level actions
        ------------------
        add_element          kwargs → add_element()
        move_element         element_id, new_x, new_y
        resize_element       element_id, new_width, new_height
        change_element_color element_id, color?, text_color?
        delete_element       element_id
        update_content       element_id, content
        set_z_index          element_id, z_index
        bring_to_front       element_id
        send_to_back         element_id
        set_visibility       element_id, visible

        Low-level actions
        -----------------
        mouse_move           x, y
        mouse_click          button? (default "left")
        mouse_drag           x1, y1, x2, y2
        keyboard_type        text
        """
        action_type = action.get("type", "")
        kwargs      = {k: v for k, v in action.items() if k != "type"}

        _dispatch = {
            # high-level
            "add_element":          self.add_element,
            "move_element":         self.move_element,
            "resize_element":       self.resize_element,
            "change_element_color": self.change_element_color,
            "delete_element":       self.delete_element,
            "update_content":       self.update_content,
            "set_z_index":          self.set_z_index,
            "bring_to_front":       self.bring_to_front,
            "send_to_back":         self.send_to_back,
            "set_visibility":       self.set_visibility,
            # low-level
            "mouse_move":           self.mouse_move,
            "mouse_click":          self.mouse_click,
            "mouse_drag":           self.mouse_drag,
            "keyboard_type":        self.keyboard_type,
        }

        fn = _dispatch.get(action_type)
        if fn is None:
            return ActionResult(
                False,
                message=f"Unknown action type {action_type!r}. "
                        f"Valid types: {sorted(_dispatch.keys())}",
            )
        try:
            return fn(**kwargs)
        except TypeError as exc:
            return ActionResult(False, message=f"Bad arguments for {action_type!r}: {exc}")

    # ------------------------------------------------------------------
    # SEMANTIC STATE  (observation)
    # ------------------------------------------------------------------

    def get_semantic_state(self) -> dict[str, Any]:
        """
        Return a JSON-serialisable DOM-tree / Accessibility-tree style dict.

        Structure
        ---------
        {
          "canvas": { "width", "height", "bg_color", "element_count" },
          "cursor": { "x", "y" },
          "focused_element_id": str | null,
          "elements": [ ...element.to_dict() sorted by z_index ],
          "spatial_relationships": [ ...pairs with overlap info ]
        }
        """
        visible = self.visible_elements
        return {
            "canvas": {
                "width":         self.width,
                "height":        self.height,
                "bg_color":      self.bg_color,
                "element_count": self.element_count,
            },
            "cursor": {
                "x": round(self._cursor_x, 1),
                "y": round(self._cursor_y, 1),
            },
            "focused_element_id": self._focused_id,
            "elements":           [e.to_dict() for e in visible],
            "spatial_relationships": self._compute_spatial_relationships(visible),
        }

    def _compute_spatial_relationships(
        self,
        elements: list[CanvasElement],
    ) -> list[dict[str, Any]]:
        """
        Compute pairwise spatial relationships for the accessibility tree.
        Only non-trivial relationships (overlap or adjacency) are reported.
        """
        rels = []
        n = len(elements)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = elements[i], elements[j]
                overlap = a.overlap_area(b)
                rel: dict[str, Any] = {
                    "element_a": a.id,
                    "element_b": b.id,
                }

                if overlap > 0:
                    rel["relationship"] = "overlaps"
                    rel["overlap_area"] = round(overlap, 1)
                    rel["overlap_pct_a"] = round(overlap / max(a.area, 1) * 100, 1)
                    rel["overlap_pct_b"] = round(overlap / max(b.area, 1) * 100, 1)
                else:
                    # Horizontal / vertical proximity
                    gap_x = max(a.x, b.x) - min(a.x2, b.x2)
                    gap_y = max(a.y, b.y) - min(a.y2, b.y2)

                    if gap_x < 0 and gap_y < 0:
                        rel["relationship"] = "near"
                    elif b.x >= a.x2:
                        rel["relationship"] = "right_of"
                        rel["gap_px"] = round(b.x - a.x2, 1)
                    elif a.x >= b.x2:
                        rel["relationship"] = "left_of"
                        rel["gap_px"] = round(a.x - b.x2, 1)
                    elif b.y >= a.y2:
                        rel["relationship"] = "below"
                        rel["gap_px"] = round(b.y - a.y2, 1)
                    else:
                        rel["relationship"] = "above"
                        rel["gap_px"] = round(a.y - b.y2, 1)

                rels.append(rel)
        return rels

    # ------------------------------------------------------------------
    # CANVAS MANAGEMENT
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Remove all elements and reset cursor / focus."""
        self._elements.clear()
        self._cursor_x    = 0.0
        self._cursor_y    = 0.0
        self._focused_id  = None
        self._history.clear()

    def snapshot(self) -> dict[str, Any]:
        """Deep-copy of the full canvas state (for rollback / debugging)."""
        return {
            "elements":    {eid: deepcopy(el) for eid, el in self._elements.items()},
            "cursor_x":    self._cursor_x,
            "cursor_y":    self._cursor_y,
            "focused_id":  self._focused_id,
            "bg_color":    self.bg_color,
        }

    def restore(self, snap: dict) -> None:
        """Restore canvas from a snapshot produced by `snapshot()`."""
        self._elements   = snap["elements"]
        self._cursor_x   = snap["cursor_x"]
        self._cursor_y   = snap["cursor_y"]
        self._focused_id = snap["focused_id"]
        self.bg_color    = snap["bg_color"]

    def get_history(self) -> list[dict]:
        return list(self._history)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.element_count

    def __repr__(self) -> str:
        return (
            f"Canvas({self.width}×{self.height}, "
            f"{self.element_count} elements, bg={self.bg_color!r})"
        )
