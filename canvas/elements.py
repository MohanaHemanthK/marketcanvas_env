"""
canvas/elements.py
------------------
Dataclass definitions for all canvas element types.

Each element on the MarketCanvas is a typed, immutable-friendly dataclass
carrying every property the RL agent can observe or manipulate.

Element types
-------------
- TextElement   : a text label / headline / body copy
- ShapeElement  : a filled rectangle (buttons, dividers, backgrounds)
- ImageElement  : a colored bounding-box placeholder (represents an image asset)

Every element shares the base CanvasElement fields so the reward function
and renderer can treat them uniformly.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Element type enum
# ---------------------------------------------------------------------------

class ElementType(str, Enum):
    TEXT  = "text"
    SHAPE = "shape"
    IMAGE = "image"


# ---------------------------------------------------------------------------
# Role / semantic tag  (used by the reward function)
# ---------------------------------------------------------------------------

class ElementRole(str, Enum):
    """
    Semantic role assigned to an element.
    The reward function uses this (alongside content keywords) to decide
    whether required design components are present.
    """
    HEADLINE    = "headline"
    SUBHEADLINE = "subheadline"
    BODY        = "body"
    CTA         = "cta"          # Call-to-action button
    IMAGE       = "image"
    BACKGROUND  = "background"
    DECORATION  = "decoration"
    UNASSIGNED  = "unassigned"


# ---------------------------------------------------------------------------
# Base element
# ---------------------------------------------------------------------------

@dataclass
class CanvasElement:
    """
    Base dataclass shared by all element types.

    Attributes
    ----------
    id          : unique element identifier (UUID4 string)
    type        : ElementType enum value
    role        : semantic role used by the reward function
    x           : left edge in pixels  (0 = left of canvas)
    y           : top  edge in pixels  (0 = top  of canvas)
    width       : element width  in pixels
    height      : element height in pixels
    z_index     : stacking order (higher = on top); default 0
    color       : hex background / fill color  (e.g. "#FF5733")
    text_color  : hex text / stroke color      (e.g. "#FFFFFF")
    content     : text string or asset path / description
    opacity     : 0.0 – 1.0, default 1.0
    visible     : whether the element is rendered / scored
    metadata    : arbitrary extra data (ignored by core engine)
    """

    # --- identity ---
    id:         str         = field(default_factory=lambda: str(uuid.uuid4())[:8])
    type:       ElementType = ElementType.SHAPE
    role:       ElementRole = ElementRole.UNASSIGNED

    # --- geometry ---
    x:          float = 0.0
    y:          float = 0.0
    width:      float = 100.0
    height:     float = 50.0
    z_index:    int   = 0

    # --- appearance ---
    color:      str   = "#CCCCCC"   # background / fill
    text_color: str   = "#000000"   # text / stroke

    # --- content ---
    content:    str   = ""

    # --- misc ---
    opacity:    float = 1.0
    visible:    bool  = True
    metadata:   dict  = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Derived geometry helpers
    # ------------------------------------------------------------------

    @property
    def x2(self) -> float:
        """Right edge."""
        return self.x + self.width

    @property
    def y2(self) -> float:
        """Bottom edge."""
        return self.y + self.height

    @property
    def center_x(self) -> float:
        return self.x + self.width / 2

    @property
    def center_y(self) -> float:
        return self.y + self.height / 2

    @property
    def area(self) -> float:
        return self.width * self.height

    def bounding_box(self) -> dict[str, float]:
        """Return bounding box as a dict (used in semantic state)."""
        return {"x": self.x, "y": self.y, "x2": self.x2, "y2": self.y2,
                "width": self.width, "height": self.height}

    def overlaps(self, other: "CanvasElement") -> bool:
        """Axis-aligned bounding-box overlap test."""
        return (
            self.x  < other.x2 and self.x2 > other.x and
            self.y  < other.y2 and self.y2 > other.y
        )

    def overlap_area(self, other: "CanvasElement") -> float:
        """Pixel area of the intersection rectangle (0 if no overlap)."""
        ix = max(0.0, min(self.x2, other.x2) - max(self.x, other.x))
        iy = max(0.0, min(self.y2, other.y2) - max(self.y, other.y))
        return ix * iy

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-friendly dict (used in semantic state)."""
        return {
            "id":         self.id,
            "type":       self.type.value,
            "role":       self.role.value,
            "x":          round(self.x, 2),
            "y":          round(self.y, 2),
            "width":      round(self.width, 2),
            "height":     round(self.height, 2),
            "z_index":    self.z_index,
            "color":      self.color,
            "text_color": self.text_color,
            "content":    self.content,
            "opacity":    round(self.opacity, 3),
            "visible":    self.visible,
            "bbox":       self.bounding_box(),
            "center":     {"x": round(self.center_x, 2), "y": round(self.center_y, 2)},
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(id={self.id!r}, role={self.role.value!r}, "
            f"pos=({self.x:.0f},{self.y:.0f}), size={self.width:.0f}×{self.height:.0f})"
        )


# ---------------------------------------------------------------------------
# Typed subclasses
# ---------------------------------------------------------------------------

@dataclass
class TextElement(CanvasElement):
    """
    A text label.  `content` holds the display string.

    Extra attributes
    ----------------
    font_size   : pt size (used by renderer)
    font_weight : "normal" | "bold"
    text_align  : "left" | "center" | "right"
    """
    type:        ElementType = field(default=ElementType.TEXT, init=False)

    font_size:   int  = 18
    font_weight: str  = "bold"
    text_align:  str  = "center"

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({
            "font_size":   self.font_size,
            "font_weight": self.font_weight,
            "text_align":  self.text_align,
        })
        return d


@dataclass
class ShapeElement(CanvasElement):
    """
    A filled rectangle — used for buttons, dividers, and background panels.

    Extra attributes
    ----------------
    border_radius  : px, for rounded corners (cosmetic only)
    border_color   : hex color of the optional border stroke
    border_width   : px width of the border stroke
    """
    type:          ElementType = field(default=ElementType.SHAPE, init=False)

    border_radius: int  = 0
    border_color:  str  = ""
    border_width:  int  = 0

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({
            "border_radius": self.border_radius,
            "border_color":  self.border_color,
            "border_width":  self.border_width,
        })
        return d


@dataclass
class ImageElement(CanvasElement):
    """
    An image placeholder represented as a colored bounding box.

    Extra attributes
    ----------------
    asset_url      : logical asset identifier / URL (can be empty)
    alt_text       : accessibility description
    object_fit     : "fill" | "cover" | "contain"
    """
    type:       ElementType = field(default=ElementType.IMAGE, init=False)
    role:       ElementRole = field(default=ElementRole.IMAGE)

    asset_url:  str  = ""
    alt_text:   str  = ""
    object_fit: str  = "cover"

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({
            "asset_url":  self.asset_url,
            "alt_text":   self.alt_text,
            "object_fit": self.object_fit,
        })
        return d


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def make_element(
    element_type: str,
    **kwargs: Any,
) -> CanvasElement:
    """
    Convenience factory — creates the right subclass from a type string.

    Usage
    -----
    >>> el = make_element("text", content="Hello", x=10, y=20, role="headline")
    """
    _map = {
        ElementType.TEXT.value:  TextElement,
        ElementType.SHAPE.value: ShapeElement,
        ElementType.IMAGE.value: ImageElement,
    }

    cls = _map.get(element_type.lower())
    if cls is None:
        raise ValueError(
            f"Unknown element type {element_type!r}. "
            f"Must be one of {list(_map.keys())}."
        )

    # Convert string role to enum if provided
    if "role" in kwargs and isinstance(kwargs["role"], str):
        kwargs["role"] = ElementRole(kwargs["role"])

    return cls(**kwargs)
