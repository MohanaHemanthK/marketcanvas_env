"""
canvas/
-------
MarketCanvas core engine — elements, canvas logic, and visual renderer.
"""

from canvas.elements import (
    CanvasElement,
    ElementRole,
    ElementType,
    ImageElement,
    ShapeElement,
    TextElement,
    make_element,
)
from canvas.canvas import Canvas, ActionResult, CANVAS_WIDTH, CANVAS_HEIGHT
from canvas.renderer import CanvasRenderer

__all__ = [
    "Canvas",
    "ActionResult",
    "CanvasRenderer",
    "CanvasElement",
    "ElementRole",
    "ElementType",
    "ImageElement",
    "ShapeElement",
    "TextElement",
    "make_element",
    "CANVAS_WIDTH",
    "CANVAS_HEIGHT",
]
