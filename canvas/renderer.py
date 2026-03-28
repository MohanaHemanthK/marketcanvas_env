"""
canvas/renderer.py
------------------
PIL-based visual renderer for the MarketCanvas engine.

Responsibilities
----------------
- Render a Canvas to a PIL Image (RGBA)
- Export a numpy RGB array for RL observation spaces
- Save PNG files to disk
- Render element-level annotations (bounding boxes, labels) for debugging

Rendering pipeline
------------------
1.  Fill background
2.  For each visible element in z-index order (painter's algorithm):
      a.  ImageElement  → solid fill + diagonal-line texture + alt_text label
      b.  ShapeElement  → solid fill + optional border + content label
      c.  TextElement   → background fill (transparent) + wrapped text
3.  Optional debug overlay (bounding boxes + element IDs)
"""

from __future__ import annotations

import io
import math
import os
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from canvas.canvas import Canvas
from canvas.elements import CanvasElement, ElementType

# ---------------------------------------------------------------------------
# Font loading — fall back gracefully when no system fonts are available
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """
    Try to load a truetype font at the requested size.
    Falls back to PIL's built-in bitmap font if nothing is found.
    """
    candidates = (
        # Linux
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
         "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ]
        if bold else
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Colour utilities
# ---------------------------------------------------------------------------

def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    """Convert '#RRGGBB' or '#RGB' to (R,G,B,A)."""
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (128, 128, 128, alpha)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (r, g, b, alpha)


def _apply_opacity(
    rgba: tuple[int, int, int, int],
    opacity: float,
) -> tuple[int, int, int, int]:
    return rgba[:3] + (int(rgba[3] * max(0.0, min(1.0, opacity))),)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class CanvasRenderer:
    """
    Renders a Canvas object to a PIL Image.

    Parameters
    ----------
    debug       : if True, draws bounding-box outlines + element IDs
    scale       : pixel multiplier (1 = native resolution; 2 = 2× HiDPI)
    """

    def __init__(self, debug: bool = False, scale: int = 1):
        self.debug = debug
        self.scale = max(1, int(scale))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self, canvas: Canvas) -> Image.Image:
        """
        Render the canvas and return a PIL RGBA Image.

        The image dimensions match canvas.width × canvas.height (× scale).
        """
        w = canvas.width  * self.scale
        h = canvas.height * self.scale
        s = self.scale

        img  = Image.new("RGBA", (w, h), _hex_to_rgba(canvas.bg_color))
        draw = ImageDraw.Draw(img, "RGBA")

        for el in canvas.visible_elements:          # z-sorted, painter order
            self._draw_element(draw, el, s)

        if self.debug:
            self._draw_debug_overlay(draw, canvas, s)

        return img

    def to_rgb_array(self, canvas: Canvas) -> np.ndarray:
        """
        Render and return an RGB numpy array of shape (H, W, 3), dtype uint8.
        Suitable for gymnasium Box observation spaces.
        """
        img = self.render(canvas).convert("RGB")
        return np.array(img, dtype=np.uint8)

    def save_png(
        self,
        canvas: Canvas,
        path: str | Path,
        flatten: bool = True,
    ) -> Path:
        """
        Render and save the canvas to a PNG file.

        Parameters
        ----------
        path    : destination file path (parent dirs created if missing)
        flatten : composite RGBA onto white before saving (cleaner PNG)

        Returns the resolved Path.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        img = self.render(canvas)
        if flatten:
            bg  = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])   # alpha channel as mask
            bg.save(str(p), format="PNG")
        else:
            img.save(str(p), format="PNG")

        return p

    def to_bytes(self, canvas: Canvas, fmt: str = "PNG") -> bytes:
        """Return rendered image as raw bytes (useful for MCP / HTTP responses)."""
        buf = io.BytesIO()
        self.render(canvas).convert("RGB").save(buf, format=fmt)
        return buf.getvalue()

    # ------------------------------------------------------------------
    # Element-level drawing
    # ------------------------------------------------------------------

    def _draw_element(
        self,
        draw:  ImageDraw.ImageDraw,
        el:    CanvasElement,
        scale: int,
    ) -> None:
        x1 = int(el.x  * scale)
        y1 = int(el.y  * scale)
        x2 = int(el.x2 * scale)
        y2 = int(el.y2 * scale)
        fill = _apply_opacity(_hex_to_rgba(el.color), el.opacity)

        if el.type == ElementType.IMAGE:
            self._draw_image_element(draw, el, x1, y1, x2, y2, fill, scale)
        elif el.type == ElementType.SHAPE:
            self._draw_shape_element(draw, el, x1, y1, x2, y2, fill, scale)
        elif el.type == ElementType.TEXT:
            self._draw_text_element(draw, el, x1, y1, x2, y2, scale)

    def _draw_image_element(
        self,
        draw:  ImageDraw.ImageDraw,
        el:    CanvasElement,
        x1: int, y1: int, x2: int, y2: int,
        fill:  tuple,
        scale: int,
    ) -> None:
        """Colored bounding box + cross-hatch texture to suggest an image."""
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], fill=fill)

        # Diagonal hatch lines
        hatch_color = _apply_opacity((0, 0, 0, 60), el.opacity)
        step = 20 * scale
        for offset in range(-(y2 - y1), (x2 - x1), step):
            draw.line(
                [(x1 + offset, y1), (x1 + offset + (y2 - y1), y2)],
                fill=hatch_color,
                width=max(1, scale),
            )

        # Border
        draw.rectangle([x1, y1, x2 - 1, y2 - 1],
                       outline=_apply_opacity((80, 80, 80, 200), el.opacity),
                       width=max(1, scale))

        # Label
        label = el.alt_text or el.content or "[ image ]"
        self._draw_centered_text(draw, label, x1, y1, x2, y2,
                                 el.text_color, 12 * scale, bold=False)

    def _draw_shape_element(
        self,
        draw:  ImageDraw.ImageDraw,
        el:    CanvasElement,
        x1: int, y1: int, x2: int, y2: int,
        fill:  tuple,
        scale: int,
    ) -> None:
        """Filled rectangle with optional border and centered content label."""
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], fill=fill)

        # Border
        if hasattr(el, "border_width") and el.border_width > 0:
            bc = _apply_opacity(_hex_to_rgba(el.border_color or el.color), el.opacity)
            draw.rectangle([x1, y1, x2 - 1, y2 - 1],
                           outline=bc,
                           width=max(1, el.border_width * scale))

        if el.content:
            self._draw_centered_text(draw, el.content, x1, y1, x2, y2,
                                     el.text_color, 14 * scale, bold=True)

    def _draw_text_element(
        self,
        draw:  ImageDraw.ImageDraw,
        el:    CanvasElement,
        x1: int, y1: int, x2: int, y2: int,
        scale: int,
    ) -> None:
        """Semi-transparent background + wrapped text content."""
        # Very light fill so text box boundary is visible
        bg_fill = _apply_opacity(_hex_to_rgba(el.color), min(el.opacity, 0.15))
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], fill=bg_fill)

        if el.content:
            font_size  = getattr(el, "font_size", 18) * scale
            is_bold    = getattr(el, "font_weight", "bold") == "bold"
            self._draw_centered_text(
                draw, el.content, x1, y1, x2, y2,
                el.text_color, font_size, bold=is_bold,
            )

    # ------------------------------------------------------------------
    # Text rendering helpers
    # ------------------------------------------------------------------

    def _draw_centered_text(
        self,
        draw:       ImageDraw.ImageDraw,
        text:       str,
        x1: int, y1: int, x2: int, y2: int,
        hex_color:  str,
        font_size:  int,
        bold:       bool = False,
        padding:    int  = 4,
    ) -> None:
        """
        Draw text centred inside the rectangle [x1,y1] → [x2,y2].
        Long strings are word-wrapped to fit the available width.
        """
        font      = _load_font(max(8, font_size), bold=bold)
        text_fill = _hex_to_rgba(hex_color)
        max_w     = (x2 - x1) - padding * 2

        # Word-wrap
        lines  = self._wrap_text(draw, text, font, max_w)
        if not lines:
            return

        # Total text block height
        line_h = self._line_height(draw, font)
        total_h = line_h * len(lines)

        # Starting y — vertically centred
        ty = y1 + ((y2 - y1) - total_h) // 2

        for line in lines:
            lw = self._text_width(draw, line, font)
            tx = x1 + ((x2 - x1) - lw) // 2
            draw.text((tx, ty), line, font=font, fill=text_fill)
            ty += line_h

    def _wrap_text(
        self,
        draw:    ImageDraw.ImageDraw,
        text:    str,
        font:    ImageFont.FreeTypeFont | ImageFont.ImageFont,
        max_w:   int,
    ) -> list[str]:
        """Greedy word-wrap; returns list of line strings."""
        words  = text.split()
        lines  = []
        current: list[str] = []
        for word in words:
            test = " ".join(current + [word])
            if self._text_width(draw, test, font) <= max_w or not current:
                current.append(word)
            else:
                lines.append(" ".join(current))
                current = [word]
        if current:
            lines.append(" ".join(current))
        return lines

    @staticmethod
    def _text_width(
        draw: ImageDraw.ImageDraw,
        text: str,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ) -> int:
        try:
            return draw.textlength(text, font=font)
        except AttributeError:
            return draw.textsize(text, font=font)[0]   # older Pillow

    @staticmethod
    def _line_height(
        draw: ImageDraw.ImageDraw,
        font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
        sample: str = "Ag",
    ) -> int:
        try:
            bb = draw.textbbox((0, 0), sample, font=font)
            return bb[3] - bb[1] + 2
        except AttributeError:
            return draw.textsize(sample, font=font)[1] + 2

    # ------------------------------------------------------------------
    # Debug overlay
    # ------------------------------------------------------------------

    def _draw_debug_overlay(
        self,
        draw:   ImageDraw.ImageDraw,
        canvas: Canvas,
        scale:  int,
    ) -> None:
        """Draw bounding-box outlines and element ID labels in debug mode."""
        debug_font = _load_font(10 * scale)
        colors = [
            (255, 0,   0,   180),
            (0,   200, 0,   180),
            (0,   80,  255, 180),
            (200, 0,   200, 180),
        ]
        for i, el in enumerate(canvas.visible_elements):
            c = colors[i % len(colors)]
            x1 = int(el.x  * scale)
            y1 = int(el.y  * scale)
            x2 = int(el.x2 * scale)
            y2 = int(el.y2 * scale)
            draw.rectangle([x1, y1, x2, y2], outline=c, width=max(1, scale))
            label = f"{el.id} [{el.role.value}]"
            draw.text((x1 + 2, y1 + 2), label, font=debug_font, fill=c)
