"""
tests/test_canvas.py
--------------------
Unit tests for canvas/elements.py, canvas/canvas.py, canvas/renderer.py
"""

import sys, json
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from canvas.elements import (
    CanvasElement, TextElement, ShapeElement, ImageElement,
    ElementType, ElementRole, make_element,
)
from canvas.canvas import Canvas, ActionResult, CANVAS_WIDTH, CANVAS_HEIGHT
from canvas.renderer import CanvasRenderer


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def empty_canvas():
    return Canvas()

@pytest.fixture
def populated_canvas():
    c = Canvas()
    c.add_element("shape", x=0, y=0, width=800, height=600,
                  color="#FFFFFF", role="background", z_index=0)
    c.add_element("text",  x=100, y=30, width=600, height=80,
                  color="#FFFFFF", text_color="#000000",
                  content="Summer Sale", role="headline", z_index=2)
    c.add_element("image", x=100, y=130, width=600, height=260,
                  color="#88BBFF", role="image", z_index=1)
    c.add_element("shape", x=300, y=440, width=200, height=60,
                  color="#FFD700", text_color="#000000",
                  content="Shop Now", role="cta", z_index=3)
    return c

@pytest.fixture
def renderer():
    return CanvasRenderer(debug=False, scale=1)


# ─────────────────────────────────────────────
# 1 · Elements
# ─────────────────────────────────────────────

class TestElements:

    def test_text_element_type(self):
        el = TextElement(content="Hello")
        assert el.type == ElementType.TEXT

    def test_shape_element_type(self):
        el = ShapeElement(content="Button")
        assert el.type == ElementType.SHAPE

    def test_image_element_type(self):
        el = ImageElement()
        assert el.type == ElementType.IMAGE

    def test_derived_x2(self):
        el = TextElement(x=10, y=20, width=200, height=50)
        assert el.x2 == 210

    def test_derived_y2(self):
        el = TextElement(x=10, y=20, width=200, height=50)
        assert el.y2 == 70

    def test_center_x(self):
        el = ShapeElement(x=100, y=0, width=200, height=100)
        assert el.center_x == 200

    def test_center_y(self):
        el = ShapeElement(x=0, y=100, width=200, height=80)
        assert el.center_y == 140

    def test_area(self):
        el = ShapeElement(x=0, y=0, width=300, height=200)
        assert el.area == 60_000

    def test_overlaps_true(self):
        a = ShapeElement(x=0,   y=0,  width=200, height=200)
        b = ShapeElement(x=100, y=100, width=200, height=200)
        assert a.overlaps(b)

    def test_overlaps_false_adjacent(self):
        a = ShapeElement(x=0,   y=0, width=100, height=100)
        b = ShapeElement(x=100, y=0, width=100, height=100)
        assert not a.overlaps(b)

    def test_overlaps_false_gap(self):
        a = ShapeElement(x=0,   y=0, width=100, height=100)
        b = ShapeElement(x=200, y=0, width=100, height=100)
        assert not a.overlaps(b)

    def test_overlap_area_nonzero(self):
        a = ShapeElement(x=0,   y=0,   width=200, height=200)
        b = ShapeElement(x=100, y=100, width=200, height=200)
        assert a.overlap_area(b) == 100 * 100

    def test_overlap_area_zero(self):
        a = ShapeElement(x=0,   y=0, width=100, height=100)
        b = ShapeElement(x=200, y=0, width=100, height=100)
        assert a.overlap_area(b) == 0

    def test_to_dict_required_keys(self):
        el = TextElement(content="Hi", x=10, y=20, width=100, height=40)
        d  = el.to_dict()
        for key in ("id","type","role","x","y","width","height",
                    "color","text_color","content","bbox","center"):
            assert key in d, f"Missing key: {key}"

    def test_text_to_dict_extra_keys(self):
        el = TextElement(font_size=24, font_weight="bold", text_align="center")
        d  = el.to_dict()
        assert "font_size"   in d
        assert "font_weight" in d
        assert "text_align"  in d

    def test_shape_to_dict_extra_keys(self):
        el = ShapeElement(border_radius=8, border_color="#FF0000", border_width=2)
        d  = el.to_dict()
        assert "border_radius" in d
        assert "border_color"  in d

    def test_image_to_dict_extra_keys(self):
        el = ImageElement(alt_text="Beach", asset_url="s3://img.png")
        d  = el.to_dict()
        assert "alt_text"  in d
        assert "asset_url" in d

    def test_make_element_text(self):
        el = make_element("text", content="X")
        assert el.type == ElementType.TEXT

    def test_make_element_shape(self):
        el = make_element("shape")
        assert el.type == ElementType.SHAPE

    def test_make_element_image(self):
        el = make_element("image")
        assert el.type == ElementType.IMAGE

    def test_make_element_with_role_string(self):
        el = make_element("text", role="headline", content="H")
        assert el.role == ElementRole.HEADLINE

    def test_make_element_invalid_type(self):
        with pytest.raises(ValueError):
            make_element("banana")

    def test_unique_ids(self):
        ids = {make_element("text").id for _ in range(50)}
        assert len(ids) == 50


# ─────────────────────────────────────────────
# 2 · Canvas
# ─────────────────────────────────────────────

class TestCanvas:

    def test_initial_dimensions(self, empty_canvas):
        assert empty_canvas.width  == CANVAS_WIDTH
        assert empty_canvas.height == CANVAS_HEIGHT

    def test_initial_empty(self, empty_canvas):
        assert empty_canvas.element_count == 0

    def test_add_element_returns_success(self, empty_canvas):
        r = empty_canvas.add_element("text", x=0, y=0, width=100, height=50,
                                     content="Hi", color="#FFF", text_color="#000")
        assert r.success
        assert r.element_id

    def test_add_increments_count(self, empty_canvas):
        empty_canvas.add_element("shape", x=0, y=0, width=50, height=50)
        assert empty_canvas.element_count == 1

    def test_add_three_types(self, empty_canvas):
        empty_canvas.add_element("text",  x=0, y=0, width=100, height=40, content="T")
        empty_canvas.add_element("shape", x=0, y=50, width=100, height=40)
        empty_canvas.add_element("image", x=0, y=100, width=100, height=40)
        assert empty_canvas.element_count == 3

    def test_get_element_found(self, populated_canvas):
        ids = [e.id for e in populated_canvas.elements]
        el  = populated_canvas.get_element(ids[0])
        assert el is not None
        assert el.id == ids[0]

    def test_get_element_not_found(self, empty_canvas):
        assert empty_canvas.get_element("ghost") is None

    def test_get_elements_by_role(self, populated_canvas):
        ctas = populated_canvas.get_elements_by_role(ElementRole.CTA)
        assert len(ctas) == 1
        assert ctas[0].role == ElementRole.CTA

    def test_z_index_ordering(self, populated_canvas):
        els = populated_canvas.elements
        for i in range(len(els) - 1):
            assert els[i].z_index <= els[i + 1].z_index

    def test_move_element(self, populated_canvas):
        eid = populated_canvas.get_elements_by_role(ElementRole.CTA)[0].id
        r   = populated_canvas.move_element(eid, new_x=50, new_y=500)
        assert r.success
        el  = populated_canvas.get_element(eid)
        assert el.x == 50
        assert el.y == 500

    def test_move_clamped_to_canvas(self, empty_canvas):
        r  = empty_canvas.add_element("shape", x=0, y=0, width=100, height=100)
        eid = r.element_id
        empty_canvas.move_element(eid, new_x=9000, new_y=9000)
        el = empty_canvas.get_element(eid)
        assert el.x <= CANVAS_WIDTH  - el.width
        assert el.y <= CANVAS_HEIGHT - el.height

    def test_move_nonexistent_fails(self, empty_canvas):
        r = empty_canvas.move_element("nope", new_x=0, new_y=0)
        assert not r.success

    def test_resize_element(self, populated_canvas):
        eid = populated_canvas.get_elements_by_role(ElementRole.HEADLINE)[0].id
        r   = populated_canvas.resize_element(eid, new_width=500, new_height=100)
        assert r.success
        el  = populated_canvas.get_element(eid)
        assert el.width  == 500
        assert el.height == 100

    def test_change_color(self, populated_canvas):
        eid = populated_canvas.get_elements_by_role(ElementRole.CTA)[0].id
        r   = populated_canvas.change_element_color(eid, color="#FF0000")
        assert r.success
        assert populated_canvas.get_element(eid).color == "#FF0000"

    def test_change_text_color(self, populated_canvas):
        eid = populated_canvas.get_elements_by_role(ElementRole.HEADLINE)[0].id
        r   = populated_canvas.change_element_color(eid, text_color="#AABBCC")
        assert r.success
        assert populated_canvas.get_element(eid).text_color == "#AABBCC"

    def test_change_color_missing_args_fails(self, populated_canvas):
        eid = populated_canvas.get_elements_by_role(ElementRole.CTA)[0].id
        r   = populated_canvas.change_element_color(eid)
        assert not r.success

    def test_update_content(self, populated_canvas):
        eid = populated_canvas.get_elements_by_role(ElementRole.HEADLINE)[0].id
        r   = populated_canvas.update_content(eid, "New Headline Text")
        assert r.success
        assert "New Headline Text" in populated_canvas.get_element(eid).content

    def test_delete_element(self, populated_canvas):
        eid = populated_canvas.get_elements_by_role(ElementRole.CTA)[0].id
        r   = populated_canvas.delete_element(eid)
        assert r.success
        assert populated_canvas.get_element(eid) is None

    def test_delete_nonexistent_fails(self, empty_canvas):
        r = empty_canvas.delete_element("ghost")
        assert not r.success

    def test_set_z_index(self, populated_canvas):
        eid = populated_canvas.elements[0].id
        r   = populated_canvas.set_z_index(eid, 99)
        assert r.success
        assert populated_canvas.get_element(eid).z_index == 99

    def test_bring_to_front(self, populated_canvas):
        eid     = populated_canvas.elements[0].id
        old_max = max(e.z_index for e in populated_canvas.elements)
        populated_canvas.bring_to_front(eid)
        assert populated_canvas.get_element(eid).z_index > old_max

    def test_send_to_back(self, populated_canvas):
        eid     = populated_canvas.elements[-1].id
        old_min = min(e.z_index for e in populated_canvas.elements)
        populated_canvas.send_to_back(eid)
        assert populated_canvas.get_element(eid).z_index < old_min

    def test_set_visibility_false(self, populated_canvas):
        eid = populated_canvas.elements[0].id
        populated_canvas.set_visibility(eid, False)
        assert not populated_canvas.get_element(eid).visible

    def test_visible_elements_excludes_hidden(self, populated_canvas):
        eid = populated_canvas.elements[0].id
        populated_canvas.set_visibility(eid, False)
        ids = [e.id for e in populated_canvas.visible_elements]
        assert eid not in ids

    # ── low-level actions ──────────────────────────────────────────────

    def test_mouse_move(self, empty_canvas):
        r = empty_canvas.mouse_move(100, 200)
        assert r.success
        assert empty_canvas.cursor_pos == (100.0, 200.0)

    def test_mouse_move_clamped(self, empty_canvas):
        empty_canvas.mouse_move(99999, 99999)
        x, y = empty_canvas.cursor_pos
        assert x < CANVAS_WIDTH
        assert y < CANVAS_HEIGHT

    def test_mouse_click_focuses(self, populated_canvas):
        el = populated_canvas.get_elements_by_role(ElementRole.CTA)[0]
        populated_canvas.mouse_move(el.center_x, el.center_y)
        r = populated_canvas.mouse_click()
        assert r.success
        assert r.element_id == el.id

    def test_mouse_click_empty_area(self, empty_canvas):
        r = empty_canvas.mouse_click()
        assert r.success
        assert r.element_id == ""

    def test_mouse_drag_moves_element(self, populated_canvas):
        el  = populated_canvas.get_elements_by_role(ElementRole.CTA)[0]
        ox  = el.x
        r   = populated_canvas.mouse_drag(el.center_x, el.center_y,
                                           el.center_x + 50, el.center_y)
        assert r.success
        assert abs(populated_canvas.get_element(el.id).x - (ox + 50)) < 2

    def test_mouse_drag_no_target_fails(self, empty_canvas):
        r = empty_canvas.mouse_drag(10, 10, 100, 100)
        assert not r.success

    def test_keyboard_type_requires_focus(self, empty_canvas):
        r = empty_canvas.keyboard_type("hello")
        assert not r.success

    def test_keyboard_type_appends(self, populated_canvas):
        el = populated_canvas.get_elements_by_role(ElementRole.HEADLINE)[0]
        populated_canvas.mouse_move(el.center_x, el.center_y)
        populated_canvas.mouse_click()
        original = el.content
        populated_canvas.keyboard_type(" EXTRA")
        assert populated_canvas.get_element(el.id).content == original + " EXTRA"

    # ── execute_action dispatcher ──────────────────────────────────────

    def test_execute_action_add(self, empty_canvas):
        r = empty_canvas.execute_action({
            "type": "add_element", "element_type": "shape",
            "x": 0, "y": 0, "width": 100, "height": 50,
        })
        assert r.success

    def test_execute_action_unknown(self, empty_canvas):
        r = empty_canvas.execute_action({"type": "quantum_leap"})
        assert not r.success

    def test_execute_action_bad_kwargs(self, empty_canvas):
        r = empty_canvas.execute_action({
            "type": "move_element",
            "element_id": "fake",
            "new_x": 0,
            "new_y": 0,
        })
        assert not r.success   # element not found

    # ── semantic state ─────────────────────────────────────────────────

    def test_semantic_state_structure(self, populated_canvas):
        s = populated_canvas.get_semantic_state()
        assert "canvas"   in s
        assert "elements" in s
        assert "spatial_relationships" in s
        assert "cursor"   in s

    def test_semantic_state_json_serialisable(self, populated_canvas):
        s   = populated_canvas.get_semantic_state()
        raw = json.dumps(s)
        assert len(raw) > 10

    def test_semantic_state_element_count(self, populated_canvas):
        s = populated_canvas.get_semantic_state()
        assert s["canvas"]["element_count"] == 4

    def test_spatial_relationships_exist(self, populated_canvas):
        s = populated_canvas.get_semantic_state()
        assert isinstance(s["spatial_relationships"], list)

    # ── snapshot / restore ─────────────────────────────────────────────

    def test_snapshot_restore(self, populated_canvas):
        snap = populated_canvas.snapshot()
        count_before = populated_canvas.element_count
        populated_canvas.clear()
        assert populated_canvas.element_count == 0
        populated_canvas.restore(snap)
        assert populated_canvas.element_count == count_before

    def test_clear_empties_canvas(self, populated_canvas):
        populated_canvas.clear()
        assert populated_canvas.element_count == 0

    # ── max elements cap ───────────────────────────────────────────────

    def test_max_elements_cap(self):
        c = Canvas(max_elements=3)
        for i in range(3):
            r = c.add_element("shape", x=0, y=i*10, width=10, height=10)
            assert r.success
        r_over = c.add_element("shape", x=0, y=100, width=10, height=10)
        assert not r_over.success


# ─────────────────────────────────────────────
# 3 · Renderer
# ─────────────────────────────────────────────

class TestRenderer:

    def test_render_returns_image(self, populated_canvas, renderer):
        from PIL import Image
        img = renderer.render(populated_canvas)
        assert isinstance(img, Image.Image)

    def test_render_correct_size(self, populated_canvas, renderer):
        img = renderer.render(populated_canvas)
        assert img.size == (800, 600)

    def test_render_empty_canvas(self, empty_canvas, renderer):
        img = renderer.render(empty_canvas)
        assert img.size == (800, 600)

    def test_to_rgb_array_shape(self, populated_canvas, renderer):
        arr = renderer.to_rgb_array(populated_canvas)
        assert arr.shape == (600, 800, 3)

    def test_to_rgb_array_dtype(self, populated_canvas, renderer):
        arr = renderer.to_rgb_array(populated_canvas)
        assert arr.dtype == np.uint8

    def test_save_png(self, populated_canvas, renderer, tmp_path):
        out = tmp_path / "test.png"
        saved = renderer.save_png(populated_canvas, out)
        assert saved.exists()
        assert saved.stat().st_size > 0

    def test_debug_render(self, populated_canvas):
        dbg = CanvasRenderer(debug=True)
        from PIL import Image
        img = dbg.render(populated_canvas)
        assert isinstance(img, Image.Image)

    def test_scale_2x(self, populated_canvas):
        r2 = CanvasRenderer(scale=2)
        img = r2.render(populated_canvas)
        assert img.size == (1600, 1200)

    def test_to_bytes(self, populated_canvas, renderer):
        raw = renderer.to_bytes(populated_canvas)
        assert isinstance(raw, bytes)
        assert len(raw) > 100

    def test_all_element_types_render(self, renderer):
        c = Canvas()
        c.add_element("text",  x=10, y=10, width=200, height=60,
                      content="Hello", color="#FFFFFF", text_color="#000000")
        c.add_element("shape", x=10, y=80, width=200, height=60,
                      color="#FF5733", border_width=2, border_color="#000000")
        c.add_element("image", x=10, y=150, width=200, height=100,
                      color="#88BBFF", alt_text="Test image")
        arr = renderer.to_rgb_array(c)
        assert arr.shape == (600, 800, 3)
        # Confirm not all pixels are white (elements were drawn)
        assert arr.min() < 255
