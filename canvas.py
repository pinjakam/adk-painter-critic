"""Persistent 200x200 RGB drawing canvas and ADK-compatible drawing tools.

All drawing tools mutate the same in-memory Pillow image so the canvas persists
across agent rounds. Artistic content must come from the Painter agent; this
module never invents artwork on its own.
"""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

CANVAS_SIZE = 200
COORD_MIN = 0
COORD_MAX = CANVAS_SIZE - 1
DEFAULT_BACKGROUND = (255, 255, 255)

_canvas: Image.Image | None = None


def _ensure_canvas() -> Image.Image:
    """Return the persistent canvas, creating a blank one if needed."""
    global _canvas
    if _canvas is None:
        _canvas = _new_blank_image()
    return _canvas


def _new_blank_image() -> Image.Image:
    """Create a fresh blank RGB canvas."""
    return Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), DEFAULT_BACKGROUND)


def _result(
    *,
    success: bool,
    tool: str,
    message: str,
    error: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable tool response."""
    payload: dict[str, Any] = {
        "success": success,
        "tool": tool,
        "message": message,
    }
    if error is not None:
        payload["error"] = error
    if details is not None:
        payload["details"] = details
    # Ensure the payload is always JSON-serializable.
    json.dumps(payload)
    return payload


def _parse_hex_color(color: str) -> tuple[int, int, int] | str:
    """Parse a hexadecimal RGB color into an (R, G, B) tuple.

    Accepts forms like '#RRGGBB' or 'RRGGBB'. Returns an error string on failure.
    """
    if not isinstance(color, str):
        return "Color must be a hexadecimal RGB string such as '#FF0000'."

    value = color.strip()
    if value.startswith("#"):
        value = value[1:]
    if len(value) != 6:
        return "Color must be a 6-digit hexadecimal RGB value such as '#FF0000'."
    try:
        r = int(value[0:2], 16)
        g = int(value[2:4], 16)
        b = int(value[4:6], 16)
    except ValueError:
        return "Color contains invalid hexadecimal digits."
    return (r, g, b)


def _validate_coord(name: str, value: Any) -> int | str:
    """Validate a single canvas coordinate in [0, 199]."""
    if isinstance(value, bool) or not isinstance(value, int):
        return f"{name} must be an integer between {COORD_MIN} and {COORD_MAX}."
    if value < COORD_MIN or value > COORD_MAX:
        return f"{name}={value} is out of range; expected {COORD_MIN}-{COORD_MAX}."
    return value


def _validate_width(width: Any) -> int | str:
    """Validate a positive integer line/brush width."""
    if isinstance(width, bool) or not isinstance(width, int):
        return "width must be a positive integer."
    if width < 1:
        return "width must be at least 1."
    if width > CANVAS_SIZE:
        return f"width must be at most {CANVAS_SIZE}."
    return width


def _validate_bool(name: str, value: Any) -> bool | str:
    """Validate a boolean flag."""
    if not isinstance(value, bool):
        return f"{name} must be a boolean."
    return value


def _normalize_box(
    x1: int, y1: int, x2: int, y2: int
) -> tuple[int, int, int, int]:
    """Return a box with sorted corners (left, top, right, bottom)."""
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    return left, top, right, bottom


def _parse_points(points: Any, *, min_points: int) -> list[tuple[int, int]] | str:
    """Validate a list of [x, y] points for polygons or brush strokes."""
    if not isinstance(points, list):
        return "points must be a list of [x, y] coordinate pairs."
    if len(points) < min_points:
        return f"points must contain at least {min_points} coordinate pairs."

    parsed: list[tuple[int, int]] = []
    for index, point in enumerate(points):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return (
                f"points[{index}] must be a [x, y] pair with exactly two integers."
            )
        x_result = _validate_coord(f"points[{index}].x", point[0])
        if isinstance(x_result, str):
            return x_result
        y_result = _validate_coord(f"points[{index}].y", point[1])
        if isinstance(y_result, str):
            return y_result
        parsed.append((x_result, y_result))
    return parsed


def initialize_canvas() -> dict[str, Any]:
    """Initialize a blank persistent RGB canvas of exactly 200x200 pixels.

    Creates the in-memory canvas if it does not exist yet. Existing artwork is
    left unchanged so agent rounds can keep drawing on the same image.

    Returns:
        A JSON-serializable status dictionary describing the canvas state.
    """
    canvas = _ensure_canvas()
    return _result(
        success=True,
        tool="initialize_canvas",
        message="Canvas is ready.",
        details={
            "width": canvas.width,
            "height": canvas.height,
            "mode": canvas.mode,
            "background": list(DEFAULT_BACKGROUND),
        },
    )


def reset_canvas() -> dict[str, Any]:
    """Reset the persistent canvas to a blank white 200x200 RGB image.

    Use this between separate application runs. Do not call it between Painter
    turns within the same run.

    Returns:
        A JSON-serializable status dictionary confirming the reset.
    """
    global _canvas
    _canvas = _new_blank_image()
    return _result(
        success=True,
        tool="reset_canvas",
        message="Canvas reset to a blank 200x200 RGB image.",
        details={
            "width": _canvas.width,
            "height": _canvas.height,
            "mode": _canvas.mode,
            "background": list(DEFAULT_BACKGROUND),
        },
    )


def get_canvas_png_bytes() -> bytes:
    """Return the current canvas encoded as PNG bytes for multimodal input.

    Returns:
        PNG image bytes for the persistent 200x200 canvas.
    """
    canvas = _ensure_canvas()
    buffer = BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue()


def save_canvas(path: str) -> dict[str, Any]:
    """Save a PNG snapshot of the current canvas to the given file path.

    Args:
        path: Destination file path. Parent directories are created when needed.

    Returns:
        A JSON-serializable status dictionary with the saved path and size.
    """
    try:
        if not isinstance(path, str) or not path.strip():
            return _result(
                success=False,
                tool="save_canvas",
                message="Failed to save canvas.",
                error="path must be a non-empty string.",
            )

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        canvas = _ensure_canvas()
        canvas.save(destination, format="PNG")
        return _result(
            success=True,
            tool="save_canvas",
            message=f"Canvas saved to {destination.as_posix()}.",
            details={
                "path": destination.as_posix(),
                "width": canvas.width,
                "height": canvas.height,
                "mode": canvas.mode,
            },
        )
    except Exception as exc:  # noqa: BLE001 - tool must not crash the agent
        return _result(
            success=False,
            tool="save_canvas",
            message="Failed to save canvas.",
            error=str(exc),
        )


def draw_rectangle(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: str,
    filled: bool = True,
    width: int = 1,
) -> dict[str, Any]:
    """Draw a rectangle on the persistent canvas.

    Args:
        x1: First corner X coordinate (0-199).
        y1: First corner Y coordinate (0-199).
        x2: Opposite corner X coordinate (0-199).
        y2: Opposite corner Y coordinate (0-199).
        color: Hexadecimal RGB color such as '#336699'.
        filled: If True, fill the rectangle; if False, draw only the outline.
        width: Outline thickness in pixels when filled is False.

    Returns:
        A JSON-serializable dictionary describing success or validation errors.
    """
    tool = "draw_rectangle"
    try:
        coords = [
            _validate_coord("x1", x1),
            _validate_coord("y1", y1),
            _validate_coord("x2", x2),
            _validate_coord("y2", y2),
        ]
        for item in coords:
            if isinstance(item, str):
                return _result(
                    success=False, tool=tool, message="Invalid arguments.", error=item
                )
        x1_i, y1_i, x2_i, y2_i = coords  # type: ignore[misc]

        rgb = _parse_hex_color(color)
        if isinstance(rgb, str):
            return _result(
                success=False, tool=tool, message="Invalid arguments.", error=rgb
            )

        filled_flag = _validate_bool("filled", filled)
        if isinstance(filled_flag, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=filled_flag,
            )

        line_width = _validate_width(width)
        if isinstance(line_width, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=line_width,
            )

        left, top, right, bottom = _normalize_box(x1_i, y1_i, x2_i, y2_i)
        draw = ImageDraw.Draw(_ensure_canvas())
        if filled_flag:
            draw.rectangle((left, top, right, bottom), fill=rgb, outline=rgb)
        else:
            draw.rectangle(
                (left, top, right, bottom), outline=rgb, width=line_width
            )

        return _result(
            success=True,
            tool=tool,
            message="Rectangle drawn.",
            details={
                "box": [left, top, right, bottom],
                "color": color,
                "filled": filled_flag,
                "width": line_width,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _result(
            success=False,
            tool=tool,
            message="Failed to draw rectangle.",
            error=str(exc),
        )


def draw_ellipse(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: str,
    filled: bool = True,
    width: int = 1,
) -> dict[str, Any]:
    """Draw an ellipse inside the bounding box on the persistent canvas.

    Args:
        x1: Bounding-box corner X coordinate (0-199).
        y1: Bounding-box corner Y coordinate (0-199).
        x2: Opposite bounding-box corner X coordinate (0-199).
        y2: Opposite bounding-box corner Y coordinate (0-199).
        color: Hexadecimal RGB color such as '#00AAFF'.
        filled: If True, fill the ellipse; if False, draw only the outline.
        width: Outline thickness in pixels when filled is False.

    Returns:
        A JSON-serializable dictionary describing success or validation errors.
    """
    tool = "draw_ellipse"
    try:
        coords = [
            _validate_coord("x1", x1),
            _validate_coord("y1", y1),
            _validate_coord("x2", x2),
            _validate_coord("y2", y2),
        ]
        for item in coords:
            if isinstance(item, str):
                return _result(
                    success=False, tool=tool, message="Invalid arguments.", error=item
                )
        x1_i, y1_i, x2_i, y2_i = coords  # type: ignore[misc]

        rgb = _parse_hex_color(color)
        if isinstance(rgb, str):
            return _result(
                success=False, tool=tool, message="Invalid arguments.", error=rgb
            )

        filled_flag = _validate_bool("filled", filled)
        if isinstance(filled_flag, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=filled_flag,
            )

        line_width = _validate_width(width)
        if isinstance(line_width, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=line_width,
            )

        left, top, right, bottom = _normalize_box(x1_i, y1_i, x2_i, y2_i)
        draw = ImageDraw.Draw(_ensure_canvas())
        if filled_flag:
            draw.ellipse((left, top, right, bottom), fill=rgb, outline=rgb)
        else:
            draw.ellipse((left, top, right, bottom), outline=rgb, width=line_width)

        return _result(
            success=True,
            tool=tool,
            message="Ellipse drawn.",
            details={
                "box": [left, top, right, bottom],
                "color": color,
                "filled": filled_flag,
                "width": line_width,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _result(
            success=False,
            tool=tool,
            message="Failed to draw ellipse.",
            error=str(exc),
        )


def draw_polygon(
    points: list[list[int]],
    color: str,
    filled: bool = True,
    width: int = 1,
) -> dict[str, Any]:
    """Draw a polygon connecting the given points on the persistent canvas.

    Args:
        points: List of [x, y] integer pairs. At least 3 points are required.
        color: Hexadecimal RGB color such as '#228B22'.
        filled: If True, fill the polygon; if False, draw only the outline.
        width: Outline thickness in pixels when filled is False.

    Returns:
        A JSON-serializable dictionary describing success or validation errors.
    """
    tool = "draw_polygon"
    try:
        parsed_points = _parse_points(points, min_points=3)
        if isinstance(parsed_points, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=parsed_points,
            )

        rgb = _parse_hex_color(color)
        if isinstance(rgb, str):
            return _result(
                success=False, tool=tool, message="Invalid arguments.", error=rgb
            )

        filled_flag = _validate_bool("filled", filled)
        if isinstance(filled_flag, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=filled_flag,
            )

        line_width = _validate_width(width)
        if isinstance(line_width, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=line_width,
            )

        draw = ImageDraw.Draw(_ensure_canvas())
        if filled_flag:
            draw.polygon(parsed_points, fill=rgb, outline=rgb)
        else:
            draw.polygon(parsed_points, outline=rgb, width=line_width)

        return _result(
            success=True,
            tool=tool,
            message="Polygon drawn.",
            details={
                "points": [list(point) for point in parsed_points],
                "color": color,
                "filled": filled_flag,
                "width": line_width,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _result(
            success=False,
            tool=tool,
            message="Failed to draw polygon.",
            error=str(exc),
        )


def draw_line(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: str,
    width: int = 1,
) -> dict[str, Any]:
    """Draw a straight line between two points on the persistent canvas.

    Args:
        x1: Start X coordinate (0-199).
        y1: Start Y coordinate (0-199).
        x2: End X coordinate (0-199).
        y2: End Y coordinate (0-199).
        color: Hexadecimal RGB color such as '#000000'.
        width: Line thickness in pixels.

    Returns:
        A JSON-serializable dictionary describing success or validation errors.
    """
    tool = "draw_line"
    try:
        coords = [
            _validate_coord("x1", x1),
            _validate_coord("y1", y1),
            _validate_coord("x2", x2),
            _validate_coord("y2", y2),
        ]
        for item in coords:
            if isinstance(item, str):
                return _result(
                    success=False, tool=tool, message="Invalid arguments.", error=item
                )
        x1_i, y1_i, x2_i, y2_i = coords  # type: ignore[misc]

        rgb = _parse_hex_color(color)
        if isinstance(rgb, str):
            return _result(
                success=False, tool=tool, message="Invalid arguments.", error=rgb
            )

        line_width = _validate_width(width)
        if isinstance(line_width, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=line_width,
            )

        draw = ImageDraw.Draw(_ensure_canvas())
        draw.line((x1_i, y1_i, x2_i, y2_i), fill=rgb, width=line_width)

        return _result(
            success=True,
            tool=tool,
            message="Line drawn.",
            details={
                "start": [x1_i, y1_i],
                "end": [x2_i, y2_i],
                "color": color,
                "width": line_width,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _result(
            success=False,
            tool=tool,
            message="Failed to draw line.",
            error=str(exc),
        )


def draw_gradient(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    start_color: str,
    end_color: str,
    direction: str = "vertical",
) -> dict[str, Any]:
    """Fill a rectangular region with a vertical or horizontal color gradient.

    Args:
        x1: Region corner X coordinate (0-199).
        y1: Region corner Y coordinate (0-199).
        x2: Opposite region corner X coordinate (0-199).
        y2: Opposite region corner Y coordinate (0-199).
        start_color: Hexadecimal RGB color at the start of the gradient.
        end_color: Hexadecimal RGB color at the end of the gradient.
        direction: Either 'vertical' (top-to-bottom) or 'horizontal' (left-to-right).

    Returns:
        A JSON-serializable dictionary describing success or validation errors.
    """
    tool = "draw_gradient"
    try:
        coords = [
            _validate_coord("x1", x1),
            _validate_coord("y1", y1),
            _validate_coord("x2", x2),
            _validate_coord("y2", y2),
        ]
        for item in coords:
            if isinstance(item, str):
                return _result(
                    success=False, tool=tool, message="Invalid arguments.", error=item
                )
        x1_i, y1_i, x2_i, y2_i = coords  # type: ignore[misc]

        start_rgb = _parse_hex_color(start_color)
        if isinstance(start_rgb, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=f"start_color: {start_rgb}",
            )
        end_rgb = _parse_hex_color(end_color)
        if isinstance(end_rgb, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=f"end_color: {end_rgb}",
            )

        if not isinstance(direction, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error="direction must be 'vertical' or 'horizontal'.",
            )
        direction_norm = direction.strip().lower()
        if direction_norm not in {"vertical", "horizontal"}:
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error="direction must be 'vertical' or 'horizontal'.",
            )

        left, top, right, bottom = _normalize_box(x1_i, y1_i, x2_i, y2_i)
        canvas = _ensure_canvas()
        pixels = canvas.load()
        assert pixels is not None

        span_x = max(right - left, 1)
        span_y = max(bottom - top, 1)

        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                if direction_norm == "horizontal":
                    t = (x - left) / span_x
                else:
                    t = (y - top) / span_y
                r = int(start_rgb[0] + (end_rgb[0] - start_rgb[0]) * t)
                g = int(start_rgb[1] + (end_rgb[1] - start_rgb[1]) * t)
                b = int(start_rgb[2] + (end_rgb[2] - start_rgb[2]) * t)
                pixels[x, y] = (r, g, b)

        return _result(
            success=True,
            tool=tool,
            message="Gradient drawn.",
            details={
                "box": [left, top, right, bottom],
                "start_color": start_color,
                "end_color": end_color,
                "direction": direction_norm,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _result(
            success=False,
            tool=tool,
            message="Failed to draw gradient.",
            error=str(exc),
        )


def draw_brush_stroke(
    points: list[list[int]],
    color: str,
    width: int = 3,
) -> dict[str, Any]:
    """Draw a connected brush stroke through multiple points.

    Args:
        points: List of [x, y] integer pairs. At least 2 points are required.
        color: Hexadecimal RGB color such as '#8B4513'.
        width: Brush thickness in pixels.

    Returns:
        A JSON-serializable dictionary describing success or validation errors.
    """
    tool = "draw_brush_stroke"
    try:
        parsed_points = _parse_points(points, min_points=2)
        if isinstance(parsed_points, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=parsed_points,
            )

        rgb = _parse_hex_color(color)
        if isinstance(rgb, str):
            return _result(
                success=False, tool=tool, message="Invalid arguments.", error=rgb
            )

        line_width = _validate_width(width)
        if isinstance(line_width, str):
            return _result(
                success=False,
                tool=tool,
                message="Invalid arguments.",
                error=line_width,
            )

        draw = ImageDraw.Draw(_ensure_canvas())
        draw.line(parsed_points, fill=rgb, width=line_width, joint="curve")

        # Round caps make short strokes look more brush-like.
        radius = max(line_width // 2, 1)
        for x, y in parsed_points:
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=rgb,
                outline=rgb,
            )

        return _result(
            success=True,
            tool=tool,
            message="Brush stroke drawn.",
            details={
                "points": [list(point) for point in parsed_points],
                "color": color,
                "width": line_width,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _result(
            success=False,
            tool=tool,
            message="Failed to draw brush stroke.",
            error=str(exc),
        )
