"""
Charcoal stroke renderer.
Creates hand-drawn looking marks on a digital canvas.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import random
import math


class CharcoalRenderer:
    """Renders charcoal-like strokes on a canvas."""

    def __init__(
        self,
        width: int,
        height: int,
        paper_color: tuple = (252, 250, 245),  # Warm white paper
        charcoal_color: tuple = (35, 32, 28),   # Dark charcoal
    ):
        self.width = width
        self.height = height
        self.paper_color = paper_color
        self.charcoal_color = charcoal_color

        # Create canvas with paper texture
        self.canvas = Image.new('RGB', (width, height), paper_color)
        self._add_paper_texture()

        # Stroke layer (with alpha for blending)
        self.stroke_layer = Image.new('RGBA', (width, height), (0, 0, 0, 0))

    def _add_paper_texture(self, intensity: float = 0.03):
        """Add subtle paper grain texture."""
        pixels = np.array(self.canvas, dtype=np.float32)
        noise = np.random.normal(0, intensity * 255, pixels.shape)
        pixels = np.clip(pixels + noise, 0, 255).astype(np.uint8)
        self.canvas = Image.fromarray(pixels)

    def _interpolate_points(
        self,
        p1: tuple,
        p2: tuple,
        spacing: float = 2.0
    ) -> list[tuple]:
        """Generate points along a line between p1 and p2."""
        x1, y1 = p1
        x2, y2 = p2
        distance = math.hypot(x2 - x1, y2 - y1)

        if distance < spacing:
            return [p1, p2]

        num_points = int(distance / spacing)
        points = []

        for i in range(num_points + 1):
            t = i / num_points
            x = x1 + (x2 - x1) * t
            y = y1 + (y2 - y1) * t
            points.append((x, y))

        return points

    def draw_stroke(
        self,
        start: tuple,
        end: tuple,
        width: float = 3.0,
        opacity: float = 0.7,
        wobble: float = 1.0,
    ):
        """
        Draw a single charcoal stroke from start to end.

        Args:
            start: (x, y) starting point
            end: (x, y) ending point
            width: Base stroke width
            opacity: Stroke opacity (0-1)
            wobble: Amount of hand-drawn wobble
        """
        draw = ImageDraw.Draw(self.stroke_layer, 'RGBA')

        # Get points along the stroke
        points = self._interpolate_points(start, end, spacing=1.5)

        # Draw multiple bristles for charcoal texture
        num_bristles = max(3, int(width))

        for point in points:
            x, y = point

            # Add hand wobble
            x += random.gauss(0, wobble * 0.5)
            y += random.gauss(0, wobble * 0.5)

            # Draw bristles
            for _ in range(num_bristles):
                # Offset each bristle
                bx = x + random.gauss(0, width * 0.3)
                by = y + random.gauss(0, width * 0.3)

                # Vary opacity per bristle for texture
                bristle_opacity = int(opacity * 255 * random.uniform(0.3, 1.0))
                color = (*self.charcoal_color, bristle_opacity)

                # Draw small ellipse for each bristle mark
                size = random.uniform(0.5, 1.5)
                draw.ellipse(
                    [bx - size, by - size, bx + size, by + size],
                    fill=color
                )

    def draw_envelope(
        self,
        points: np.ndarray,
        stroke_width: float = 4.0,
        opacity: float = 0.8
    ):
        """
        Draw an envelope shape as connected strokes.

        Args:
            points: Array of (x, y) points forming the envelope
            stroke_width: Width of envelope strokes
            opacity: Stroke opacity
        """
        num_points = len(points)

        for i in range(num_points):
            start = tuple(points[i])
            end = tuple(points[(i + 1) % num_points])

            self.draw_stroke(
                start, end,
                width=stroke_width,
                opacity=opacity,
                wobble=1.5
            )

    def draw_plumb_line(
        self,
        x: int,
        y_top: int,
        y_bottom: int,
        opacity: float = 0.3
    ):
        """Draw a light vertical plumb line."""
        # Draw dashed line effect
        dash_length = 15
        gap_length = 10
        y = y_top

        while y < y_bottom:
            y_end = min(y + dash_length, y_bottom)
            self.draw_stroke(
                (x, y),
                (x, y_end),
                width=1.5,
                opacity=opacity,
                wobble=0.5
            )
            y = y_end + gap_length

    def draw_construction_mark(
        self,
        center: tuple,
        size: float = 8.0,
        opacity: float = 0.5
    ):
        """Draw a small cross mark for construction points."""
        x, y = center
        half = size / 2

        # Horizontal tick
        self.draw_stroke(
            (x - half, y), (x + half, y),
            width=1.5, opacity=opacity, wobble=0.3
        )
        # Vertical tick
        self.draw_stroke(
            (x, y - half), (x, y + half),
            width=1.5, opacity=opacity, wobble=0.3
        )

    def composite(self) -> Image.Image:
        """Merge stroke layer onto canvas and return final image."""
        # Apply slight blur to soften strokes
        blurred_strokes = self.stroke_layer.filter(ImageFilter.GaussianBlur(0.5))

        # Composite onto canvas
        result = self.canvas.copy()
        result.paste(blurred_strokes, (0, 0), blurred_strokes)

        return result

    def save(self, path: str):
        """Save the composited canvas to a file."""
        result = self.composite()
        result.save(path)

    def get_canvas(self) -> Image.Image:
        """Return the current composited canvas."""
        return self.composite()
