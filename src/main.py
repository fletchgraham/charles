"""
Charles - Bargue Drawing Tutorial Generator
Main pipeline for generating envelope drawings from reference images.
"""

import argparse
from pathlib import Path

from PIL import Image

from segmentation import segment_subject
from envelope import get_envelope_from_mask, compute_plumb_line
from renderer import CharcoalRenderer


def generate_envelope_drawing(
    input_path: str,
    output_path: str,
    num_points: int = 12,
    show_plumb: bool = True,
    show_construction: bool = True,
) -> dict:
    """
    Generate an envelope drawing from a reference image.

    Args:
        input_path: Path to input reference image
        output_path: Path to save the output drawing
        num_points: Target number of envelope points
        show_plumb: Whether to draw plumb line
        show_construction: Whether to show construction marks at vertices

    Returns:
        dict with generation metadata
    """
    print(f"Loading image: {input_path}")
    image = Image.open(input_path).convert('RGB')

    # Step 1: Segment the subject
    print("Segmenting subject...")
    subject, mask = segment_subject(image)

    # Step 2: Extract envelope
    print(f"Extracting envelope (target {num_points} points)...")
    envelope = get_envelope_from_mask(mask, num_points=num_points)
    print(f"  -> Got {len(envelope)} points")

    # Step 3: Create renderer and draw
    print("Rendering envelope drawing...")
    renderer = CharcoalRenderer(image.width, image.height)

    # Draw plumb line first (lightest element)
    if show_plumb:
        plumb_x, plumb_top, plumb_bottom = compute_plumb_line(envelope, image.height)
        renderer.draw_plumb_line(plumb_x, plumb_top, plumb_bottom, opacity=0.25)

    # Draw construction marks at envelope vertices
    if show_construction:
        for point in envelope:
            renderer.draw_construction_mark(tuple(point), size=10, opacity=0.4)

    # Draw the envelope shape
    renderer.draw_envelope(envelope, stroke_width=4.0, opacity=0.85)

    # Save output
    print(f"Saving to: {output_path}")
    renderer.save(output_path)

    return {
        "input": input_path,
        "output": output_path,
        "envelope_points": len(envelope),
        "image_size": (image.width, image.height),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Charles - Generate Bargue-style envelope drawings"
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to input reference image"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output path (default: output/<input_name>_envelope.png)"
    )
    parser.add_argument(
        "-p", "--points",
        type=int,
        default=12,
        help="Target number of envelope points (default: 12)"
    )
    parser.add_argument(
        "--no-plumb",
        action="store_true",
        help="Don't draw plumb line"
    )
    parser.add_argument(
        "--no-construction",
        action="store_true",
        help="Don't draw construction marks"
    )

    args = parser.parse_args()

    # Determine output path
    if args.output:
        output_path = args.output
    else:
        input_path = Path(args.input)
        output_dir = Path(__file__).parent.parent / "output"
        output_dir.mkdir(exist_ok=True)
        output_path = str(output_dir / f"{input_path.stem}_envelope.png")

    result = generate_envelope_drawing(
        input_path=args.input,
        output_path=output_path,
        num_points=args.points,
        show_plumb=not args.no_plumb,
        show_construction=not args.no_construction,
    )

    print("\nDone!")
    print(f"  Envelope points: {result['envelope_points']}")
    print(f"  Image size: {result['image_size']}")


if __name__ == "__main__":
    main()
