"""
Envelope shape extraction module.
Simplifies the subject silhouette into a geometric envelope.
"""

import cv2
import numpy as np


def extract_contour(mask: np.ndarray) -> np.ndarray:
    """
    Extract the outer contour from a binary mask.

    Args:
        mask: Binary mask (0 or 255)

    Returns:
        Contour points as numpy array of shape (N, 2)
    """
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError("No contours found in mask")

    # Get the largest contour (main subject)
    largest = max(contours, key=cv2.contourArea)

    # Reshape from (N, 1, 2) to (N, 2)
    return largest.reshape(-1, 2)


def simplify_to_envelope(
    contour: np.ndarray,
    num_points: int = 12,
) -> np.ndarray:
    """
    Simplify a contour to a geometric envelope with straight lines.

    Uses binary search to find the right epsilon for the target point count.

    Args:
        contour: Original contour points (N, 2)
        num_points: Target number of points in envelope (approximate)

    Returns:
        Simplified envelope points as numpy array (M, 2)
    """
    perimeter = cv2.arcLength(contour.reshape(-1, 1, 2), closed=True)

    # Binary search for the right epsilon
    eps_low = 0.0001
    eps_high = 0.1
    best_envelope = None
    best_diff = float('inf')

    for _ in range(20):  # Max iterations
        eps_mid = (eps_low + eps_high) / 2
        epsilon = eps_mid * perimeter

        simplified = cv2.approxPolyDP(
            contour.reshape(-1, 1, 2),
            epsilon,
            closed=True
        )
        envelope = simplified.reshape(-1, 2)
        point_count = len(envelope)

        diff = abs(point_count - num_points)
        if diff < best_diff:
            best_diff = diff
            best_envelope = envelope

        if point_count > num_points:
            eps_low = eps_mid  # Need more simplification
        elif point_count < num_points:
            eps_high = eps_mid  # Need less simplification
        else:
            break  # Perfect match

    return best_envelope


def get_envelope_from_mask(
    mask: np.ndarray,
    num_points: int = 12,
) -> np.ndarray:
    """
    Extract and simplify envelope from a binary mask in one step.

    Args:
        mask: Binary mask (0 or 255)
        num_points: Target number of envelope points

    Returns:
        Envelope points as numpy array (M, 2)
    """
    contour = extract_contour(mask)
    envelope = simplify_to_envelope(contour, num_points)
    return envelope


def compute_plumb_line(envelope: np.ndarray, image_height: int) -> tuple[int, int, int]:
    """
    Compute a vertical plumb line through the center of mass.

    Args:
        envelope: Envelope points
        image_height: Height of the image

    Returns:
        tuple: (x_position, y_top, y_bottom)
    """
    # Center of mass
    center_x = int(np.mean(envelope[:, 0]))

    # Extend from top to bottom of envelope bounds
    y_min = int(np.min(envelope[:, 1]))
    y_max = int(np.max(envelope[:, 1]))

    # Add some padding
    padding = int((y_max - y_min) * 0.05)
    y_top = max(0, y_min - padding)
    y_bottom = min(image_height, y_max + padding)

    return center_x, y_top, y_bottom
