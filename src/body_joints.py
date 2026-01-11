"""
Body Joint Detection Module
Detects key body parts/joints in reference images using MediaPipe Pose.
Outputs annotated images with circles and labels at each detected joint.
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

try:
    import mediapipe as mp
except ImportError:
    raise ImportError("MediaPipe is required. Install with: pip install mediapipe")


# MediaPipe Pose landmark indices for key body parts
# Full list: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
JOINT_LABELS = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}

# Key joints to highlight (subset of all landmarks for cleaner visualization)
KEY_JOINTS = {
    0: "Head",
    11: "L.Shoulder",
    12: "R.Shoulder",
    13: "L.Elbow",
    14: "R.Elbow",
    15: "L.Wrist",
    16: "R.Wrist",
    23: "L.Hip",
    24: "R.Hip",
    25: "L.Knee",
    26: "R.Knee",
    27: "L.Ankle",
    28: "R.Ankle",
}

# Skeleton connections for drawing limbs
SKELETON_CONNECTIONS = [
    # Torso
    (11, 12),  # shoulders
    (11, 23),  # left shoulder to hip
    (12, 24),  # right shoulder to hip
    (23, 24),  # hips
    # Left arm
    (11, 13),  # shoulder to elbow
    (13, 15),  # elbow to wrist
    # Right arm
    (12, 14),  # shoulder to elbow
    (14, 16),  # elbow to wrist
    # Left leg
    (23, 25),  # hip to knee
    (25, 27),  # knee to ankle
    # Right leg
    (24, 26),  # hip to knee
    (26, 28),  # knee to ankle
    # Head
    (0, 11),   # nose to left shoulder (approximate head connection)
    (0, 12),   # nose to right shoulder
]


class BodyJointDetector:
    """Detects body joints using MediaPipe Pose."""

    def __init__(self, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """
        Initialize the detector.

        Args:
            min_detection_confidence: Minimum confidence for pose detection
            min_tracking_confidence: Minimum confidence for landmark tracking
        """
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,  # 0, 1, or 2 - higher = more accurate but slower
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, image: np.ndarray) -> dict:
        """
        Detect body joints in an image.

        Args:
            image: BGR image as numpy array

        Returns:
            dict with 'landmarks' (list of detected joints) and 'success' flag
        """
        # Convert BGR to RGB for MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process the image
        results = self.pose.process(image_rgb)

        if not results.pose_landmarks:
            return {"success": False, "landmarks": [], "message": "No pose detected"}

        h, w = image.shape[:2]
        landmarks = []

        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            # Convert normalized coordinates to pixel coordinates
            x = int(landmark.x * w)
            y = int(landmark.y * h)

            # Get visibility/confidence
            visibility = landmark.visibility

            landmarks.append({
                "index": idx,
                "name": JOINT_LABELS.get(idx, f"landmark_{idx}"),
                "display_name": KEY_JOINTS.get(idx),
                "x": x,
                "y": y,
                "visibility": visibility,
                "is_key_joint": idx in KEY_JOINTS,
            })

        return {
            "success": True,
            "landmarks": landmarks,
            "image_size": (w, h),
        }

    def close(self):
        """Release resources."""
        self.pose.close()


def draw_joints_on_image(
    image: np.ndarray,
    landmarks: list,
    draw_skeleton: bool = True,
    draw_all_joints: bool = False,
    circle_radius: int = 8,
    label_offset: int = 15,
) -> np.ndarray:
    """
    Draw detected joints on an image with circles and labels.

    Args:
        image: BGR image as numpy array
        landmarks: List of landmark dicts from detect()
        draw_skeleton: Whether to draw lines connecting joints
        draw_all_joints: If False, only draw KEY_JOINTS; if True, draw all 33
        circle_radius: Radius of joint circles
        label_offset: Offset for label text from joint center

    Returns:
        Annotated image as numpy array
    """
    # Create a copy to draw on
    output = image.copy()
    h, w = image.shape[:2]

    # Create landmark lookup for skeleton drawing
    landmark_lookup = {lm["index"]: lm for lm in landmarks}

    # Draw skeleton connections first (so joints are on top)
    if draw_skeleton:
        for start_idx, end_idx in SKELETON_CONNECTIONS:
            if start_idx in landmark_lookup and end_idx in landmark_lookup:
                start = landmark_lookup[start_idx]
                end = landmark_lookup[end_idx]

                # Only draw if both joints are reasonably visible
                if start["visibility"] > 0.3 and end["visibility"] > 0.3:
                    cv2.line(
                        output,
                        (start["x"], start["y"]),
                        (end["x"], end["y"]),
                        color=(100, 100, 100),  # Gray
                        thickness=2,
                        lineType=cv2.LINE_AA,
                    )

    # Draw joints
    for lm in landmarks:
        # Skip if not visible enough
        if lm["visibility"] < 0.3:
            continue

        # Skip non-key joints unless draw_all_joints is True
        if not draw_all_joints and not lm["is_key_joint"]:
            continue

        x, y = lm["x"], lm["y"]

        # Choose color based on visibility
        if lm["visibility"] > 0.7:
            color = (0, 200, 0)  # Green - high confidence
        elif lm["visibility"] > 0.5:
            color = (0, 200, 200)  # Yellow - medium confidence
        else:
            color = (0, 100, 200)  # Orange - low confidence

        # Draw filled circle
        cv2.circle(output, (x, y), circle_radius, color, -1, lineType=cv2.LINE_AA)
        # Draw circle outline
        cv2.circle(output, (x, y), circle_radius, (0, 0, 0), 2, lineType=cv2.LINE_AA)

        # Draw label
        label = lm["display_name"] if lm["display_name"] else lm["name"]

        # Position label to avoid going off-screen
        label_x = x + label_offset
        label_y = y - label_offset

        # Adjust if too close to edges
        if label_x + 100 > w:
            label_x = x - label_offset - 80
        if label_y < 20:
            label_y = y + label_offset + 10

        # Draw label background for readability
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            output,
            (label_x - 2, label_y - text_h - 2),
            (label_x + text_w + 2, label_y + 2),
            (255, 255, 255),
            -1,
        )

        # Draw label text
        cv2.putText(
            output,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return output


def detect_and_annotate(
    input_path: str,
    output_path: str = None,
    draw_skeleton: bool = True,
    draw_all_joints: bool = False,
) -> dict:
    """
    Detect body joints in an image and save annotated version.

    Args:
        input_path: Path to input image
        output_path: Path for output image (default: input_joints.png)
        draw_skeleton: Whether to draw skeleton lines
        draw_all_joints: Whether to draw all 33 joints or just key ones

    Returns:
        dict with detection results and output path
    """
    input_path = Path(input_path)

    if output_path is None:
        output_dir = input_path.parent.parent / "output"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / f"{input_path.stem}_joints.png"
    else:
        output_path = Path(output_path)

    print(f"Loading image: {input_path}")
    image = cv2.imread(str(input_path))

    if image is None:
        raise ValueError(f"Could not load image: {input_path}")

    print(f"Image size: {image.shape[1]}x{image.shape[0]}")

    # Detect joints
    print("Detecting body joints...")
    detector = BodyJointDetector()
    results = detector.detect(image)
    detector.close()

    if not results["success"]:
        print(f"Warning: {results['message']}")
        return {
            "success": False,
            "message": results["message"],
            "input_path": str(input_path),
        }

    # Count detected key joints
    key_joints_detected = [
        lm for lm in results["landmarks"]
        if lm["is_key_joint"] and lm["visibility"] > 0.3
    ]
    print(f"Detected {len(key_joints_detected)} key joints out of {len(KEY_JOINTS)}")

    # Draw annotations
    print("Drawing annotations...")
    annotated = draw_joints_on_image(
        image,
        results["landmarks"],
        draw_skeleton=draw_skeleton,
        draw_all_joints=draw_all_joints,
    )

    # Save output
    print(f"Saving to: {output_path}")
    cv2.imwrite(str(output_path), annotated)

    return {
        "success": True,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "image_size": results["image_size"],
        "joints_detected": len(key_joints_detected),
        "total_landmarks": len(results["landmarks"]),
        "landmarks": results["landmarks"],
    }


def main():
    """CLI entry point for body joint detection."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Detect and annotate body joints in an image"
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to input image"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Output path (default: output/<input_name>_joints.png)"
    )
    parser.add_argument(
        "--no-skeleton",
        action="store_true",
        help="Don't draw skeleton lines between joints"
    )
    parser.add_argument(
        "--all-joints",
        action="store_true",
        help="Draw all 33 MediaPipe landmarks (not just key joints)"
    )

    args = parser.parse_args()

    result = detect_and_annotate(
        input_path=args.input,
        output_path=args.output,
        draw_skeleton=not args.no_skeleton,
        draw_all_joints=args.all_joints,
    )

    if result["success"]:
        print("\nDone!")
        print(f"  Key joints detected: {result['joints_detected']}/{len(KEY_JOINTS)}")
        print(f"  Output saved to: {result['output_path']}")

        # Print detected joints
        print("\nDetected key joints:")
        for lm in result["landmarks"]:
            if lm["is_key_joint"] and lm["visibility"] > 0.3:
                print(f"  - {lm['display_name']}: ({lm['x']}, {lm['y']}) "
                      f"confidence: {lm['visibility']:.2f}")
    else:
        print(f"\nFailed: {result['message']}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
