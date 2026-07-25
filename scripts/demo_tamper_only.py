"""
Zero-setup demo: runs both tamper-detection signals on any image, no GPU, no
trained model, no dataset needed. This is the fastest thing to record a demo
video / GIF of for a resume link.

Usage:
    python scripts/demo_tamper_only.py path/to/image.jpg
"""
import sys

sys.path.insert(0, ".")

from src.tamper.ela import ela_anomaly_score
from src.tamper.copy_move import copy_move_score


def main():
    if len(sys.argv) != 2:
        print("Usage: python scripts/demo_tamper_only.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    ela = ela_anomaly_score(image_path)
    cm = copy_move_score(image_path)

    print(f"Image: {image_path}")
    print(f"  ELA anomaly score:       {ela['score']:.3f}  (bbox: {ela['bbox']})")
    print(f"  Copy-move score:         {cm['score']:.3f}  (suspicious matches: {cm['match_count']})")
    print(f"  Combined tamper signal:  {max(ela['score'], cm['score']):.3f}")


if __name__ == "__main__":
    main()
