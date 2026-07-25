"""
Copy-move forgery detection: catches a common ID fraud pattern -- duplicating part
of the document onto itself (e.g. copying a digit from elsewhere on the card to
alter a document number, or duplicating a photo region to cover a watermark).

Approach: ORB keypoint matching within a single image. Genuine documents rarely
have two visually-near-identical, spatially-separated regions; a high count of
strong self-matches (excluding trivially adjacent/textured regions) is a signal.
This is a classic, well-established forensics technique -- not novel, but it's
exactly the kind of "boring, reliable, explainable" signal a fraud pipeline wants
alongside a model-based one.
"""
import cv2
import numpy as np


def copy_move_score(image_path: str, min_matches: int = 15,
                     distance_threshold: int = 40) -> dict:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_path)

    orb = cv2.ORB_create(nfeatures=2000)
    keypoints, descriptors = orb.detectAndCompute(img, None)
    if descriptors is None or len(keypoints) < 20:
        return {"score": 0.0, "match_count": 0}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(descriptors, descriptors, k=2)

    suspicious = 0
    for m, n in matches:
        if m.queryIdx == m.trainIdx:
            continue  # a point matching itself -- discard
        pt1 = np.array(keypoints[m.queryIdx].pt)
        pt2 = np.array(keypoints[m.trainIdx].pt)
        spatial_dist = np.linalg.norm(pt1 - pt2)

        # a strong descriptor match (m much better than second-best n) at a large
        # spatial distance is the copy-move signature
        if m.distance < 0.7 * n.distance and spatial_dist > distance_threshold:
            suspicious += 1

    score = min(1.0, suspicious / max(min_matches, 1) / 3.0)
    return {"score": round(score, 3), "match_count": suspicious}
