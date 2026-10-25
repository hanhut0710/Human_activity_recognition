import numpy as np


def check_keypoint_confidence(
    keypoints: np.ndarray,
    confidence_threshold: float = 0.3,
    min_valid_ratio: float = 0.6,
) -> bool:
    """
    Check whether enough keypoints have acceptable confidence.

    Expected input:
        keypoints: (N, 3)
                   [x, y, confidence]
    """

    if keypoints is None:
        return False

    if keypoints.ndim != 2:
        return False

    if keypoints.shape[1] < 3:
        return False

    confidence = keypoints[:, 2]

    valid_ratio = np.mean(
        confidence >= confidence_threshold
    )

    return valid_ratio >= min_valid_ratio

def check_visibility(
    keypoints: np.ndarray,
    visibility_threshold: float = 0.5,
    min_valid_ratio: float = 0.6
    ,
) -> bool:
    """
    Check MediaPipe landmark visibility.

    Expected input:
        keypoints: (33, 4)
                   [x, y, z, visibility]
    """

    if keypoints is None:
        return False

    if keypoints.ndim != 2:
        return False

    if keypoints.shape[1] < 4:
        return False

    visibility = keypoints[:, 3]

    valid_ratio = np.mean(
        visibility >= visibility_threshold
    )

    return valid_ratio >= min_valid_ratio