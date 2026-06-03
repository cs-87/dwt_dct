import numpy as np
import cv2
from utils import log_time, get_a_square_region_around_key_point
from watermark_options import WIDTH, HEIGHT, SQUARE_SIZE
from watermark_options import INPUT, OUTPUT


@log_time
def extract_key_points(y_frame: np.ndarray, method="sift"):
    """
    Detect keypoints and compute descriptors from a YUV frame using SIFT or SURF.

    Parameters
    ----------
    y : np.ndarray
        Y component of raw frames as numpy array (2D).
    width : int
        Frame width.
    height : int
        Frame height.
    format : str
        YUV pixel format. Currently supports 'yuv420p' or 'gray'.
    method : str
        'sift' or 'surf'.

    Returns
    -------
    keypoints : list[tuple]
        (x, y, size, angle, response)
    descriptors : np.ndarray
        Float32 descriptor matrix of shape (N, D)
    """

    if method.lower() == "akaze":
        detector = cv2.AKAZE_create()
    elif method.lower() == "sift":
        detector = cv2.SIFT_create()
    elif method.lower() == "orb":
        detector = cv2.ORB_create()
    elif method.lower() == "brisk":
        detector = cv2.BRISK_create()
    else:
        raise ValueError("method must be 'sift' or 'surf'")

    return detector.detectAndCompute(y_frame, None)


@log_time
def filtering_scale_points(keypoints, desc, d=10):
    """
    Filter keypoints based on scale and ensure non-overlapping square regions.

    Args:
        keypoints: List of cv2.KeyPoint objects
        desc: Descriptors corresponding to keypoints
        d: Half-size parameter for square region (square size = 2*d*scale)

    Returns:
        Tuple of (filtered_keypoints, filtered_descriptors)
    """
    # First filter by scale (assuming SCALE_LL and SCALE_UL are defined)
    scale_filtered = [
        (kp, des) for kp, des in zip(keypoints, desc)
    ]

    if not scale_filtered:
        return [], np.array([])

    # Convert to list for easier manipulation
    candidates = list(scale_filtered)

    final_keypoints = []

    # Sort by square region size (2*d*scale) in descending order
    # This ensures we keep larger regions when there's overlap
    candidates.sort(key=lambda x: x[0].size, reverse=True)

    for i, (kp_i, desc_i) in enumerate(candidates):
        keep_keypoint = True
        square_size_i = SQUARE_SIZE

        # Check against all previously selected keypoints
        for kp_j, desc_j in final_keypoints:
            square_size_j = SQUARE_SIZE

            if squares_overlap(kp_i, square_size_i, kp_j, square_size_j):
                keep_keypoint = False
                break

        if keep_keypoint:
            final_keypoints.append((kp_i, desc_i))

    if not final_keypoints:
        return [], np.array([])

    kp_filtered, desc_filtered = zip(*final_keypoints)
    return list(kp_filtered), np.array(desc_filtered)


def squares_overlap(kp1, size1, kp2, size2):
    """
    Check if two square regions overlap.

    Args:
        kp1, kp2: KeyPoint objects with .pt attribute (x, y coordinates)
        size1, size2: Side lengths of the square regions

    Returns:
        Boolean indicating if squares overlap
    """
    x1, y1 = kp1.pt
    x2, y2 = kp2.pt

    # Calculate half-sizes
    half_size1 = size1 / 2.0
    half_size2 = size2 / 2.0

    # Calculate square boundaries
    left1, right1 = x1 - half_size1, x1 + half_size1
    top1, bottom1 = y1 - half_size1, y1 + half_size1

    left2, right2 = x2 - half_size2, x2 + half_size2
    top2, bottom2 = y2 - half_size2, y2 + half_size2

    # Check for overlap
    # Squares don't overlap if one is completely to the left, right, above, or below the other
    no_overlap = (
        right1 <= left2 or right2 <= left1 or bottom1 <= top2 or bottom2 <= top1
    )

    return not no_overlap


def invert_affine(A):
    """
    Invert a 2×3 affine matrix where translation = 0.
    """
    R = A[:, :2]           # 2×2
    T = A[:, 2]            # always zero here

    R_inv = np.linalg.inv(R)
    T_inv = -R_inv @ T     # always stays zero

    A_inv = np.zeros_like(A)
    A_inv[:, :2] = R_inv
    A_inv[:, 2] = T_inv
    return A_inv


def rst_from_keypoints(kp, kp2):
    """
    Compute 2×2 rotation-scale matrix (no translation).
    """
    s1, s2 = kp.size, kp2.size
    a1 = np.deg2rad(kp.angle)
    a2 = np.deg2rad(kp2.angle)

    scale = s2 / s1
    rot = a2 - a1

    RS = scale * np.array([
        [np.cos(rot), -np.sin(rot)],
        [np.sin(rot),  np.cos(rot)]
    ], dtype=np.float32)

    return RS


def print_affine_analysis(A):
    a, b, tx = A[0]
    c, d, ty = A[1]

    scale = np.sqrt(a*a + c*c)
    rot = np.degrees(np.arctan2(c, a))

    print("\nAffine matrix:")
    print(A)
    print("RST decomposition:")
    print(f"  Scale      : {scale:.4f}")
    print(f"  Rotation   : {rot:.2f} degrees")
    print(f"  Translation: ({tx:.2f}, {ty:.2f})")


def extract_corrected_patch(img, kp, kp2, patch_size=128, patch=None):
    """
    Correct patch orientation and scale using RS only.
    `patch` is the cropped region around kp2.
    """

    # RS forward transform
    RS = rst_from_keypoints(kp, kp2)

    # Construct 2×3 with zero translation
    A = np.hstack([RS, np.zeros((2, 1), dtype=np.float32)])
    # print_affine_analysis(A)

    # Invert it
    A_inv = invert_affine(A)
    # print_affine_analysis(A_inv)

    # Warp
    dst = cv2.warpAffine(
        patch,
        A_inv,
        (patch_size, patch_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )

    return dst


if __name__ == "__main__":
    og = cv2.imread(INPUT, cv2.IMREAD_GRAYSCALE)
    wmk = cv2.imread("watermarked_360.jpg", cv2.IMREAD_GRAYSCALE)

    kps, desc = extract_key_points(og, WIDTH, HEIGHT)
    kps2, desc2 = extract_key_points(wmk, WIDTH, HEIGHT)

    kps, desc = filtering_scale_points(kps, desc)
    # kps2, desc2 = filtering_scale_points(kps2, desc2)

    # Match using brute-force matcher with ratio test
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(desc, desc2, k=2)
    # Apply Lowe's ratio test

    mathced_keypoints = []
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            mathced_keypoints.append(
                {
                    "original": kps[m.queryIdx],
                    "watermark": kps2[m.trainIdx],
                }
            )
            good.append([m])

    print("og kps:", len(kps), "matching kps:", len(mathced_keypoints))

    kp = mathced_keypoints[0]["original"]
    kp2 = mathced_keypoints[0]["watermark"]

    y_frame_wmk = wmk.copy()
    # Extract patch
    patch, y1, y2, x1, x2 = get_a_square_region_around_key_point(
        y_frame_wmk, kp2, og_kp=kp)

    corrected_patch = extract_corrected_patch(wmk, kp, kp2, SQUARE_SIZE, patch)
    print(corrected_patch.shape)

    _, y1, y2, x1, x2 = get_a_square_region_around_key_point(
        y_frame_wmk, kp2)

    if corrected_patch.shape == (SQUARE_SIZE, SQUARE_SIZE):
        # Embed watermark into the patch
        # print("Embedding watermark")

        # Replace the region in the original frame
        y_frame_wmk[y1:y2, x1:x2] = corrected_patch

    cv2.imwrite("patch.png", patch)
    cv2.imwrite("corrected_patch.png", corrected_patch)

    # cv.drawMatchesKnn expects list of lists as matches.
    img3 = cv2.drawMatchesKnn(
        og, kps, y_frame_wmk, kps2, good[:1], None, flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
    cv2.imwrite("matched_og.png", img3)

    kps3, desc3 = extract_key_points(wmk, WIDTH, HEIGHT)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(desc, desc3, k=2)
    # Apply Lowe's ratio test

    mathced_keypoints = []
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            mathced_keypoints.append(
                {
                    "original": kps[m.queryIdx],
                    "watermark": kps3[m.trainIdx],
                }
            )
            good.append([m])

    kp3 = mathced_keypoints[0]["watermark"]

    img4 = cv2.drawMatchesKnn(
        og, kps, img3, kps3, good[:1], None, flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
    cv2.imwrite("matched_resized.png", img3)

    print(kp3.size)


def get_matched_keypoints(kps, kps2, des, des2):
    # Match using brute-force matcher with ratio test
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des, des2, k=2)
    # Apply Lowe's ratio test

    mathced_keypoints = []

    for pair in matches:
        if len(pair) < 2:
            continue  # skip bad or insufficient matches

        m, n = pair

        if m.distance < 0.75 * n.distance:
            mathced_keypoints.append(
                {
                    "original": kps[m.queryIdx],
                    "watermark": kps2[m.trainIdx],
                }
            )

    kps = []
    kps2 = []
    for matches in mathced_keypoints:
        kps.append(matches["original"])
        kps2.append(matches["watermark"])

    return kps, kps2
