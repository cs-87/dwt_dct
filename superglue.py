from functools import partial
import multiprocessing as mp
import cv2
import torch
import numpy as np

from models.matching import Matching
from models.utils import frame2tensor

from watermark_options import SQUARE_SIZE


def init_matcher(device=None):

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("Using device:", device)

    matching = Matching({
        'superpoint': {
            'nms_radius': 4,
            'keypoint_threshold': 0.005,
            'max_keypoints': 1024
        },
        'superglue': {
            'weights': 'indoor',
            'sinkhorn_iterations': 20,
            'match_threshold': 0.2,
        }
    }).eval().to(device)

    return matching


# =========================================================
# 🔍 FEATURE MATCHING
# =========================================================
def compute_homography(matching, img0, img1, device=None):

    if device is None:
        device = (
            'cuda'
            if torch.cuda.is_available()
            else 'cpu'
        )

    inp0 = frame2tensor(img0, device)
    inp1 = frame2tensor(img1, device)

    pred = matching({'image0': inp0, 'image1': inp1})

    kpts0 = pred['keypoints0'][0].cpu().numpy()
    kpts1 = pred['keypoints1'][0].cpu().numpy()
    matches = pred['matches0'][0].cpu().numpy()

    valid = matches > -1
    mkpts0 = kpts0[valid]
    mkpts1 = kpts1[matches[valid]]

    print("Computing homography")
    if len(mkpts0) < 10:
        return None

    H, mask = cv2.findHomography(mkpts0, mkpts1, cv2.RANSAC, 5.0)

    if not validate_homography(
        H,
        mkpts0,
        mkpts1,
        mask
    ):
        raise RuntimeError(
            "Invalid homography (false positive)"
        )

    return H


def validate_homography(H, mkpts0, mkpts1, mask,
                        max_error=5, min_inliers=20):
    if H is None:
        return False

    mkpts0_h = cv2.convertPointsToHomogeneous(mkpts0)[:, 0, :]
    proj = (H @ mkpts0_h.T).T
    proj = proj[:, :2] / proj[:, 2:]

    errors = np.linalg.norm(proj - mkpts1, axis=1)
    inliers = mask.ravel() == 1

    if np.sum(inliers) < min_inliers:
        return False

    mean_error = np.mean(errors[inliers])

    return mean_error < max_error


# =========================================================
# 🧱 PATCH PROJECTION
# =========================================================
def get_patch_corners(x, y, patch_size):
    half = patch_size // 2

    return np.array([
        [x - half, y - half],
        [x + half, y - half],
        [x + half, y + half],
        [x - half, y + half]
    ], dtype=np.float32)


def project_patch_corners(corners, H):
    return cv2.perspectiveTransform(
        corners[None, :, :], H
    )[0]


# =========================================================
# 🧲 PATCH EXTRACTION
# =========================================================
def extract_patch(img, projected_corners, patch_size):
    dst_corners = np.array([
        [0, 0],
        [patch_size, 0],
        [patch_size, patch_size],
        [0, patch_size]
    ], dtype=np.float32)

    H_patch = cv2.getPerspectiveTransform(
        projected_corners.astype(np.float32),
        dst_corners
    )

    patch = cv2.warpPerspective(
        img,
        H_patch,
        (patch_size, patch_size)
    )

    return patch


def extract_single_patch_from_leaked(
    img0,
    img1,
    point: cv2.KeyPoint,
    patch_size=SQUARE_SIZE,
    device=None,
    homography=None,
    matching=None,
):
    """
    Extract corresponding patches for a single keypoint.

    Returns:
        orig_patch
        leaked_patch
        projected_corners
        homography
    """

    if device is None:
        device = (
            'cuda'
            if torch.cuda.is_available()
            else 'cpu'
        )

    if matching is None:
        matching = init_matcher(device)

    if homography is None:

        homography = compute_homography(
            matching=matching,
            img0=img0,
            img1=img1,
            device=device
        )

    x, y = point.pt  # (x=column, y=row)
    x, y = int(round(x)), int(round(y))

    half = patch_size // 2

    # -------------------------------------------------
    # ORIGINAL PATCH
    # -------------------------------------------------

    if (
        x - half < 0 or
        y - half < 0 or
        x + half >= img0.shape[1] or
        y + half >= img0.shape[0]
    ):
        return None, None, None, homography

    orig_patch = img0[
        y - half: y + half,
        x - half: x + half
    ]

    # -------------------------------------------------
    # PROJECT PATCH
    # -------------------------------------------------

    patch_corners = get_patch_corners(
        x,
        y,
        patch_size
    )

    projected_corners = project_patch_corners(
        patch_corners,
        homography
    )

    center_x, center_y = projected_corners.mean(axis=0)
    center_x, center_y = int(round(center_x)), int(round(center_y))

    leaked_patch = extract_patch(
        img1,
        projected_corners,
        patch_size
    )

    return leaked_patch
