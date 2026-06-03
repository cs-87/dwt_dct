import pickle

import cv2
from tqdm import tqdm

import dwt_dct as dwtdct
from watermark_options import METADATA_PATH, INPUT, LEAKED
from watermark_options import SUPERGLUE_MATCHING, SKIP_FRAMES
from superglue import (
    init_matcher,
    compute_homography,
    get_patch_corners,
    project_patch_corners,
    extract_patch,
)


SOURCE_VIDEO = INPUT
WATERMARKED_VIDEO = LEAKED


def _read_y_frames(path, desc=None):
    """Yield (frame_number, Y-channel) for every frame of a video."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    pbar = tqdm(total=total, desc=desc, unit="frame") if desc else None
    n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield n, cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        n += 1
        if pbar:
            pbar.update(1)
    if pbar:
        pbar.close()
    cap.release()


def _patches_for_frame(y, coords, patch_size):
    """Crop the saved keypoint patches out of a Y frame."""
    half = patch_size // 2
    out = []
    for x, y0c in coords:
        cx, cy = int(round(x)), int(round(y0c))
        x0, y0 = cx - half, cy - half
        x1, y1 = x0 + patch_size, y0 + patch_size
        if x0 < 0 or y0 < 0 or x1 > y.shape[1] or y1 > y.shape[0]:
            continue
        patch = y[y0:y1, x0:x1]
        if patch.shape == (patch_size, patch_size):
            out.append(patch)
    return out


def _patches_for_frame_homography(wmk_y, coords, patch_size, H):
    """
    Project each saved keypoint into the leaked frame via the homography H
    (source -> leaked) and warp-extract its patch back to patch_size.

    Unlike _patches_for_frame, the leaked video need not be pixel-aligned
    with the source: the saved coords live in the source coordinate frame
    and are mapped into the leaked frame before extraction.
    """
    h, w = wmk_y.shape[:2]
    out = []
    for x, y0c in coords:
        corners = get_patch_corners(x, y0c, patch_size)
        projected = project_patch_corners(corners, H)
        # Drop patches whose projection falls (partly) outside the leaked
        # frame; warpPerspective would otherwise pad them with black.
        if (
            projected[:, 0].min() < 0
            or projected[:, 1].min() < 0
            or projected[:, 0].max() >= w
            or projected[:, 1].max() >= h
        ):
            continue
        patch = extract_patch(wmk_y, projected, patch_size)
        if patch.shape == (patch_size, patch_size):
            out.append(patch)
    return out


def _read_frame_pairs(source_path, watermarked_path, desc=None):
    """
    Yield (frame_number, source_gray, watermarked_gray, watermarked_y) in
    lockstep over both videos. Grays drive the SuperGlue matcher; the leaked
    Y channel (YCrCb luma, where the watermark lives) is what patches are
    extracted from.
    """
    cap1 = cv2.VideoCapture(source_path)
    cap2 = cv2.VideoCapture(watermarked_path)
    if not cap1.isOpened():
        raise FileNotFoundError(f"Could not open video: {source_path}")
    if not cap2.isOpened():
        raise FileNotFoundError(f"Could not open video: {watermarked_path}")

    total = int(min(
        cap1.get(cv2.CAP_PROP_FRAME_COUNT),
        cap2.get(cv2.CAP_PROP_FRAME_COUNT),
    )) or None
    pbar = tqdm(total=total, desc=desc, unit="frame") if desc else None
    n = 0
    try:
        while True:
            ret1, f1 = cap1.read()
            ret2, f2 = cap2.read()
            if not ret1 or not ret2:
                break
            src_gray = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
            wmk_gray = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
            wmk_y = cv2.cvtColor(f2, cv2.COLOR_BGR2YCrCb)[:, :, 0]
            yield n, src_gray, wmk_gray, wmk_y
            n += 1
            if pbar:
                pbar.update(1)
    finally:
        if pbar:
            pbar.close()
        cap1.release()
        cap2.release()


def detect_video(
    source_path=SOURCE_VIDEO,
    watermarked_path=WATERMARKED_VIDEO,
    metadata_path=METADATA_PATH,
    z_threshold=5.0,
):
    """
    Detect the single-bit watermark across a whole video.

    Calibrates the clean positive-sign rate p0 from the ORIGINAL (clean)
    source using the patch locations saved at embed time, then pools the
    SIGNS of the DCT coefficient differences from every patch of every
    frame of the watermarked video into one global sign test. Pooling
    drives the block count up by orders of magnitude, so the binomial
    z-score scales with sqrt(total_blocks) and detection is far more
    robust than any single frame.
    """

    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)

    frames_meta = metadata["frames"]
    patch_size = metadata["patch_size"]
    level = metadata["level"]
    wavelet = metadata["wavelet"]

    # --- Calibrate p0 on the clean source --------------------------------
    clean_pos = clean_neg = 0
    for fn, y in _read_y_frames(source_path, desc="calibrating"):
        coords = frames_meta.get(fn, [])
        for patch in _patches_for_frame(y, coords, patch_size):
            diffs = dwtdct._extract_diffs(patch, level=level, wavelet=wavelet)
            p, n = dwtdct._sign_counts(diffs)
            clean_pos += p
            clean_neg += n
    if clean_pos + clean_neg == 0:
        raise ValueError("No calibration blocks found in source video")
    p0 = clean_pos / (clean_pos + clean_neg)

    # --- Pool sign measurements from the watermarked video ---------------
    n_pos = n_neg = 0
    per_frame = {}

    if SUPERGLUE_MATCHING:
        # Geometric path: compute a per-frame homography (source -> leaked)
        # and project the saved keypoints into the leaked frame before
        # extracting patches.
        matcher = init_matcher()
        homography = None
        for fn, src_gray, wmk_gray, wmk_y in _read_frame_pairs(
            source_path, watermarked_path, desc="detecting"
        ):
            if fn % SKIP_FRAMES == 0 or homography is None:
                try:
                    H = compute_homography(matcher, src_gray, wmk_gray)
                except RuntimeError:
                    H = None
                if H is not None:
                    homography = H
            if homography is None:
                continue

            coords = frames_meta.get(fn, [])
            patches = _patches_for_frame_homography(
                wmk_y, coords, patch_size, homography
            )
            fp = fn_neg = 0
            for patch in patches:
                diffs = dwtdct._extract_diffs(
                    patch, level=level, wavelet=wavelet)
                p, n = dwtdct._sign_counts(diffs)
                fp += p
                fn_neg += n
            if fp + fn_neg:
                n_pos += fp
                n_neg += fn_neg
                Zf, Nf = dwtdct._sign_zscore(fp, fn_neg, p0)
                per_frame[fn] = {"z_score": Zf, "num_blocks": Nf}
    else:
        # Direct path: leaked video is pixel-aligned with the source, so
        # crop patches straight out at the saved coords.
        for fn, y in _read_y_frames(watermarked_path, desc="detecting"):
            coords = frames_meta.get(fn, [])
            fp = fn_neg = 0
            for patch in _patches_for_frame(y, coords, patch_size):
                diffs = dwtdct._extract_diffs(
                    patch, level=level, wavelet=wavelet)
                p, n = dwtdct._sign_counts(diffs)
                fp += p
                fn_neg += n
            if fp + fn_neg:
                n_pos += fp
                n_neg += fn_neg
                Zf, Nf = dwtdct._sign_zscore(fp, fn_neg, p0)
                per_frame[fn] = {"z_score": Zf, "num_blocks": Nf}

    Z, N = dwtdct._sign_zscore(n_pos, n_neg, p0)
    if N == 0:
        raise ValueError("No watermark blocks found in watermarked video")

    present = abs(Z) >= z_threshold
    bit_hat = 1 if n_pos >= N * p0 else -1

    return {
        "present": bool(present),
        "bit": (0 if bit_hat == -1 else 1) if present else None,
        "z_score": Z,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "p0": p0,
        "num_blocks": N,
        "num_frames": len(per_frame),
        "per_frame": per_frame,
    }


if __name__ == "__main__":
    res = detect_video()
    pf = res.pop("per_frame")
    print("=== video watermark detection ===")
    for k, v in res.items():
        print(f"  {k}: {v}")
    detected = sum(1 for d in pf.values() if abs(d["z_score"]) >= 5.0)
    print(f"  per-frame |z|>=5: {detected}/{len(pf)} frames")
