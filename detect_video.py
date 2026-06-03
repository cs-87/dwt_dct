import pickle

import cv2
from tqdm import tqdm

import dwt_dct as dwtdct
from watermark_options import METADATA_PATH, INPUT, LEAKED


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
    for fn, y in _read_y_frames(watermarked_path, desc="detecting"):
        coords = frames_meta.get(fn, [])
        fp = fn_neg = 0
        for patch in _patches_for_frame(y, coords, patch_size):
            diffs = dwtdct._extract_diffs(patch, level=level, wavelet=wavelet)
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
