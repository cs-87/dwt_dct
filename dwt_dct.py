import pickle
import os
import numpy as np
import pywt
import cv2

import feature_extraction as features
from watermark_options import SQUARE_SIZE, BIT_TO_EMBED, ALPHA
from watermark_options import LEVEL, WAVELET, METADATA_PATH
from watermark_options import WATERMARK_STRENGTH

_P1 = (4, 5)
_P2 = (5, 4)

_BLOCK = 8


def _block_grid(ll_shape):
    h, w = ll_shape

    for r in range(0, h - _BLOCK + 1, _BLOCK):
        for c in range(0, w - _BLOCK + 1, _BLOCK):
            yield r, c


def _embed_ll(ll, bit, delta):
    """
    Embed a SINGLE watermark bit (+1 or -1) into every 8x8 block of LL.

    Parameters
    ----------
    ll : np.ndarray
        LL subband.
    bit : int
        +1 or -1.
    delta : float
        Desired coefficient separation.

    Returns
    -------
    np.ndarray
        Watermarked LL.
    """
    if bit == 0:
        bit = -1
    assert bit in (-1, 1)

    out = ll.copy().astype(np.float32)

    for r, c in _block_grid(ll.shape):

        block = out[r:r + _BLOCK, c:c + _BLOCK]

        coeffs = cv2.dct(block)

        c1 = coeffs[_P1]
        c2 = coeffs[_P2]

        #
        # Single-coefficient embed: P2 is the fixed reference and only
        # P1 is moved to guarantee a separation of at least `delta` on
        # the correct side of d = P1 - P2. A natural gap already wider
        # than delta is left intact. The enforced margin is what
        # survives H.264 re-quantisation.
        #
        if bit == 1:
            # d = P1 - P2 >= delta  (positive)
            if c1 - c2 < delta:
                coeffs[_P1] = c2 + delta
        else:
            # d = P1 - P2 <= -delta  (negative)
            if c2 - c1 < delta:
                coeffs[_P1] = c2 - delta

        out[r:r + _BLOCK, c:c + _BLOCK] = cv2.idct(coeffs)

    return out


def embed_watermark_frame(
    frame_number,
    y_frame,
    bit=BIT_TO_EMBED,
    delta=WATERMARK_STRENGTH,
    metadata_path=METADATA_PATH,
    level=LEVEL,
    wavelet=WAVELET,
):
    """
    Embed a single watermark bit into all valid feature patches.

    Parameters
    ----------
    frame_number : int

    y_frame : np.ndarray

    bit : int
        +1 or -1

    delta : float

    features : FeatureExtractor

    metadata_path : str

    level : int

    wavelet : str

    Returns
    -------
    watermarked_frame : np.ndarray
    """

    watermarked = y_frame.copy()

    #
    # Load existing metadata if present
    #

    if os.path.exists(metadata_path):
        with open(metadata_path, "rb") as f:
            metadata = pickle.load(f)
    else:
        metadata = {
            "patch_size": SQUARE_SIZE,
            "wavelet": wavelet,
            "level": level,
            "delta": delta,
            "frames": {},
        }

    #
    # Feature extraction
    #

    kps, desc = features.extract_key_points(
        watermarked
    )

    #
    # Featureless frames (e.g. black fade-in) yield no descriptors.
    # Record empty coords and leave the frame untouched.
    #

    if not kps or desc is None or len(desc) == 0:
        metadata["frames"][frame_number] = []
        with open(metadata_path, "wb") as f:
            pickle.dump(metadata, f)
        return watermarked

    kps, desc = features.filtering_scale_points(
        kps,
        desc,
    )

    used_coords = []

    half = SQUARE_SIZE // 2

    for kp in kps:

        cx = int(round(kp.pt[0]))
        cy = int(round(kp.pt[1]))

        x0 = cx - half
        y0 = cy - half

        x1 = x0 + SQUARE_SIZE
        y1 = y0 + SQUARE_SIZE

        #
        # Boundary check
        #

        if (
            x0 < 0
            or y0 < 0
            or x1 > watermarked.shape[1]
            or y1 > watermarked.shape[0]
        ):
            continue

        patch = watermarked[
            y0:y1,
            x0:x1,
        ]

        if patch.shape != (
            SQUARE_SIZE,
            SQUARE_SIZE,
        ):
            continue

        wm_patch = embed_watermark_dwt_dct_patch(
            patch,
            bit=bit,
            delta=delta,
            level=level,
            wavelet=wavelet,
        )

        watermarked[
            y0:y1,
            x0:x1,
        ] = wm_patch

        used_coords.append(
            (
                float(kp.pt[0]),
                float(kp.pt[1]),
            )
        )

    #
    # Save coordinates used for this frame
    #

    metadata["frames"][frame_number] = used_coords

    with open(metadata_path, "wb") as f:
        pickle.dump(metadata, f)

    return watermarked


def embed_watermark_dwt_dct_patch(
    y_frame,
    bit,
    delta,
    level=2,
    wavelet="haar",
):
    """
    Embed a single watermark bit into the LL subband
    of a DWT decomposition.

    Parameters
    ----------
    y_frame : np.ndarray
        Input luminance patch (e.g. 128x128).
    bit : int
        +1 or -1.
    delta : float
        Embedding strength.
    level : int
        DWT level.
    wavelet : str
        Wavelet name.

    Returns
    -------
    np.ndarray
        Watermarked patch.
    """

    coeffs = pywt.wavedec2(
        y_frame.astype(np.float32),
        wavelet=wavelet,
        level=level,
    )

    ll = coeffs[0]

    ll_wm = _embed_ll(
        ll=ll,
        bit=bit,
        delta=delta,
    )

    coeffs_wm = list(coeffs)
    coeffs_wm[0] = ll_wm

    watermarked = pywt.waverec2(
        coeffs_wm,
        wavelet=wavelet,
    )

    watermarked = watermarked[
        : y_frame.shape[0],
        : y_frame.shape[1],
    ]

    return np.clip(watermarked, 0, 255).astype(np.uint8)


def _extract_diffs(
    patch,
    level=2,
    wavelet="haar",
):
    """
    Returns all d_i = c1 - c2 measurements
    from a patch.
    """

    coeffs = pywt.wavedec2(
        patch.astype(np.float32),
        wavelet=wavelet,
        level=level,
    )

    ll = coeffs[0]

    diffs = []

    for r, c in _block_grid(ll.shape):

        block = ll[r:r + _BLOCK, c:c + _BLOCK]

        dct = cv2.dct(block)

        d = float(
            dct[_P1] -
            dct[_P2]
        )

        diffs.append(d)

    return np.asarray(diffs, dtype=np.float64)


def _sign_counts(diffs):
    """
    Count positive / negative diffs.

    The embedder encodes the bit in the SIGN of d = P1 - P2
    (bit +1 -> d >= 0, bit -1 -> d <= 0), so detection is a
    sign test. Exact zeros carry no sign information and are
    excluded from the effective block count.

    Returns
    -------
    (n_pos, n_neg) : tuple[int, int]
    """

    diffs = np.asarray(diffs, dtype=np.float64)

    n_pos = int(np.count_nonzero(diffs > 0))
    n_neg = int(np.count_nonzero(diffs < 0))

    return n_pos, n_neg


def _sign_zscore(n_pos, n_neg, p0):
    """
    Binomial z-score for the sign test.

    Under the clean (unwatermarked) null, a nonzero diff is
    positive with probability p0. We test whether the observed
    positive count deviates from that expectation.

    Returns
    -------
    (Z, n_eff) : tuple[float, int]
        Z is 0.0 when there are no nonzero blocks.
    """

    n_eff = n_pos + n_neg

    if n_eff == 0:
        return 0.0, 0

    # Clamp so an all-positive / all-negative clean calibration
    # cannot blow up the variance term.
    p0 = min(max(p0, 1e-6), 1.0 - 1e-6)

    expected = n_eff * p0
    std = np.sqrt(n_eff * p0 * (1.0 - p0))

    Z = (n_pos - expected) / std

    return float(Z), n_eff


def detect_watermark_frame(
    frame_number,
    y_frame,
    p0,
    metadata_path=METADATA_PATH,
    z_threshold=5.0,
):
    """
    Detect watermark from a frame using the
    patch locations saved during embedding.

    Parameters
    ----------
    frame_number : int

    y_frame : np.ndarray

    p0 : float
        P(d > 0) on clean (unwatermarked) data, measured among
        nonzero blocks. See ``calibrate_detector_from_frame``.

    metadata_path : str

    z_threshold : float

    Returns
    -------
    dict
    """

    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)

    frames = metadata["frames"]

    if frame_number not in frames:
        raise ValueError(
            f"No metadata found for frame {frame_number}"
        )

    patch_size = metadata["patch_size"]
    level = metadata["level"]
    wavelet = metadata["wavelet"]

    half = patch_size // 2

    patches = []

    for x, y in frames[frame_number]:

        cx = int(round(x))
        cy = int(round(y))

        x0 = cx - half
        y0 = cy - half

        x1 = x0 + patch_size
        y1 = y0 + patch_size

        if (
            x0 < 0
            or y0 < 0
            or x1 > y_frame.shape[1]
            or y1 > y_frame.shape[0]
        ):
            continue

        patch = y_frame[
            y0:y1,
            x0:x1,
        ]

        if patch.shape != (
            patch_size,
            patch_size,
        ):
            continue

        patches.append(patch)

    if not patches:
        raise ValueError(
            f"No valid patches extracted for frame {frame_number}"
        )

    result = detect_watermark_from_patches(
        patches=patches,
        p0=p0,
        z_threshold=z_threshold,
        level=level,
        wavelet=wavelet,
    )

    result["num_patches"] = len(patches)

    return result


def detect_watermark_from_patches(
    patches,
    p0,
    z_threshold=5.0,
    level=2,
    wavelet="haar",
):
    """
    Detects a single-bit watermark from many patches.

    The embedder forces the sign of d = P1 - P2 (>= 0 for bit +1,
    <= 0 for bit -1), so detection is a sign test: count how many
    blocks are positive vs negative and compare against the clean
    positive rate p0 with a binomial z-score.

    Parameters
    ----------
    patches : iterable[np.ndarray]

    p0 : float
        P(d > 0) on clean (unwatermarked) data, among nonzero blocks.

    z_threshold : float
        Detection threshold.

    Returns
    -------
    dict
    """

    n_pos = 0
    n_neg = 0

    for patch in patches:
        diffs = _extract_diffs(
            patch,
            level=level,
            wavelet=wavelet,
        )
        p, n = _sign_counts(diffs)
        n_pos += p
        n_neg += n

    Z, n_eff = _sign_zscore(n_pos, n_neg, p0)

    if n_eff == 0:
        raise ValueError("No watermark blocks found")

    #
    # Presence decision
    #

    present = abs(Z) >= z_threshold

    #
    # Watermark bit: majority sign relative to the clean baseline.
    #

    bit_hat = (
        1 if n_pos >= n_eff * p0
        else -1
    )

    #
    # Confidence: fraction of nonzero blocks agreeing with the
    # decided bit (0.5 = no evidence, 1.0 = unanimous).
    #

    confidence = max(n_pos, n_neg) / n_eff

    return {
        "present": present,
        "bit": bit_hat if present else None,
        "z_score": Z,
        "confidence": confidence,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "num_blocks": n_eff,
    }


def calibrate_detector_from_frame(
    frame_number,
    y_frame,
    metadata_path=METADATA_PATH,
):
    """
    Estimate the clean positive-sign rate p0 from the ORIGINAL
    (unwatermarked) frame.

    p0 = P(d > 0) measured among nonzero blocks. This is the null
    used by the sign-based detector.

    Returns
    -------
    p0 : float
    """

    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)

    frames = metadata["frames"]

    if frame_number not in frames:
        raise ValueError(
            f"No metadata found for frame {frame_number}"
        )

    patch_size = metadata["patch_size"]
    level = metadata["level"]
    wavelet = metadata["wavelet"]

    half = patch_size // 2

    all_diffs = []

    for x, y in frames[frame_number]:

        cx = int(round(x))
        cy = int(round(y))

        x0 = cx - half
        y0 = cy - half

        x1 = x0 + patch_size
        y1 = y0 + patch_size

        if (
            x0 < 0
            or y0 < 0
            or x1 > y_frame.shape[1]
            or y1 > y_frame.shape[0]
        ):
            continue

        patch = y_frame[y0:y1, x0:x1]

        if patch.shape != (
            patch_size,
            patch_size,
        ):
            continue

        all_diffs.extend(
            _extract_diffs(
                patch,
                level=level,
                wavelet=wavelet,
            )
        )

    n_pos, n_neg = _sign_counts(all_diffs)

    n_eff = n_pos + n_neg

    if n_eff == 0:
        raise ValueError(
            "No valid calibration blocks"
        )

    p0 = n_pos / n_eff

    return p0
