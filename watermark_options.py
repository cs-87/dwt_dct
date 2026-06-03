from enum import Enum
import math
import numpy as np
import subprocess
import pywt


INPUT = "4_sec_source.mp4"
OUTPUT = "output.mp4"
LEAKED = OUTPUT
LEAKED_ALIGNED = "leaked_aligned.mp4"
LEAKED_NORM = "leaked_norm.mp4"
BLIND_STRENGTH = 2000
WIDTH = 1920
HEIGHT = 1080

ALGO = "sift"
DEBUG = False
MAGNIFY_FACTOR = 8
WATERMARK_STRENGTH = 10
BIT_TO_EMBED = 1
SCALE_UL = 10
SCALE_LL = 4
ALPHA = 0
SEED = 149
HIGH_BAND_RATIO = (0.1, 0.5)
SQUARE_SIZE = 128
WAVELET = "haar"
LEVEL = 1
TARGET_BAND = "LL"
RESIZED = "watermark_resized.png"
MATCH_KEYPOINTS = True

METADATA_PATH = "watermark_metadata.pkl"
USE_DCT = False
MPJEG_ENC = False
RBG_WATERMARK = True

if RBG_WATERMARK:
    FRAME_SIZE = WIDTH * HEIGHT * 3
else:
    FRAME_SIZE = WIDTH * HEIGHT * 3 // 2

BLOCK_SIZE = 8


def get_fps(path):
    if "jpg" in path or "png" in path:
        return 1
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate",
        "-of", "csv=p=0",
        path
    ]
    fps_str = subprocess.check_output(cmd).decode().strip()
    num, den = map(int, fps_str.split('/'))
    return num / den


FRAME_RATE = get_fps(INPUT)

SKIP_FRAMES = 1
SIFT_MATCHING = True

# When True, compute a per-frame SuperGlue homography (source -> leaked) and
# project each saved keypoint into the leaked frame before extracting its
# patch. When False, crop patches directly at the saved coords (assumes the
# leaked video is pixel-aligned with the source). SKIP_FRAMES controls how
# often the homography is recomputed.
SUPERGLUE_MATCHING = True


def ss_corr_threshold(N, k=4):
    """
    Compute a statistically justified correlation threshold for
    spread-spectrum watermark detection.

    Parameters:
        N : int
            Number of elements in the PRN sequence (e.g., band size = H*W)
        k : float
            Number of standard deviations above noise mean.
            k=3  -> ~0.13% false positives
            k=4  -> ~0.003% false positives (recommended)

    Returns:
        threshold : float
            Suggested |norm_corr| threshold.
    """
    if N <= 0:
        raise ValueError("N must be positive")

    sigma = 1.0 / np.sqrt(N)
    return k * sigma


def calculate_max_bits(image_shape, dwt_level, high_band_ratio, wavelet):
    """
    Compute the maximum number of bits that can be embedded for a given DWT level.

    Parameters:
        image_shape (tuple): (height, width) of the input image
        dwt_level (int): DWT decomposition level
        high_band_ratio (tuple): (low, high) frequency band ratios
        wavelet (str): wavelet type ("haar" default)

    Returns:
        max_bits (int)
        ll_shape (tuple)
    """
    h, w = image_shape
    max_level = pywt.dwt_max_level(min(h, w), pywt.Wavelet(wavelet).dec_len)
    if dwt_level > max_level:
        raise ValueError(
            f"Level {dwt_level} too high for {image_shape}, max is {max_level}")

    ll_h = h // (2 ** dwt_level)
    ll_w = w // (2 ** dwt_level)
    N = ll_h * ll_w

    a, b = high_band_ratio
    # because each subvector is half length of zigzag
    max_bits = int((b - a) * (N / 2))

    print(max_bits, (ll_h, ll_w))

    return max_bits, (ll_h, ll_w)


THRESHOLD = ss_corr_threshold(SQUARE_SIZE*SQUARE_SIZE)


class MatchingType(Enum):
    SIFT_MATCHING = 1
    NO_MATCHING = 2
    SUPERGLUE_MATCHING = 3


MATCHING_TYPE = MatchingType.SUPERGLUE_MATCHING
