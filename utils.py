import matplotlib.pyplot as plt
import time
import cv2
from functools import wraps
import numpy as np
import subprocess
import os
from watermark_options import SQUARE_SIZE, ALPHA
import math


def get_a_square_region_around_key_point(frame, kp, og_kp=None):

    square_size = SQUARE_SIZE

    if og_kp is not None:
        square_size = math.ceil((kp.size/og_kp.size)*SQUARE_SIZE)

    y_frame = frame

    half_size = int(square_size / 2)
    x, y = kp.pt  # (x=column, y=row)
    x, y = int(round(x)), int(round(y))

    # Compute patch boundaries safely
    y1 = max(0, y - half_size)
    y2 = min(y_frame.shape[0], y + half_size)
    x1 = max(0, x - half_size)
    x2 = min(y_frame.shape[1], x + half_size)

    # Extract patch
    patch = y_frame[y1:y2, x1:x2].copy()

    return patch, y1, y2, x1, x2


def log_time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        # print(f"{func.__name__} took {end - start:.4f} sec")
        return result
    return wrapper


def draw_keypoints_shapes(img, keypoints):
    img_out = img.copy()
    for kp in keypoints:
        x, y = kp.pt
        r = 64

        # Draw circle
        center = (int(round(x)), int(round(y)))
        radius = int(round(r))
        cv2.circle(img_out, center, radius, (0, 255, 0), 1)  # Green circle

        # Draw square
        half_side = int(round(r))
        top_left = (int(round(x - half_side)), int(round(y - half_side)))
        bottom_right = (int(round(x + half_side)), int(round(y + half_side)))
        cv2.rectangle(img_out, top_left, bottom_right, (0, 0, 255), 1)
        cv2.imwrite("debug_frame.png", img_out)


def is_process_running(process, timeout: int = 5) -> bool:

    if not process:
        return False

    start = time.time()
    while time.time() - start < timeout:
        time.sleep(0.5)
        ret = process.poll()
        if ret is None:
            return True
    return False


def binary_image_to_bits(path):
    # Step 1: Load image in grayscale
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image at {path}")

    # Step 2: Flatten and convert 255 to 1
    bit_array = (img // 255).astype(np.uint8).flatten()

    unique_vals = np.unique(bit_array)
    print("Unique values in bit_array:", unique_vals)

    # Check condition
    if (
        np.array_equal(unique_vals, [0])
        or np.array_equal(unique_vals, [1])
        or np.array_equal(unique_vals, [0, 1])
    ):
        print("✅ bit_array contains only 0 and 1.")
    else:
        print("❌ bit_array contains values other than 0,1.")
        exit(-1)

    return bit_array


def bits_to_binary_image(bit_array, shape, output_path):
    """
    Convert a 1D array of 0s and 1s back to a binary image and save it.

    Parameters:
        bit_array (np.ndarray): 1D array with values 0 or 1
        shape (tuple): (height, width) to reshape the image
        output_path (str): File path to save the reconstructed binary image
    """
    if not np.array_equal(np.unique(bit_array), [0]) and not np.array_equal(
        np.unique(bit_array), [0, 1]
    ):
        raise ValueError("Input bit_array must contain only 0 and 1.")

    if len(bit_array) != shape[0] * shape[1]:
        raise ValueError("Shape does not match bit array length.")

    # Reshape and scale to 0 or 255
    binary_img = (bit_array.reshape(shape) * 255).astype(np.uint8)

    # Save image
    cv2.imwrite(output_path, binary_img)


def zigzag_scan(matrix):
    rows, cols = matrix.shape
    result = []
    for s in range(rows + cols - 1):
        if s % 2 == 0:
            # go bottom-up
            for i in range(s, -1, -1):
                if i < rows and s - i < cols:
                    result.append(matrix[i][s - i])
        else:
            # go top-down
            for i in range(0, s + 1):
                if i < rows and s - i < cols:
                    result.append(matrix[i][s - i])
    return np.array(result)


def inverse_zigzag_scan(vector, rows, cols):
    matrix = np.zeros((rows, cols), dtype=vector.dtype)
    idx = 0
    for s in range(rows + cols - 1):
        if s % 2 == 0:
            for i in range(s, -1, -1):
                if i < rows and s - i < cols:
                    matrix[i][s - i] = vector[idx]
                    idx += 1
        else:
            for i in range(0, s + 1):
                if i < rows and s - i < cols:
                    matrix[i][s - i] = vector[idx]
                    idx += 1
    return matrix


def rescale_video_360_to_1080(video_path: str):
    """
    Downscale a video to 360p and upscale back to 1080p in-place.

    The final output overwrites the original input file.

    Parameters:
        video_path (str): Path to the input video file (e.g., 'watermark.mp4')
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Input file not found: {video_path}")

    temp_path = video_path + ".tmp.mp4"

    # ffmpeg command
    cmd = [
        "ffmpeg", "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", video_path,
        "-vf", "scale=640:360,scale=1920:1080",
        "-c:a", "copy",
        temp_path
    ]

    print(f"Processing: {video_path}")
    try:
        subprocess.run(cmd, check=True)
        os.replace(video_path, "watermark_1080.mp4")
        os.replace(temp_path, video_path)
        print(f"✅ Rescaled and replaced: {video_path}")
    except subprocess.CalledProcessError as e:
        print(f"❌ FFmpeg failed for {video_path}: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
    except Exception as e:
        print(f"⚠️ Error: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)


def get_balanced_prn(shape, seed):
    """
    Generates a balanced +1/-1 sequence reshaped to match the input shape.
    Can directly replace np.ones(shape).
    """
    # 1. Calculate total number of elements (rows * cols)
    # If shape is just an integer (1D), np.prod handles it correctly
    total_len = np.prod(shape)

    # 2. Create exact balance (+1 and -1)
    # Use total_len to ensure we fill the whole matrix
    sequence = np.array([1] * (total_len // 2) + [-1] * (total_len // 2))

    # 3. Handle odd number of pixels (just in case)
    if total_len % 2 != 0:
        sequence = np.append(sequence, [1])

    # 4. Shuffle deterministically
    rng = np.random.RandomState(seed)
    rng.shuffle(sequence)

    # 5. Reshape to match the input shape (e.g., turn list into matrix)
    return sequence.reshape(shape)


def save_arrays(
    *arrays,
    output_path="visualize_output.png",
    titles=None,
    cmap='gray',
    figsize=(15, 8),
    vmin=0,
    vmax=255
):
    """
    Save multiple numpy arrays into a single image.

    Parameters:
    -----------
    *arrays : numpy arrays
        Arrays/images to save

    output_path : str
        Output image filename

    titles : list
        Optional subplot titles

    cmap : str
        Colormap

    figsize : tuple
        Figure size

    vmin, vmax :
        Fixed visualization range for imshow.
        Prevents matplotlib auto-normalization.
    """

    n = len(arrays)

    if n == 0:
        print("No arrays provided")
        return

    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)

    fig = plt.figure(figsize=figsize)

    for i, arr in enumerate(arrays):

        ax = fig.add_subplot(rows, cols, i + 1)

        arr = np.array(arr)

        ax.imshow(
            arr,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax
        )

        if titles and i < len(titles):
            ax.set_title(titles[i])
        else:
            ax.set_title(f"Array {i+1}")

        ax.axis('off')

    plt.tight_layout()

    plt.savefig(output_path, bbox_inches='tight')

    plt.close(fig)

    print(f"Saved to: {output_path}.png")
