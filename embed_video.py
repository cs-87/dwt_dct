import os
import subprocess

import cv2
from tqdm import tqdm

import dwt_dct as dwtdct
from watermark_options import METADATA_PATH, INPUT, OUTPUT


INPUT_VIDEO = INPUT
OUTPUT_VIDEO = OUTPUT


def embed_video(input_path=INPUT_VIDEO, output_path=OUTPUT_VIDEO):
    """
    Embed the single-bit watermark into every frame of a video.

    Each frame is converted to YCrCb, the watermark is embedded into the
    luminance (Y) channel via dwt_dct.embed_watermark_frame, and the frame
    is recomposed and written out. Per-frame keypoint coordinates are
    persisted to METADATA_PATH for later detection.
    """

    # Start clean so stale frame metadata from previous runs is not reused.
    if os.path.exists(METADATA_PATH):
        os.remove(METADATA_PATH)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None

    # Lossless intermediate so the watermark survives until final encode.
    tmp_path = output_path + ".raw.avi"
    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not open VideoWriter for output")

    frame_number = 0
    pbar = tqdm(total=total, desc="embedding", unit="frame")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)

        y_wm = dwtdct.embed_watermark_frame(
            frame_number=frame_number,
            y_frame=y,
        )

        ycrcb_wm = cv2.merge([y_wm, cr, cb])
        frame_wm = cv2.cvtColor(ycrcb_wm, cv2.COLOR_YCrCb2BGR)

        writer.write(frame_wm)

        frame_number += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()
    print(f"embedded {frame_number} frames")

    # Transcode the lossless intermediate to a portable H.264 mp4.
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", tmp_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        output_path,
    ]
    subprocess.run(cmd, check=True)
    os.remove(tmp_path)

    print(f"saved watermarked video -> {output_path}")
    print(f"metadata -> {METADATA_PATH}")


if __name__ == "__main__":
    embed_video()
