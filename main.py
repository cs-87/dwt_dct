import dwt_dct as dwtdct
import cv2
from watermark_options import INPUT, LEAKED, OUTPUT


if __name__ == "__main__":

    img = cv2.imread(
        INPUT,
        cv2.IMREAD_GRAYSCALE,
    )

    wmk = dwtdct.embed_watermark_frame(frame_number=1, y_frame=img)

    cv2.imwrite(OUTPUT, wmk)

    leaked = cv2.imread(
        LEAKED,
        cv2.IMREAD_GRAYSCALE,
    )

    p0 = dwtdct.calibrate_detector_from_frame(
        frame_number=1,
        y_frame=img,
    )

    res = dwtdct.detect_watermark_frame(
        frame_number=1, y_frame=leaked, p0=p0)

    print(res)
