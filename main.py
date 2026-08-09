import cv2

from src.marker_detector import MarkerDetector
from src.pose_estimator import PoseEstimator


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = MarkerDetector()
    estimator = PoseEstimator(image_width=640, image_height=480, marker_size=0.05)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        corners, ids = detector.detect(frame)

        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)

            rvec, tvec = estimator.estimate(corners[0])
            if rvec is not None and tvec is not None:
                cv2.drawFrameAxes(
                    frame,
                    estimator.camera_matrix,
                    estimator.dist_coeffs,
                    rvec,
                    tvec,
                    0.05,
                )
                print("tvec:", tvec.flatten())
                print("rvec:", rvec.flatten())

        cv2.imshow("AR Camera Test", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
