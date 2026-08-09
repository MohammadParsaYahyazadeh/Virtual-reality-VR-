import cv2


class MarkerDetector:
    def __init__(self):
        self.dictionary = cv2.aruco.getPredefinedDictionary(
            cv2.aruco.DICT_4X4_50
        )
        self.parameters = cv2.aruco.DetectorParameters()

        self.detector = cv2.aruco.ArucoDetector(
            self.dictionary,
            self.parameters,
        )

    def detect(self, frame):
        corners, ids, _rejected = self.detector.detectMarkers(frame)
        return corners, ids
