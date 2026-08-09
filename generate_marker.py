from pathlib import Path

import cv2
from cv2 import aruco


def main():
    output_dir = Path("assets/markers")
    output_dir.mkdir(parents=True, exist_ok=True)

    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    marker_id = 0
    marker_size = 600

    marker_image = aruco.generateImageMarker(dictionary, marker_id, marker_size)

    output_path = output_dir / "marker.png"
    cv2.imwrite(str(output_path), marker_image)

    print(f"Marker created: {output_path}")
    print(f"Marker ID: {marker_id}")


if __name__ == "__main__":
    main()
