from pathlib import Path
from math import atan, degrees

from panda3d.core import loadPrcFileData
loadPrcFileData("", "win-size 640 480")
loadPrcFileData("", "window-title AR Robot Application")

import cv2
import numpy as np

from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight,
    CardMaker,
    DirectionalLight,
    Mat4,
    Texture,
    TextureStage,
    Vec4,
)

from src.marker_detector import MarkerDetector
from src.pose_estimator import PoseEstimator


class ARApplication(ShowBase):
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    MARKER_SIZE = 0.05

    def __init__(self):
        super().__init__()

        self.disableMouse()
        self.setBackgroundColor(0, 0, 0, 1)

        self._setup_opencv()
        self._setup_panda_camera()
        self._setup_lighting()
        self._setup_video_background()
        self._load_character()

        self.accept("q", self.cleanup_and_exit)
        self.accept("escape", self.cleanup_and_exit)

        self.taskMgr.add(self.update_ar, "update-ar")

    def _setup_opencv(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.FRAME_HEIGHT)

        self.detector = MarkerDetector()
        self.pose_estimator = PoseEstimator(
            image_width=self.FRAME_WIDTH,
            image_height=self.FRAME_HEIGHT,
            marker_size=self.MARKER_SIZE,
        )

    def _setup_panda_camera(self):
        camera_matrix = self.pose_estimator.camera_matrix
        fx = float(camera_matrix[0, 0])
        fy = float(camera_matrix[1, 1])

        horizontal_fov = degrees(2 * atan(self.FRAME_WIDTH / (2 * fx)))
        vertical_fov = degrees(2 * atan(self.FRAME_HEIGHT / (2 * fy)))

        self.camLens.setFov(horizontal_fov, vertical_fov)
        self.camLens.setNearFar(0.01, 100.0)

        self.camera.setPos(0, 0, 0)
        self.camera.setHpr(0, 0, 0)

    def _setup_lighting(self):
        ambient = AmbientLight("ambient")
        ambient.setColor(Vec4(0.9, 0.9, 0.9, 1))
        ambient_node = self.render.attachNewNode(ambient)
        self.render.setLight(ambient_node)

        directional = DirectionalLight("directional")
        directional.setColor(Vec4(1, 1, 1, 1))
        directional_node = self.render.attachNewNode(directional)
        directional_node.setHpr(25, -55, 0)
        self.render.setLight(directional_node)

    def _setup_video_background(self):
        self.video_texture = Texture("camera-video")
        self.video_texture.setup2dTexture(
            self.FRAME_WIDTH,
            self.FRAME_HEIGHT,
            Texture.T_unsigned_byte,
            Texture.F_rgb,
        )
        self.video_texture.setMinfilter(Texture.FT_linear)
        self.video_texture.setMagfilter(Texture.FT_linear)

        cm = CardMaker("camera-background")
        cm.setFrameFullscreenQuad()

        self.background = self.render2d.attachNewNode(cm.generate())
        self.background.setTexture(self.video_texture)
        self.background.setDepthTest(False)
        self.background.setDepthWrite(False)
        self.background.setBin("background", 0)

        default_stage = TextureStage.getDefault()
        self.background.setTexScale(default_stage, 1, -1)
        self.background.setTexOffset(default_stage, 0, 1)

        self.cam2d.node().getDisplayRegion(0).setSort(-20)

    def _load_character(self):
        model_path = Path("assets/models/RobotExpressive.glb")

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path.resolve()}"
            )

        # این Node فقط Pose واقعی مارکر را از OpenCV دریافت می‌کند.
        self.marker_root = self.render.attachNewNode("marker-root")
        self.marker_root.hide()

        # تمام تنظیمات ظاهری مدل روی این Node اعمال می‌شوند،
        # نه مستقیماً روی فایل GLB دارای Skeleton.
        self.model_root = self.marker_root.attachNewNode("model-root")

        self.character = self.loader.loadModel(str(model_path))
        self.character.reparentTo(self.model_root)

        # جهت فعلی که برای مدل درست بوده است
        self.model_root.setHpr(0, -90, 0)

        # اندازه ربات
        self.model_root.setScale(0.011)

        # -----------------------------------------------------
        # تنظیم جای پاهای ربات نسبت به سطح مارکر
        # -----------------------------------------------------
        # محور Z در مختصات محلی مارکر، عمود بر سطح مارکر است.
        #
        # مقدار منفی = ربات به سمت سطح / داخل مارکر می‌رود.
        # مقدار مثبت = ربات از سطح مارکر فاصله می‌گیرد.
        #
        # ابتدا با -0.012 شروع کن.
        # کمی پایین‌تر
        self.model_root.setPos(0, 0.009, 0.02)





    @staticmethod
    def opencv_pose_to_panda_mat(rvec, tvec):
        rotation_cv, _ = cv2.Rodrigues(rvec)
        translation_cv = tvec.reshape(3)

        axis_mapping = np.array(
            [
                [1, 0, 0],
                [0, 0, 1],
                [0, -1, 0],
            ],
            dtype=np.float32,
        )

        rotation_panda = axis_mapping @ rotation_cv @ axis_mapping.T
        translation_panda = axis_mapping @ translation_cv

        mat = Mat4()
        mat.setRow(0, (rotation_panda[0, 0], rotation_panda[0, 1], rotation_panda[0, 2], 0.0))
        mat.setRow(1, (rotation_panda[1, 0], rotation_panda[1, 1], rotation_panda[1, 2], 0.0))
        mat.setRow(2, (rotation_panda[2, 0], rotation_panda[2, 1], rotation_panda[2, 2], 0.0))
        mat.setRow(3, (translation_panda[0], translation_panda[1], translation_panda[2], 1.0))
        return mat

    def remove_marker_from_frame(self, frame, marker_corners):
        clean_frame = frame.copy()

        points = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
        center = points.mean(axis=0)

        scale = 1.20
        expanded_points = center + (points - center) * scale

        h, w = frame.shape[:2]
        expanded_points[:, 0] = np.clip(expanded_points[:, 0], 0, w - 1)
        expanded_points[:, 1] = np.clip(expanded_points[:, 1], 0, h - 1)

        polygon = expanded_points.astype(np.int32)

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, polygon, 255)

        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

        return cv2.inpaint(clean_frame, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)

    def _update_background(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame)
        self.video_texture.setRamImage(rgb_frame.tobytes())
        

    def update_ar(self, task):
        success, frame = self.cap.read()
        if not success:
            return task.cont

        frame = cv2.flip(frame, 1)

        corners, ids = self.detector.detect(frame)
        background_frame = frame

        if ids is not None and len(ids) > 0:
            marker_corners = corners[0]

            rvec, tvec = self.pose_estimator.estimate(marker_corners)

            background_frame = self.remove_marker_from_frame(frame, marker_corners)

            if rvec is not None and tvec is not None:
                transform = self.opencv_pose_to_panda_mat(rvec, tvec)
                self.marker_root.setMat(transform)
                self.marker_root.show()
            else:
                print("Pose estimation failed")
                self.marker_root.hide()
        else:
            self.marker_root.hide()

        self._update_background(background_frame)
        return task.cont

    def cleanup_and_exit(self):
        if hasattr(self, "cap") and self.cap is not None:
            self.cap.release()
        self.userExit()


if __name__ == "__main__":
    app = ARApplication()
    app.run()
