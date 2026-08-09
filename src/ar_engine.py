from pathlib import Path

from direct.showbase.ShowBase import ShowBase
from panda3d.core import AmbientLight, DirectionalLight, Vec4


class AREngine(ShowBase):
    def __init__(self):
        super().__init__()

        self.disableMouse()
        self._setup_lighting()
        self._setup_camera()
        self.character = None

    def _setup_lighting(self):
        ambient = AmbientLight("ambient")
        ambient.setColor(Vec4(0.8, 0.8, 0.8, 1))
        ambient_np = self.render.attachNewNode(ambient)
        self.render.setLight(ambient_np)

        directional = DirectionalLight("directional")
        directional.setColor(Vec4(1, 1, 1, 1))
        directional_np = self.render.attachNewNode(directional)
        directional_np.setHpr(0, -60, 0)
        self.render.setLight(directional_np)

    def _setup_camera(self):
        self.camera.setPos(0, -1.5, 0.6)
        self.camera.lookAt(0, 0, 0.2)

    def load_character(self, model_path="assets/models/RobotExpressive.glb", scale=0.12):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

        self.character = self.loader.loadModel(str(path))
        if self.character is None:
            raise RuntimeError(f"Failed to load model: {path}")

        self.character.reparentTo(self.render)
        self.character.setScale(scale)
        self.character.hide()
        return self.character
