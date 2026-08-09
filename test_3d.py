from direct.showbase.ShowBase import ShowBase
from panda3d.core import AmbientLight, DirectionalLight, Vec4


class ModelTestApp(ShowBase):
    def __init__(self):
        super().__init__()

        self.disableMouse()
        self.camera.setPos(0, -10, 3)
        self.camera.lookAt(0, 0, 1)

        self._setup_lighting()
        self._load_model()

    def _setup_lighting(self):
        ambient = AmbientLight("ambient")
        ambient.setColor(Vec4(1, 1, 1, 1))
        ambient_np = self.render.attachNewNode(ambient)
        self.render.setLight(ambient_np)

        directional = DirectionalLight("directional")
        directional.setColor(Vec4(1, 1, 1, 1))
        directional_np = self.render.attachNewNode(directional)
        directional_np.setHpr(0, -45, 0)
        self.render.setLight(directional_np)

    def _load_model(self):
        self.character = self.loader.loadModel("assets/models/RobotExpressive.glb")
        if self.character is None:
            raise RuntimeError("Could not load RobotExpressive.glb")

        self.character.reparentTo(self.render)
        self.character.setScale(5)
        self.character.setPos(0, 0, 0)

        print("MODEL:", self.character)
        try:
            print("BOUNDS:", self.character.getBounds())
        except Exception as exc:
            print("Warning: could not read bounds:", exc)


if __name__ == "__main__":
    app = ModelTestApp()
    app.run()
