import atexit
import numpy as np

from main.application_modules.engine import Engine
from main.application_modules.chunk_manager import ChunkManager
from main.application_modules.chunk_loader import ChunkLoader
from main.application_modules.renderer import Renderer
from main.application_modules.physics import Physics


class Application:
    def __init__(self):
        
        # World
        chunk_size = 256
        chunk_shift = 8  

        chunks_x = 64
        chunks_y = 64
        chunks_z = 64

        world_size_x = chunks_x << chunk_shift
        world_size_y = chunks_y << chunk_shift
        world_size_z = chunks_z << chunk_shift

        self.world_size_x = world_size_x
        self.world_size_y = world_size_y
        self.world_size_z = world_size_z

        self.N_POINTS = 650_000 * 2

        mid = (
            world_size_x // 2,
            world_size_y // 2,
            world_size_z // 2,
        )

        # Physics
        PHYSICS_CONFIG = {
            "interval": 0.030,
            "origin": mid,
            "speed_min": 0.1,
            "speed_max": 180.0,
            "batch_size": 550_000,
            "attraction": True,
            "G_local": 9.81,
            "G_global": 0.3,
            "softening": 10.0,
            "samples": 64,
            "cell_size": 64.0,
            "max_accel": 100.0,
            "damping": 0.04,
            "repel_radius": 8.0,
            "repel_strength": 60.0,
            "rotation_strength": 12.0,
            "rotation_axis": (0.0, 0.0, 1.0),
            "rotation_randomness": 5.15,
            "orbital_motion": True,
            "orbital_strength": 32.25,
            "orbital_response": 2048.20,
            "orbital_min_mass": 8.0,
            "orbital_min_radius": 16.0,
            "seed": None,
        }

        # Chunks
        self.chunk_manager = ChunkManager(
            chunk_size=chunk_size,
            chunks_x=chunks_x,
            chunks_y=chunks_y,
            chunks_z=chunks_z,
            view_distance=2000,
            wrap=True,
            wrap_y=False,
            initial_out_cap=20_000,
        )

        self.physics = Physics(
            chunk_manager=self.chunk_manager,
            **PHYSICS_CONFIG,
        )

        initial_pts = self.physics.explode(self.N_POINTS)
        self.chunk_manager.set_points(initial_pts)



        self.renderer = Renderer(
            title="Chunks 3D - galaktyki i fizyka",
            render_scale=0.75,
        )

        # Camera
        self.renderer.camera.set_world_size(
            world_size_x,
            world_size_y,
            world_size_z,
        )

        self.renderer.camera.wrap = True
        self.renderer.camera.wrap_y = False

        self.renderer.camera.position[:] = (
            float(mid[0]),
            float(mid[1] + 200),
            float(mid[2] - 400),
        )

        self.renderer.camera.look_at([
            float(mid[0]),
            float(mid[1]),
            float(mid[2]),
        ])

        self._loader = ChunkLoader(
            compute_fn=self._compute_visible,
            poll_hz=144.0,
        )

        self._last_uploaded_version = -1
        self._fallback_xyz = None

        # Make sure background threads will exit!
        atexit.register(self._loader.stop)
        atexit.register(self.physics.stop)



    def _shift_to_nearest(
        self,
        pts: np.ndarray,
        cam_pos: np.ndarray,
    ) -> np.ndarray:
        if pts.size == 0:
            return pts.astype(np.float32, copy=False)

        out = pts.astype(np.float32, copy=True)

        wx = float(self.world_size_x)
        wz = float(self.world_size_z)

        cx = float(cam_pos[0])
        cz = float(cam_pos[2])

        half_x = wx * 0.5
        half_z = wz * 0.5

        dx = out[:, 0] - cx
        out[:, 0] -= np.where(dx > half_x, wx, 0.0)
        out[:, 0] += np.where(dx < -half_x, wx, 0.0)

        dz = out[:, 2] - cz
        out[:, 2] -= np.where(dz > half_z, wz, 0.0)
        out[:, 2] += np.where(dz < -half_z, wz, 0.0)

        if self.chunk_manager.wrap_y:
            wy = float(self.world_size_y)
            cy = float(cam_pos[1])
            half_y = wy * 0.5

            dy = out[:, 1] - cy
            out[:, 1] -= np.where(dy > half_y, wy, 0.0)
            out[:, 1] += np.where(dy < -half_y, wy, 0.0)

        return out


    def _compute_visible(self, camera_like) -> tuple:
        pts = self.chunk_manager.visible_points(camera_like)

        if len(pts) == 0:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty, empty

        if self.chunk_manager.wrap:
            pts_f = self._shift_to_nearest(
                pts,
                camera_like.position,
            )
        else:
            pts_f = pts.astype(np.float32, copy=False)

        return (
            pts_f[:, 0].copy(),
            pts_f[:, 1].copy(),
            pts_f[:, 2].copy(),
        )


    def update_points(self, camera=None):
        if camera is None:
            camera = self.renderer.camera

        self._loader.submit(
            camera,
            world_version=self.chunk_manager.version,
        )

        data = self._loader.get_latest()

        if data is not None:
            self._fallback_xyz = data
            self._last_uploaded_version = self._loader.latest_version
            return data

        # Reuse the last frame's points while the worker thread catches up
        if self._fallback_xyz is not None:
            return self._fallback_xyz

        self._fallback_xyz = self._compute_visible(camera)
        return self._fallback_xyz



    def run(self):
        self._loader.start()
        self.physics.start()

        self._loader.submit(
            self.renderer.camera,
            world_version=self.chunk_manager.version,
        )

        data = self.update_points()

        try:
            self.renderer.run(
                data,
                update_callback=self.update_points,
            )
        finally:
            self.physics.stop()
            self._loader.stop()