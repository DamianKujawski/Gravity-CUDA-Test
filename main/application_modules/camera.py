import numpy as np


class Camera:
    def __init__(
        self,
        world_size_x: float | None = None,
        world_size_y: float | None = None,
        world_size_z: float | None = None,
        wrap: bool = True,
        wrap_y: bool = False,
    ):
        self.position = np.array([1.0, 0.0, -1.0], dtype=np.float32)
        self.yaw = -90.0
        self.pitch = 0.0
        self.move_speed = 222.0
        self.mouse_sensitivity = 0.12

        # World wrapping
        self.wrap = bool(wrap)
        self.wrap_y = bool(wrap_y)
        self.world_size_x = float(world_size_x) if world_size_x is not None else None
        self.world_size_y = float(world_size_y) if world_size_y is not None else None
        self.world_size_z = float(world_size_z) if world_size_z is not None else None

        # Track camera changes for caching
        self._version = 0


    def set_world_size(self, size_x: float, size_y: float, size_z: float) -> None:
        self.world_size_x = float(size_x)
        self.world_size_y = float(size_y)
        self.world_size_z = float(size_z)


    def _bump(self) -> None:
        self._version += 1


    def _wrap_position(self) -> None:
        if not self.wrap:
            return

        if self.world_size_x and self.world_size_x > 0:
            self.position[0] %= self.world_size_x
        if self.wrap_y and self.world_size_y and self.world_size_y > 0:
            self.position[1] %= self.world_size_y
        if self.world_size_z and self.world_size_z > 0:
            self.position[2] %= self.world_size_z


    def front(self):
        yaw = np.radians(self.yaw)
        pitch = np.radians(self.pitch)
        direction = np.array([
            np.cos(yaw) * np.cos(pitch),
            np.sin(pitch),
            np.sin(yaw) * np.cos(pitch),
        ], dtype=np.float32)
        norm = np.linalg.norm(direction)
        
        return direction / norm if norm else direction


    def look_at(self, target):
        target = np.asarray(target, dtype=np.float32)
        direction = target - self.position

        length = np.linalg.norm(direction)
        if length < 1e-6:
            return

        direction /= length

        self.yaw = float(np.degrees(
            np.arctan2(direction[2], direction[0])
        ))

        self.pitch = float(np.degrees(
            np.arcsin(np.clip(direction[1], -1.0, 1.0))
        ))
        self._bump()


    def rotate(self, dx, dy):
        self.yaw += float(dx) * self.mouse_sensitivity
        self.pitch -= float(dy) * self.mouse_sensitivity
        self.pitch = float(np.clip(self.pitch, -89.0, 89.0))
        self._bump()


    def move(self, forward, right, dt, vertical=0.0):
        front = self.front()

        # WASD for horizontal movement
        flat_front = np.array([front[0], 0.0, front[2]], dtype=np.float32)
        length = np.linalg.norm(flat_front)
        if length:
            flat_front /= length
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right_dir = np.cross(flat_front, world_up)
        length = np.linalg.norm(right_dir)
        if length:
            right_dir /= length
        direction = flat_front * float(forward) + right_dir * float(right)
        length = np.linalg.norm(direction)
        if length:
            direction /= length
        self.position += direction * self.move_speed * float(dt)

        # Space and Ctrl for vertical movement
        self.position += world_up * float(vertical) * self.move_speed * float(dt)

        self._wrap_position()
        self._bump()


    def view_matrix(self):
        eye = self.position
        front = self.front()
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(front, world_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, front)

        # OpenGL expects transpose=GL_TRUE for the matrix!
        view = np.eye(4, dtype=np.float32)
        view[0, :3] = right
        view[1, :3] = up
        view[2, :3] = -front
        view[0, 3] = -np.dot(right, eye)
        view[1, 3] = -np.dot(up, eye)
        view[2, 3] = np.dot(front, eye)
        
        return view


    def projection_matrix(self, width, height, fov=120.0, near=0.1, far=3000.0):
        aspect = float(width) / max(float(height), 1.0)
        f = 1.0 / np.tan(np.radians(fov) / 2.0)
        projection = np.zeros((4, 4), dtype=np.float32)
        projection[0, 0] = f / aspect
        projection[1, 1] = f
        projection[2, 2] = (far + near) / (near - far)
        projection[2, 3] = (2.0 * far * near) / (near - far)
        projection[3, 2] = -1.0
        
        return projection