from __future__ import annotations

import numpy as np



class Engine:
    def __init__(
        self,
        point_count: int = 1_000_000,
        world_size_x: int = 16_384,
        world_size_y: int = 16_384,
        world_size_z: int = 16_384,
    ):
        self.point_count = int(point_count)
        self.world_size_x = int(world_size_x)
        self.world_size_y = int(world_size_y)
        self.world_size_z = int(world_size_z)


    def run(self) -> np.ndarray:
        
        # Fixed seed for repeatable results
        rng = np.random.default_rng(42)
        n = self.point_count

        # Unsigned XYZ coordinates within the world bounds
        x = rng.integers(0, self.world_size_x, size=n, dtype=np.uint32)
        y = rng.integers(0, self.world_size_y, size=n, dtype=np.uint32)
        z = rng.integers(0, self.world_size_z, size=n, dtype=np.uint32)

        return np.stack([x, y, z], axis=1)