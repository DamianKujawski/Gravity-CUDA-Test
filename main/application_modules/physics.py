from __future__ import annotations

import time
import threading
import numpy as np



try:
    import cupy as cp
    _GPU = True
except ImportError:
    cp = np
    _GPU = False


# Physics model based on version 1.2.7
class Physics:
    def __init__(
        self,
        chunk_manager,
        interval: float = 0.016,
        origin=None,
        speed_min: float = 8.0,
        speed_max: float = 45.0,
        batch_size: int = 5000,
        attraction: bool = True,
        G_local: float = 18.0,
        G_global: float = 0.4,
        softening: float = 10.0,
        samples: int = 48,
        cell_size: float = 64.0,
        max_accel: float = 120.0,
        damping: float = 0.08,
        repel_radius: float = 8.0,
        repel_strength: float = 60.0,
        rotation_strength: float = 12.0,
        rotation_axis=(0.0, 0.0, 1.0),
        rotation_randomness: float = 0.15,
        orbital_motion: bool = True,
        orbital_strength: float = 0.25,
        orbital_response: float = 0.20,
        orbital_min_mass: float = 8.0,
        orbital_min_radius: float | None = None,
        seed: int | None = None,
    ):
        self.cm = chunk_manager
        self.use_gpu = _GPU

        # Use the module-level random functions for CuPy compatibility
        self._rng = None if self.use_gpu else np.random.default_rng(seed)

        if self.use_gpu and seed is not None:
            cp.random.seed(seed)

        self.interval = max(1e-5, float(interval))
        self.speed_min = float(speed_min)
        self.speed_max = max(self.speed_min, float(speed_max))
        self.batch_size = max(1, int(batch_size))

        self.attraction = bool(attraction)
        self.G_local = max(0.0, float(G_local))
        self.G_global = max(0.0, float(G_global))
        self.softening = max(0.01, float(softening))
        self.samples = max(0, int(samples))
        self.cell_size = max(1.0, float(cell_size))
        self.max_accel = max(0.0, float(max_accel))
        self.damping = max(0.0, float(damping))

        self.repel_radius = max(0.0, float(repel_radius))
        self.repel_strength = max(0.0, float(repel_strength))

        self.rotation_strength = float(rotation_strength)
        self.rotation_randomness = max(
            0.0, float(rotation_randomness)
        )

        self.orbital_motion = bool(orbital_motion)
        self.orbital_strength = max(0.0, float(orbital_strength))
        self.orbital_response = max(0.0, float(orbital_response))
        self.orbital_min_mass = max(0.0, float(orbital_min_mass))
        self.orbital_min_radius = (
            max(self.cell_size, float(orbital_min_radius))
            if orbital_min_radius is not None
            else self.cell_size * 2.0
        )

        wx = int(self.cm.world_size_x)
        wy = int(self.cm.world_size_y)
        wz = int(self.cm.world_size_z)

        if min(wx, wy, wz) <= 0:
            raise ValueError("World dimensions must be positive!")

        if origin is None:
            origin = (wx // 2, wy // 2, wz // 2)

        self.origin = cp.asarray(origin, dtype=cp.float32)

        axis = cp.asarray(rotation_axis, dtype=cp.float32)
        axis_len = float(cp.linalg.norm(axis).item())

        if axis_len < 1e-8:
            axis = cp.asarray((0.0, 0.0, 1.0), dtype=cp.float32)
        else:
            axis = axis / axis_len

        self.rotation_axis = axis

        self.grid_nx = max(1, int(np.ceil(wx / self.cell_size)))
        self.grid_ny = max(1, int(np.ceil(wy / self.cell_size)))
        self.grid_nz = max(1, int(np.ceil(wz / self.cell_size)))

        self._com = None
        self._mass = None
        self._positions = None
        self.velocities = None
        self._step_count = 0

        self._running = False
        self._thread = None
        self._lock = threading.Lock()

        if self.use_gpu:
            try:
                props = cp.cuda.runtime.getDeviceProperties(
                    cp.cuda.Device().id
                )
                name = props["name"]
                if isinstance(name, bytes):
                    name = name.decode()
                print(f"[Physics] GPU ON ({name})")
            except Exception:
                print("[Physics] GPU ON (CuPy)")
        else:
            print("[Physics] CuPy not found - using CPU (NumPy)")

    def _uniform(self, low, high, size):
        if self.use_gpu:
            return cp.random.uniform(low, high, size=size).astype(
                cp.float32
            )
        return self._rng.uniform(low, high, size=size).astype(
            np.float32
        )

    def _standard_normal(self, size):
        if self.use_gpu:
            return cp.random.standard_normal(size).astype(cp.float32)
        return self._rng.standard_normal(size).astype(np.float32)

    def _choice(self, n, size):
        size = min(int(size), int(n))

        if self.use_gpu:
            return cp.random.choice(
                n, size=size, replace=False
            )
        return self._rng.choice(
            n, size=size, replace=False
        )

    def start(self) -> None:
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._worker,
            name="Physics",
            daemon=True,
        )
        self._thread.start()
        print("[Physics] Physics thread started")

    def stop(self) -> None:
        self._running = False

        thread = self._thread
        if thread is not None:
            if thread is not threading.current_thread():
                thread.join(timeout=2.0)
            if not thread.is_alive():
                self._thread = None

        print("[Physics] Physics thread stop requested")

    def _worker(self) -> None:
        next_step = time.perf_counter()

        while self._running:
            now = time.perf_counter()

            if now < next_step:
                time.sleep(min(0.001, next_step - now))
                continue

            dt = min(
                max(now - (next_step - self.interval), 1e-5),
                self.interval * 2.0,
            )

            next_step += self.interval

            if now - next_step > self.interval * 4:
                next_step = now + self.interval

            try:
                self.step(dt)
            except Exception as exc:
                print(f"[Physics] Error in step: {exc}")
                time.sleep(0.05)

    def explode(self, n_points: int) -> np.ndarray:
        n_points = max(0, int(n_points))

        with self._lock:
            if n_points == 0:
                self._positions = cp.empty((0, 3), dtype=cp.float32)
                self.velocities = cp.empty((0, 3), dtype=cp.float32)
                self._com = None
                self._mass = None
                return np.empty((0, 3), dtype=np.uint32)

            # Flat / Spherical explosion
            plane = "3D"  # "XY", "XZ", "YZ", "3D"

            phi = self._uniform(
                0.0, 2.0 * np.pi, n_points
            )

            c = cp.cos(phi)
            s = cp.sin(phi)
            zero = cp.zeros_like(phi)

            if plane == "XY":
                directions = cp.stack(
                    (c, s, zero),
                    axis=1,
                )

            elif plane == "XZ":
                directions = cp.stack(
                    (c, zero, s),
                    axis=1,
                )

            elif plane == "YZ":
                directions = cp.stack(
                    (zero, c, s),
                    axis=1,
                )

            elif plane == "3D":
            # Uniform sampling on a sphere: cos(theta) in [-1, 1], sin(theta) = sqrt(1 - cos^2(theta))
                costheta = self._uniform(
                    -1.0, 1.0, n_points
                )

                sintheta = cp.sqrt(
                    cp.maximum(0.0, 1.0 - costheta * costheta)
                )

                directions = cp.stack(
                    (
                        sintheta * c,
                        sintheta * s,
                        costheta,
                    ),
                    axis=1,
                )

            else:
                raise ValueError(
                    f"Unknown explosion plane: {plane}"
                )

            speeds = self._uniform(
                self.speed_min,
                self.speed_max,
                n_points,
            )

            velocities = directions * speeds[:, None]

            speeds = self._uniform(
                self.speed_min,
                self.speed_max,
                n_points,
            )
            velocities = directions * speeds[:, None]

            # Explosion initial spin
            axis = cp.broadcast_to(
                self.rotation_axis, directions.shape
            )
            tangent = cp.cross(axis, directions)
            tangent_len = cp.linalg.norm(
                tangent, axis=1, keepdims=True
            )

            # Use another axis when the direction is parallel to the rotation axis
            fallback_axis = cp.zeros_like(directions)
            fallback_axis[:, 1] = 1.0
            fallback = cp.cross(fallback_axis, directions)

            fallback2_axis = cp.zeros_like(directions)
            fallback2_axis[:, 0] = 1.0
            fallback2 = cp.cross(fallback2_axis, directions)

            fallback_len = cp.linalg.norm(
                fallback, axis=1, keepdims=True
            )
            fallback = cp.where(
                fallback_len > 1e-6, fallback, fallback2
            )

            tangent = cp.where(
                tangent_len > 1e-6, tangent, fallback
            )
            tangent /= cp.maximum(
                cp.linalg.norm(tangent, axis=1, keepdims=True),
                1e-6,
            )

            spin_variation = (
                1.0
                + self._standard_normal(n_points)
                * self.rotation_randomness
            )

            velocities += tangent * (
                self.rotation_strength * spin_variation
            )[:, None]

            self.velocities = velocities
            self._positions = cp.broadcast_to(
                self.origin, (n_points, 3)
            ).astype(cp.float32).copy()

            self._com = None
            self._mass = None
            self._step_count = 0

            origin_cpu = (
                cp.asnumpy(self.origin)
                if self.use_gpu
                else np.asarray(self.origin)
            )

            pts = np.empty((n_points, 3), dtype=np.uint32)
            pts[:, 0] = int(origin_cpu[0]) % int(
                self.cm.world_size_x
            )
            pts[:, 1] = int(origin_cpu[1]) % int(
                self.cm.world_size_y
            )
            pts[:, 2] = int(origin_cpu[2]) % int(
                self.cm.world_size_z
            )

            speed_norm = cp.linalg.norm(
                self.velocities, axis=1
            )
            mean_speed = float(speed_norm.mean().item())
            max_speed = float(speed_norm.max().item())

            print(
                f"[Physics] Created {n_points:,} particles | "
                f"mean speed={mean_speed:.2f} | "
                f"max speed={max_speed:.2f}"
            )

            return pts

    def step(self, dt: float | None = None) -> None:
        if self._positions is None or self.velocities is None:
            return

        dt = self.interval if dt is None else float(dt)
        if dt <= 0.0:
            return

        with self._lock:
            n = int(self._positions.shape[0])
            if n == 0:
                return

            wx = float(self.cm.world_size_x)
            wy = float(self.cm.world_size_y)
            wz = float(self.cm.world_size_z)

            need_grid = (
                self.attraction
                or (
                    self.orbital_motion
                    and self.orbital_strength > 0.0
                )
            )

            if need_grid and n > 1:
                self._build_com_grid(wx, wy, wz)

                for start in range(0, n, self.batch_size):
                    end = min(start + self.batch_size, n)
                    self._apply_forces(
                        start, end, dt, wx, wy, wz
                    )

            # Euler position integration: x(t + dt) = x(t) + v * dt
            self._positions += self.velocities * dt

            # Wrap particles across all three world boundaries
            self._positions[:, 0] %= wx
            self._positions[:, 1] %= wy
            self._positions[:, 2] %= wz

            if self.damping > 0.0:
                factor = float(np.exp(-self.damping * dt))
                self.velocities *= factor

            # Copy particle positions to CPU memory for the chunk manager
            if self.use_gpu:
                pts = self._positions.astype(cp.uint32).get()
            else:
                pts = self._positions.astype(np.uint32)

            self.cm.set_points(pts)
            self._step_count += 1

    def _build_com_grid(
        self, wx: float, wy: float, wz: float
    ) -> None:
        pos = self._positions
        cs = self.cell_size

        ix = cp.clip(
            cp.floor(pos[:, 0] / cs).astype(cp.int32),
            0, self.grid_nx - 1,
        )
        iy = cp.clip(
            cp.floor(pos[:, 1] / cs).astype(cp.int32),
            0, self.grid_ny - 1,
        )
        iz = cp.clip(
            cp.floor(pos[:, 2] / cs).astype(cp.int32),
            0, self.grid_nz - 1,
        )

        flat = (
            (ix * self.grid_ny + iy) * self.grid_nz + iz
        )
        n_cells = self.grid_nx * self.grid_ny * self.grid_nz

        # Treat each particle as one unit of mass
        mass = cp.bincount(
            flat, minlength=n_cells
        ).astype(cp.float32)

        sum_x = cp.bincount(
            flat, weights=pos[:, 0], minlength=n_cells
        ).astype(cp.float32)
        sum_y = cp.bincount(
            flat, weights=pos[:, 1], minlength=n_cells
        ).astype(cp.float32)
        sum_z = cp.bincount(
            flat, weights=pos[:, 2], minlength=n_cells
        ).astype(cp.float32)

        # Division by zero
        mass_safe = cp.maximum(mass, 1e-8)

        com = cp.stack( # Center of mass per cell: 
            (           # sum(Mi * Ri) / sum(Mi) with Mi = 1 (center of mass equation)
                sum_x / mass_safe,
                sum_y / mass_safe,
                sum_z / mass_safe,
            ),
            axis=1,
        )

        self._mass = mass.reshape(
            self.grid_nx, self.grid_ny, self.grid_nz
        )
        self._com = com.reshape(
            self.grid_nx, self.grid_ny, self.grid_nz, 3
        )

    def _apply_forces(
        self,
        start: int,
        end: int,
        dt: float,
        wx: float,
        wy: float,
        wz: float,
    ) -> None:
        batch = self._positions[start:end]
        vel = self.velocities
        B = end - start

        if B <= 0:
            return

        accel = cp.zeros((B, 3), dtype=cp.float32)

        local_mass = cp.zeros(B, dtype=cp.float32)
        local_weighted_com = cp.zeros(
            (B, 3), dtype=cp.float32
        )

        cs = self.cell_size
        nx, ny, nz = (
            self.grid_nx,
            self.grid_ny,
            self.grid_nz,
        )
        soft2 = self.softening ** 2
        rr = self.repel_radius
        rs = self.repel_strength

        ix = cp.floor(batch[:, 0] / cs).astype(cp.int32)
        iy = cp.floor(batch[:, 1] / cs).astype(cp.int32)
        iz = cp.floor(batch[:, 2] / cs).astype(cp.int32)

        # Local forces from the 27 neighboring cells
        if self.attraction or (rr > 0.0 and rs > 0.0):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        cx = (ix + dx) % nx
                        cy = (iy + dy) % ny
                        cz = (iz + dz) % nz

                        com = self._com[cx, cy, cz]
                        mass = self._mass[cx, cy, cz]
                        mask = mass > 0.5

                        valid_mass = cp.where(
                            mask, mass, 0.0
                        )

                        local_weighted_com += (
                            com * valid_mass[:, None]
                        )
                        local_mass += valid_mass

                        # Shortest distance across the wrapped world
                        diff = com - batch
                        diff[:, 0] -= wx * cp.round(
                            diff[:, 0] / wx
                        )
                        diff[:, 1] -= wy * cp.round(
                            diff[:, 1] / wy
                        )
                        diff[:, 2] -= wz * cp.round(
                            diff[:, 2] / wz
                        )

                        # Gravity softening: r_soft^2 = r^2 + eps^2
                        dist_sq = (
                            cp.sum(diff * diff, axis=1) + soft2
                        )
                        dist = cp.sqrt(dist_sq)

                        force = cp.zeros_like(diff)

                        if self.attraction and self.G_local > 0.0:
                            force += diff * (
                                self.G_local * mass
                                / (dist_sq * dist)
                            )[:, None]

                        # Linear spring repulsion: Frep = -Dhat * Krep * max(0, Rrep - D)
                        if rr > 0.0 and rs > 0.0:
                            too_close = dist < rr
                            away = -diff / (
                                dist[:, None] + 1e-8
                            )
                            spring = (
                                cp.maximum(rr - dist, 0.0) * rs
                            )
                            repel = away * spring[:, None]
                            force = cp.where(
                                too_close[:, None],
                                force + repel,
                                force,
                            )

                        accel += cp.where(
                            mask[:, None], force, 0.0
                        )

        # Orbital motion around the local center of mass
        if (
            self.orbital_motion
            and self.orbital_strength > 0.0
        ):
            safe_mass = cp.maximum(local_mass, 1e-8)
            local_com = (
                local_weighted_com / safe_mass[:, None]
            )

            radial = batch - local_com
            radial[:, 0] -= wx * cp.round(radial[:, 0] / wx)
            radial[:, 1] -= wy * cp.round(radial[:, 1] / wy)
            radial[:, 2] -= wz * cp.round(radial[:, 2] / wz)

            radius = cp.linalg.norm(
                radial, axis=1, keepdims=True
            )
            radial_dir = radial / cp.maximum(radius, 1e-6)

            # Radial from tangential motion separation
            current_velocity = vel[start:end]
            radial_speed = cp.sum(
                current_velocity * radial_dir,
                axis=1,
                keepdims=True,
            )
            tangent_velocity = (
                current_velocity - radial_speed * radial_dir
            )

            angular_momentum = cp.cross(
                radial, tangent_velocity
            )
            angular_len = cp.linalg.norm(
                angular_momentum, axis=1, keepdims=True
            )
            angular_axis = angular_momentum / cp.maximum(
                angular_len, 1e-6
            )

            tangent = cp.cross(angular_axis, radial_dir)
            tangent_len = cp.linalg.norm(
                tangent, axis=1, keepdims=True
            )
            tangent /= cp.maximum(tangent_len, 1e-6)

            # Keep the current direction of rotation
            sign = cp.where(
                cp.sum(
                    tangent * tangent_velocity,
                    axis=1,
                    keepdims=True,
                ) < 0.0,
                -1.0,
                1.0,
            )
            tangent *= sign

            orbital_speed = cp.sqrt(
                self.G_local * safe_mass[:, None]
                / cp.maximum(radius, self.softening)
            )
            orbital_speed *= self.orbital_strength
            orbital_speed = cp.minimum(
                orbital_speed, self.speed_max * 1.5
            )

            target_tangent = tangent * orbital_speed

            orbital_accel = (
                target_tangent - tangent_velocity
            ) * self.orbital_response

            valid = (
                (local_mass >= self.orbital_min_mass)
                & (
                    radius[:, 0]
                    >= self.orbital_min_radius
                )
                & (angular_len[:, 0] > 1e-4)
            )

            accel += cp.where(
                valid[:, None], orbital_accel, 0.0
            )

        # Forces with a random samples of particles
        use_samples = (
            self.samples > 0
            and (
                self.G_global > 0.0
                or (rr > 0.0 and rs > 0.0)
            )
        )

        if use_samples:
            n = int(self._positions.shape[0])
            S = min(self.samples, n)

            others_idx = self._choice(n, S)
            others = self._positions[others_idx]

            diff = others[None, :, :] - batch[:, None, :]
            diff[..., 0] -= wx * cp.round(
                diff[..., 0] / wx
            )
            diff[..., 1] -= wy * cp.round(
                diff[..., 1] / wy
            )
            diff[..., 2] -= wz * cp.round(
                diff[..., 2] / wz
            )

            dist_sq = (
                cp.sum(diff * diff, axis=2) + soft2
            )
            dist = cp.sqrt(dist_sq)

            force = cp.zeros_like(diff)

            if self.G_global > 0.0:
                force += diff * (
                    self.G_global / (dist_sq * dist)
                )[..., None]

            if rr > 0.0 and rs > 0.0:
                too_close = dist < rr
                away = -diff / (dist[..., None] + 1e-8)
                spring = cp.maximum(rr - dist, 0.0) * rs
                repel = away * spring[..., None]
                force = cp.where(
                    too_close[..., None],
                    force + repel,
                    force,
                )

            accel += force.sum(axis=1) / max(1, S)

        # Limit acceleration to keep the simulation stable!
        accel_len = cp.linalg.norm(
            accel, axis=1, keepdims=True
        )

        if self.max_accel > 0.0:
            scale = cp.minimum(
                1.0,
                self.max_accel / (accel_len + 1e-8),
            )
            accel *= scale

        vel[start:end] += accel * dt
