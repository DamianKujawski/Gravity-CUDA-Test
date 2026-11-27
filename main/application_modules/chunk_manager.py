from __future__ import annotations

import time
import threading

import numpy as np



class ChunkManager:
    __slots__ = (
        "chunk_size",
        "chunk_shift",
        "chunks_x",
        "chunks_y",
        "chunks_z",
        "world_size_x",
        "world_size_y",
        "world_size_z",
        "view_distance",
        "view_distance_sq",
        "view_distance_chunks",
        "chunk_radius",
        "chunk_radius_sq",
        "tan_num",
        "chunks",
        "_last_log",
        "wrap",
        "wrap_y",
        "_out_buf",
        "_out_cap",
        "version",
        "_lock",
    )

    FRONT_SCALE = 1024  # Q10 fixed-point scale


    def __init__(
        self,
        chunk_size: int = 256,
        chunks_x: int = 64,
        chunks_y: int = 64,
        chunks_z: int = 64,
        view_distance: int = 1500,
        tan_num: int = 3,
        wrap: bool = True,
        wrap_y: bool = False,
        initial_out_cap: int = 512_000,
    ):
        chunk_size = int(chunk_size)
        if chunk_size <= 0 or (chunk_size & (chunk_size - 1)) != 0:
            raise ValueError("chunk_size must be a power of two (e.g. 128, 256, 512)")
        if chunks_x <= 0 or chunks_y <= 0 or chunks_z <= 0:
            raise ValueError("Chunk counts must be positive")
        if tan_num < 1:
            raise ValueError("tan_num must be >= 1")

        self.chunk_size = chunk_size
        self.chunk_shift = chunk_size.bit_length() - 1
        self.chunks_x = int(chunks_x)
        self.chunks_y = int(chunks_y)
        self.chunks_z = int(chunks_z)
        self.tan_num = int(tan_num)
        self.wrap = bool(wrap)
        self.wrap_y = bool(wrap_y)

        sh = self.chunk_shift
        self.world_size_x = self.chunks_x << sh
        self.world_size_y = self.chunks_y << sh
        self.world_size_z = self.chunks_z << sh

        r = int(view_distance)
        if r < 0:
            raise ValueError("view_distance must be >= 0")

        self.view_distance = r
        self.view_distance_sq = r * r

        self.chunk_radius = (self.chunk_size * 7) >> 3
        self.chunk_radius_sq = self.chunk_radius * self.chunk_radius

        extent = r + self.chunk_radius
        base_chunks = (extent + self.chunk_size - 1) >> sh
        self.view_distance_chunks = base_chunks * self.tan_num
        if self.view_distance_chunks < base_chunks:
            self.view_distance_chunks = base_chunks

        self.chunks: dict[tuple[int, int, int], np.ndarray] = {}
        self._last_log = 0.0

        self._out_cap = max(1024, int(initial_out_cap))
        self._out_buf = np.empty((self._out_cap, 3), dtype=np.uint32)

        self.version = 0
        self._lock = threading.RLock()


    def mark_modified(self) -> None:
        self.version += 1


    @staticmethod
    def _mod(a: int, m: int) -> int:
        return a % m if m else a


    @staticmethod
    def _shortest_delta(a: int, b: int, size: int) -> int:
        if size <= 0:
            return a - b
        d = (a - b) % size
        if d > size // 2:
            d -= size
        return d


    def _ensure_out_cap(self, needed: int) -> None:
        if needed <= self._out_cap:
            return
        new_cap = max(needed, self._out_cap * 2)
        self._out_buf = np.empty((new_cap, 3), dtype=np.uint32)
        self._out_cap = new_cap


    def set_points(self, points: np.ndarray) -> None:
        with self._lock:
            pts = np.asarray(points)
            if pts.ndim != 2 or pts.shape[1] != 3:
                raise ValueError("points must have shape (N, 3)")
            if pts.dtype != np.uint32:
                pts = pts.astype(np.uint32, copy=False)

            shift = self.chunk_shift
            cx = (pts[:, 0] >> shift).astype(np.int32)
            cy = (pts[:, 1] >> shift).astype(np.int32)
            cz = (pts[:, 2] >> shift).astype(np.int32)

            valid = (
                (cx >= 0) & (cx < self.chunks_x)
                & (cy >= 0) & (cy < self.chunks_y)
                & (cz >= 0) & (cz < self.chunks_z)
            )
            if not np.any(valid):
                self.chunks = {}
                self.mark_modified()
                return
            if not np.all(valid):
                pts = pts[valid]
                cx = cx[valid]
                cy = cy[valid]
                cz = cz[valid]

            keys = (
                (cx.astype(np.int64) * self.chunks_y + cy.astype(np.int64))
                * self.chunks_z
                + cz.astype(np.int64)
            )
            order = np.argsort(keys, kind="mergesort")
            pts = pts[order]
            keys = keys[order]

            unique, starts, counts = np.unique(
                keys, return_index=True, return_counts=True
            )

            plane = self.chunks_y * self.chunks_z
            chunks: dict[tuple[int, int, int], np.ndarray] = {}
            for key, start, count in zip(unique, starts, counts):
                k = int(key)
                cx_k = k // plane
                rem = k - cx_k * plane
                cy_k = rem // self.chunks_z
                cz_k = rem - cy_k * self.chunks_z
                chunks[(cx_k, cy_k, cz_k)] = pts[start : start + count]

            self.chunks = chunks
            self.mark_modified()


    def visible_points(self, camera) -> np.ndarray:
        with self._lock:
            t0 = time.perf_counter()

            cam_x = int(camera.position[0])
            cam_y = int(camera.position[1])
            cam_z = int(camera.position[2])

            if self.wrap:
                cam_x = self._mod(cam_x, self.world_size_x)
                cam_z = self._mod(cam_z, self.world_size_z)
                if self.wrap_y:
                    cam_y = self._mod(cam_y, self.world_size_y)
                else:
                    if cam_y < 0:
                        cam_y = 0
                    elif cam_y >= self.world_size_y:
                        cam_y = self.world_size_y - 1
            else:
                if cam_x < 0:
                    cam_x = 0
                if cam_y < 0:
                    cam_y = 0
                if cam_z < 0:
                    cam_z = 0

            # Use fixed-point math for the culling tests
            front = camera.front()
            fx = int(front[0] * self.FRONT_SCALE)
            fy = int(front[1] * self.FRONT_SCALE)
            fz = int(front[2] * self.FRONT_SCALE)

            shift = self.chunk_shift
            half_size = self.chunk_size >> 1
            r_c = self.view_distance_chunks
            tan_num = self.tan_num

            max_depth_chunks = (self.view_distance + self.chunk_size - 1) >> shift
            if max_depth_chunks < 1:
                max_depth_chunks = 1

            cam_cx = cam_x >> shift
            cam_cy = cam_y >> shift
            cam_cz = cam_z >> shift

            if self.wrap:
                cam_cx = self._mod(cam_cx, self.chunks_x)
                cam_cz = self._mod(cam_cz, self.chunks_z)
                if self.wrap_y:
                    cam_cy = self._mod(cam_cy, self.chunks_y)

            get = self.chunks.get
            checked = 0
            culled_fov = 0
            culled_back = 0
            out_idx = 0

            # Search chunks around the camera
            for ox in range(-r_c, r_c + 1):
                if self.wrap:
                    cx = self._mod(cam_cx + ox, self.chunks_x)
                else:
                    cx = cam_cx + ox
                    if cx < 0 or cx >= self.chunks_x:
                        continue

                # Use the shortest distance across wrapped world edges
                center_x = (cx << shift) + half_size
                if self.wrap:
                    dx = self._shortest_delta(center_x, cam_x, self.world_size_x)
                else:
                    dx = center_x - cam_x
                dx_sq = dx * dx

                for oy in range(-r_c, r_c + 1):
                    if self.wrap and self.wrap_y:
                        cy = self._mod(cam_cy + oy, self.chunks_y)
                    else:
                        cy = cam_cy + oy
                        if cy < 0 or cy >= self.chunks_y:
                            continue

                    center_y = (cy << shift) + half_size
                    if self.wrap and self.wrap_y:
                        dy = self._shortest_delta(center_y, cam_y, self.world_size_y)
                    else:
                        dy = center_y - cam_y
                    dy_sq = dy * dy
                    base_sq = dx_sq + dy_sq

                    for oz in range(-r_c, r_c + 1):
                        if self.wrap:
                            cz = self._mod(cam_cz + oz, self.chunks_z)
                        else:
                            cz = cam_cz + oz
                            if cz < 0 or cz >= self.chunks_z:
                                continue

                        pts = get((cx, cy, cz))
                        if pts is None:
                            continue
                        checked += 1

                        center_z = (cz << shift) + half_size
                        if self.wrap:
                            dz = self._shortest_delta(center_z, cam_z, self.world_size_z)
                        else:
                            dz = center_z - cam_z
                        dist_sq = base_sq + dz * dz

                        # Skip chunks behind the camera
                        dot = dx * fx + dy * fy + dz * fz
                        if dot < 0:
                            culled_back += 1
                            continue

                        depth_world = dot >> 10
                        if depth_world < 0:
                            culled_back += 1
                            continue

                        # Skip the depth and side checks
                        if dist_sq > self.chunk_radius_sq:
                            depth_chunks = depth_world >> shift
                            if depth_chunks > max_depth_chunks:
                                culled_fov += 1
                                continue

                            # Chunks at the edge of the view
                            allowed_world = depth_world * tan_num + half_size
                            max_half = (max_depth_chunks << shift) * tan_num + half_size
                            if allowed_world > max_half:
                                allowed_world = max_half

                            depth_sq = depth_world * depth_world
                            lat_sq = dist_sq - depth_sq
                            if lat_sq > allowed_world * allowed_world:
                                culled_fov += 1
                                continue

                        # Reuse the output buffer to avoid allocating a new array each frame
                        n = len(pts)
                        needed = out_idx + n
                        if needed > self._out_cap:
                            self._ensure_out_cap(needed)
                        self._out_buf[out_idx : out_idx + n] = pts
                        out_idx = needed

            t1 = time.perf_counter()

            result = self._out_buf[:out_idx]


            if t1 - self._last_log > 0.5:
                self._last_log = t1
                wrap_str = "WRAP" if self.wrap else "NO-WRAP"
                print(
                    f"[fov-cam] {wrap_str} tan={tan_num}  checked={checked:4d}  "
                    f"fov_cull={culled_fov:3d}  back={culled_back:3d}  "
                    f"visible_chunks={checked - culled_fov - culled_back:3d}  "
                    f"points={out_idx:6d}  "
                    f"cull={(t1 - t0) * 1000:5.1f} ms"
                )

            return result


    def stats(self) -> dict:
        return {
            "world_origin": (0, 0, 0),
            "world_size": (
                self.world_size_x,
                self.world_size_y,
                self.world_size_z,
            ),
            "chunk_size": self.chunk_size,
            "chunk_shift": self.chunk_shift,
            "grid": (self.chunks_x, self.chunks_y, self.chunks_z),
            "world_chunks": self.chunks_x * self.chunks_y * self.chunks_z,
            "allocated_chunks": len(self.chunks),
            "stored_points": sum(len(p) for p in self.chunks.values()),
            "view_distance": self.view_distance,
            "view_distance_chunks": self.view_distance_chunks,
            "tan_num": self.tan_num,
            "wrap": self.wrap,
            "wrap_y": self.wrap_y,
            "out_cap": self._out_cap,
            "cull": "fov_camera_aligned_wide" + ("_wrap" if self.wrap else ""),
            "dtype": "uint32",
            "version": self.version,
        }