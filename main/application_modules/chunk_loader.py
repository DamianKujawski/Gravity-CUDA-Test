from __future__ import annotations

import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np


class ChunkLoader:
    def __init__(
        self,
        compute_fn: Callable[[object], Tuple[np.ndarray, np.ndarray, np.ndarray]],
        poll_hz: float = 120.0,
    ):
        self._compute_fn = compute_fn
        self._poll_interval = 1.0 / max(poll_hz, 1.0)

        self._lock = threading.Lock()
        self._camera_snapshot = None
        self._camera_version = -1
        self._world_version = -1

        # Double buffering
        self._buffers: list[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = [None, None]
        self._ready_index = -1
        self._write_index = 0

        self._latest_version = -1
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Performance stats
        self.last_compute_ms = 0.0
        self.frames_produced = 0


    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._worker,
            name="ChunkLoader",
            daemon=True,
        )
        self._thread.start()


    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


    def submit(self, camera, world_version: int = 0) -> None:
        snap = _CameraSnapshot.from_camera(camera)
        with self._lock:
            self._camera_snapshot = snap
            self._camera_version = camera._version
            self._world_version = int(world_version)


    # Kept for backward compatibility
    def submit_camera(self, camera) -> None:
        self.submit(camera, world_version=0)


    def get_latest(self) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        with self._lock:
            idx = self._ready_index
            if idx < 0:
                return None
            return self._buffers[idx]


    def has_new_data(self, last_seen_version: int) -> bool:
        with self._lock:
            return self._latest_version > last_seen_version


    @property
    def latest_version(self) -> int:
        with self._lock:
            return self._latest_version


    def _worker(self) -> None:
        last_processed_cam = -1
        last_processed_world = -1

        while self._running:
            with self._lock:
                snap = self._camera_snapshot
                cam_ver = self._camera_version
                world_ver = self._world_version

            
            if (    # Skip if neither the camera nor the world has changed
                snap is None
                or (cam_ver == last_processed_cam and world_ver == last_processed_world)
            ):
                time.sleep(self._poll_interval)
                continue

            t0 = time.perf_counter()
            try:
                result = self._compute_fn(snap)
            except Exception as e:
                print(f"[ChunkLoader] Error: {e}")
                time.sleep(self._poll_interval)
                continue
            t1 = time.perf_counter()

            self.last_compute_ms = (t1 - t0) * 1000.0
            self.frames_produced += 1

            combined = (cam_ver << 32) | (world_ver & 0xFFFFFFFF)

            with self._lock:
                w = self._write_index
                self._buffers[w] = result
                self._ready_index = w
                self._write_index = 1 - w
                self._latest_version = combined

            last_processed_cam = cam_ver
            last_processed_world = world_ver

            # Avoid unnecessary CPU load!
            time.sleep(0.0005)



class _CameraSnapshot:
    # Keep a separate camera state for the worker thread
    __slots__ = ("position", "yaw", "pitch", "_version")


    def __init__(self, position, yaw, pitch, version):
        self.position = np.array(position, dtype=np.float32, copy=True)
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self._version = int(version)


    @classmethod
    def from_camera(cls, camera) -> "_CameraSnapshot":
        return cls(
            camera.position,
            camera.yaw,
            camera.pitch,
            camera._version,
        )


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