# Gravity (CUDA) Test

A 3D simulation of a cosmic explosion. CUDA is used to simulate individual particles on the GPU, while OpenGL handles real-time rendering.

## Controls

- **W / S** — move forward / backward
- **A / D** — move left / right
- **Mouse** — rotate camera
- **ESC** — close window

## Demo

[![Watch presentation video 1](https://img.youtube.com/vi/E7NBFxULg2I/hqdefault.jpg)](https://www.youtube.com/watch?v=E7NBFxULg2I)

## Run

```bat
run.bat
```

The run.bat script automatically checks and repairs the virtual environment, installs missing dependencies, validates CUDA and starts the application.

## Features

- FPS camera with view and perspective matrices.
- WASD and mouse controls using GLFW.
- 3D point cloud rendering with XYZ coordinates.
- GPU computations using CuPy.
- Bloom effect.

The renderer currently transfers CuPy data to CPU memory using `.get()`.

## INSTALL

```bat
python -m pip install -U pip
python -m pip install "cupy-cuda13x[ctk]"
python -m pip install numpy glfw PyOpenGL Pillow
```

Requires a CUDA 13-compatible NVIDIA GPU and driver.



## TEST

```bat
nvidia-smi
```

```bat
python -c "import cupy as cp; x=cp.arange(1000000,dtype=cp.float32); s=cp.sum(x); cp.cuda.Stream.null.synchronize(); print('GPU:',cp.cuda.runtime.getDeviceProperties(0)['name'].decode()); print('Sum:',float(s.get())); print('CUDA runtime:',cp.cuda.runtime.runtimeGetVersion())"
```
