import ctypes
import time
from pathlib import Path

import numpy as np
import glfw
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
from PIL import Image

from main.application_modules.camera import Camera


POINT_VERTEX = """#version 330 core
layout(location = 0) in vec3 a_position;

uniform mat4 u_view;
uniform mat4 u_projection;

out float v_brightness;

void main() {
    vec4 p = u_view * vec4(a_position, 1.0);
    gl_Position = u_projection * p;

    // Distance along the camera view axis
    float dist = max(-p.z, 0.1);

    float size = 1200.0 / dist;
    gl_PointSize = clamp(size, 4.0, 100.0);

    // Fade particles with distance
    float distanceFade = exp(-dist * 0.0012);

    v_brightness = 0.015 + 0.985 * distanceFade;

    v_brightness = max(v_brightness, 0.00015);
}
"""


POINT_FRAGMENT = """#version 330 core

in float v_brightness;
out vec4 fragColor;

void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);

    if (r2 > 1.0)
        discard;

    // Three layers of glow
    float outerGlow = exp(-r2 * 2.4);
    float blueGlow  = exp(-r2 * 6.5);
    float core      = exp(-r2 * 32.0);

    vec3 color =
          vec3(0.025, 0.08, 0.35) * outerGlow * 0.35
        + vec3(0.10, 0.35, 0.85)  * blueGlow  * 0.70
        + vec3(0.65, 0.82, 1.00)  * core      * 1.10;

    float brightness = clamp(v_brightness, 0.015, 1.0);

    // Make overlapping particles glow more strongly
    vec3 finalColor = color * brightness * 1.8;

    float alpha = clamp(
        outerGlow * 0.12
        + blueGlow * 0.18
        + core * 0.35,
        0.0,
        1.0
    );

    fragColor = vec4(finalColor, alpha * brightness);
}

"""


# Draw the scaled scene to the screen
BLIT_VERTEX = """#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
out vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""


BLIT_FRAGMENT = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
void main() {
    fragColor = texture(u_tex, v_uv);
}
"""


# Bloom shaders
BRIGHT_FRAGMENT = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform float u_threshold;
void main() {
    vec3 c = texture(u_tex, v_uv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    // Smooth transition around the brightness threshold
    float soft = 0.5;
    float knee = u_threshold * soft;
    float softThreshold = u_threshold - knee;
    float contribution = max(lum - softThreshold, 0.0);
    contribution = contribution * contribution / (4.0 * knee + 0.0001);
    float t = max(contribution, lum - u_threshold) / max(lum, 0.0001);
    fragColor = vec4(c * t, 1.0);
}
"""


BLUR_FRAGMENT = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
uniform vec2 u_direction;   // Horizontal or vertical texel step
void main() {
    // 9-tap Gaussian blur (sigma 2)
    float weights[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 result = texture(u_tex, v_uv).rgb * weights[0];
    for (int i = 1; i < 5; ++i) {
        vec2 off = u_direction * float(i);
        result += texture(u_tex, v_uv + off).rgb * weights[i];
        result += texture(u_tex, v_uv - off).rgb * weights[i];
    }
    fragColor = vec4(result, 1.0);
}
"""


COMPOSITE_FRAGMENT = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_bloom_strength;
void main() {
    vec3 scene = texture(u_scene, v_uv).rgb;
    vec3 bloom = texture(u_bloom, v_uv).rgb;
    vec3 color = scene + bloom * u_bloom_strength;
    // Compress bright colors without a hard cutoff
    color = color / (1.0 + color * 0.15);
    fragColor = vec4(color, 1.0);
}
"""


HELMET_VERTEX = """#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
out vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""


HELMET_FRAGMENT = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_helmet;
void main() {
    vec4 c = texture(u_helmet, v_uv);
    if (c.a < 0.01)
        discard;
    fragColor = c;
}
"""


class Renderer:

    def __init__(
        self,
        title="Chunks 3D – half-res + fast VBO",
        width=1920,
        height=1080,
        render_scale: float = 0.75,
    ):
        self.title = title
        self.width = width
        self.height = height
        
        # Lower resolution reduces fragment shading work!
        self.render_scale = float(max(0.25, min(1.0, render_scale)))

        self.window = None
        self.point_program = None
        self.point_vao = None
        self.point_vbo = None

        self.positions_count = 0
        self._buffer_capacity = 0

        self.camera = Camera()
        self.camera.position = np.array([0.0, 10.0, -1.0], dtype=np.float32)
        self.camera.look_at([0.0, 0.0, 0.0])
        self.last_frame = 0.0

        self.first_mouse = True
        self.last_mouse_x = 0.0
        self.last_mouse_y = 0.0

        self.target_fps = 0.0

        # Overlay
        self.helmet_program = None
        self.helmet_vao = None
        self.helmet_vbo = None
        self.helmet_tex = None
        self.u_helmet = None

        # Framebuffer
        self.fbo = None
        self.fbo_color = None
        self.fbo_w = 0
        self.fbo_h = 0
        self.blit_program = None
        self.blit_vao = None
        self.blit_vbo = None
        self.u_blit_tex = None

        # Bloom
        self.bloom_enabled = True
        self.bloom_threshold = 0.35
        self.bloom_strength = 0.85
        self.bloom_iterations = 2
        self.bloom_fbo = [None, None]        # Alternate between two framebuffers during blur
        self.bloom_tex = [None, None]
        self.bright_program = None
        self.blur_program = None
        self.composite_program = None
        self.u_bright_tex = None
        self.u_bright_threshold = None
        self.u_blur_tex = None
        self.u_blur_direction = None
        self.u_comp_scene = None
        self.u_comp_bloom = None
        self.u_comp_strength = None

        # Cached camera matrices
        self._cached_view = None
        self._cached_proj = None
        self._last_cam_version = -1
        self._last_wh = (0, 0)

        # Reusable float32 upload buffer
        self._upload_buf = np.empty((0, 3), dtype=np.float32)
        self._upload_cap = 0

        # Rotate between three VBOs to reduce stalls
        self._vbo_triple = [None, None, None]
        self._vbo_triple_cap = [0, 0, 0]
        self._vbo_idx = 0
        self._use_triple = True

    def _compile(self, vertex, fragment):
        return compileProgram(
            compileShader(vertex, GL_VERTEX_SHADER),
            compileShader(fragment, GL_FRAGMENT_SHADER),
        )

    def _destroy_fbo(self):
        if self.fbo_color:
            glDeleteTextures(1, [self.fbo_color])
            self.fbo_color = None
        if self.fbo:
            glDeleteFramebuffers(1, [self.fbo])
            self.fbo = None
        for i in range(2):
            if self.bloom_tex[i]:
                glDeleteTextures(1, [self.bloom_tex[i]])
                self.bloom_tex[i] = None
            if self.bloom_fbo[i]:
                glDeleteFramebuffers(1, [self.bloom_fbo[i]])
                self.bloom_fbo[i] = None
        self.fbo_w = self.fbo_h = 0

    def _create_color_fbo(self, w: int, h: int):
        tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA16F, w, h, 0,
            GL_RGBA, GL_FLOAT, None,
        )
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glBindTexture(GL_TEXTURE_2D, 0)

        fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, fbo)
        glFramebufferTexture2D(
            GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0
        )
        status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        if status != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"FBO incomplete: {status}")
        return fbo, tex

    def _ensure_fbo(self, full_w: int, full_h: int):
        w = max(1, int(full_w * self.render_scale))
        h = max(1, int(full_h * self.render_scale))
        if self.fbo and self.fbo_w == w and self.fbo_h == h:
            return

        self._destroy_fbo()
        self.fbo_w, self.fbo_h = w, h

        self.fbo, self.fbo_color = self._create_color_fbo(w, h)
        self.bloom_fbo[0], self.bloom_tex[0] = self._create_color_fbo(w, h)
        self.bloom_fbo[1], self.bloom_tex[1] = self._create_color_fbo(w, h)

    def _init_blit(self):
        self.blit_program = self._compile(BLIT_VERTEX, BLIT_FRAGMENT)
        self.u_blit_tex = glGetUniformLocation(self.blit_program, "u_tex")

        # Bloom programs
        self.bright_program = self._compile(BLIT_VERTEX, BRIGHT_FRAGMENT)
        self.u_bright_tex = glGetUniformLocation(self.bright_program, "u_tex")
        self.u_bright_threshold = glGetUniformLocation(self.bright_program, "u_threshold")

        self.blur_program = self._compile(BLIT_VERTEX, BLUR_FRAGMENT)
        self.u_blur_tex = glGetUniformLocation(self.blur_program, "u_tex")
        self.u_blur_direction = glGetUniformLocation(self.blur_program, "u_direction")

        self.composite_program = self._compile(BLIT_VERTEX, COMPOSITE_FRAGMENT)
        self.u_comp_scene = glGetUniformLocation(self.composite_program, "u_scene")
        self.u_comp_bloom = glGetUniformLocation(self.composite_program, "u_bloom")
        self.u_comp_strength = glGetUniformLocation(self.composite_program, "u_bloom_strength")

        quad = np.array([
            -1.0, -1.0,  0.0, 0.0,
             1.0, -1.0,  1.0, 0.0,
             1.0,  1.0,  1.0, 1.0,
            -1.0, -1.0,  0.0, 0.0,
             1.0,  1.0,  1.0, 1.0,
            -1.0,  1.0,  0.0, 1.0,
        ], dtype=np.float32)

        self.blit_vao = glGenVertexArrays(1)
        self.blit_vbo = glGenBuffers(1)
        glBindVertexArray(self.blit_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.blit_vbo)
        glBufferData(GL_ARRAY_BUFFER, quad.nbytes, quad, GL_STATIC_DRAW)
        stride = 4 * ctypes.sizeof(ctypes.c_float)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(8))
        glBindVertexArray(0)

    def _init_gl(self):
        self.point_program = self._compile(POINT_VERTEX, POINT_FRAGMENT)

        self.point_vao = glGenVertexArrays(1)
        glBindVertexArray(self.point_vao)

        if self._use_triple:
            for i in range(3):
                self._vbo_triple[i] = glGenBuffers(1)
                glBindBuffer(GL_ARRAY_BUFFER, self._vbo_triple[i])
                glBufferData(GL_ARRAY_BUFFER, 0, None, GL_STREAM_DRAW)
            self.point_vbo = self._vbo_triple[0]
        else:
            self.point_vbo = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, self.point_vbo)
            glBufferData(GL_ARRAY_BUFFER, 0, None, GL_STREAM_DRAW)

        glBindBuffer(GL_ARRAY_BUFFER, self.point_vbo)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(
            0, 3, GL_FLOAT, GL_FALSE,
            3 * ctypes.sizeof(ctypes.c_float),
            ctypes.c_void_p(0),
        )
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindVertexArray(0)

        glEnable(GL_PROGRAM_POINT_SIZE)
        glEnable(GL_BLEND)
        glBlendEquation(GL_FUNC_ADD)
        glBlendFunc(GL_ONE, GL_ONE)
        glDisable(GL_DEPTH_TEST)

        self.u_view = glGetUniformLocation(self.point_program, "u_view")
        self.u_projection = glGetUniformLocation(self.point_program, "u_projection")

        self._init_blit()
        self._ensure_fbo(self.width, self.height)
        self._init_helmet_overlay()

    def _init_helmet_overlay(self):
        self.helmet_program = self._compile(HELMET_VERTEX, HELMET_FRAGMENT)
        self.u_helmet = glGetUniformLocation(self.helmet_program, "u_helmet")

        quad = np.array([
            -1.0, -1.0,  0.0, 1.0,
             1.0, -1.0,  1.0, 1.0,
             1.0,  1.0,  1.0, 0.0,
            -1.0, -1.0,  0.0, 1.0,
             1.0,  1.0,  1.0, 0.0,
            -1.0,  1.0,  0.0, 0.0,
        ], dtype=np.float32)

        self.helmet_vao = glGenVertexArrays(1)
        self.helmet_vbo = glGenBuffers(1)
        glBindVertexArray(self.helmet_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.helmet_vbo)
        glBufferData(GL_ARRAY_BUFFER, quad.nbytes, quad, GL_STATIC_DRAW)
        stride = 4 * ctypes.sizeof(ctypes.c_float)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(8))
        glBindVertexArray(0)

        tex_path = Path(__file__).resolve().parent.parent / "resources" / "helm.png"
        img = Image.open(tex_path).convert("RGBA")
        data = np.asarray(img, dtype=np.uint8)
        h, w = data.shape[0], data.shape[1]

        self.helmet_tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.helmet_tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0,
            GL_RGBA, GL_UNSIGNED_BYTE, data,
        )
        glBindTexture(GL_TEXTURE_2D, 0)

    def _ensure_upload_cap(self, n: int) -> None:
        if n <= self._upload_cap:
            return
        new_cap = max(n, max(1024, self._upload_cap * 2))
        self._upload_buf = np.empty((new_cap, 3), dtype=np.float32)
        self._upload_cap = new_cap

    def _upload_points(self, data):
        if data is None:
            self.positions_count = 0
            return

        x, y, z = data
        n = len(x)
        if n == 0:
            self.positions_count = 0
            return

        if (isinstance(x, np.ndarray) and x.dtype == np.float32
                and isinstance(y, np.ndarray) and y.dtype == np.float32
                and isinstance(z, np.ndarray) and z.dtype == np.float32):
            self._ensure_upload_cap(n)
            self._upload_buf[:n, 0] = x
            self._upload_buf[:n, 1] = y
            self._upload_buf[:n, 2] = z
            arr = self._upload_buf[:n]
        else:
            x = x.get() if hasattr(x, "get") else np.asarray(x)
            y = y.get() if hasattr(y, "get") else np.asarray(y)
            z = z.get() if hasattr(z, "get") else np.asarray(z)
            if x.dtype == np.uint32:
                bias = 1 << 31
                scale = 1 << 16
                x = (x.astype(np.int64) - bias) / scale
                y = (y.astype(np.int64) - bias) / scale
                z = (z.astype(np.int64) - bias) / scale
            self._ensure_upload_cap(n)
            self._upload_buf[:n, 0] = x
            self._upload_buf[:n, 1] = y
            self._upload_buf[:n, 2] = z
            arr = self._upload_buf[:n]

        self.positions_count = n
        nbytes = int(arr.nbytes)

        if self._use_triple:
            self._vbo_idx = (self._vbo_idx + 1) % 3
            vbo = self._vbo_triple[self._vbo_idx]
            cap = self._vbo_triple_cap[self._vbo_idx]
            glBindBuffer(GL_ARRAY_BUFFER, vbo)
            if nbytes > cap:
                cap = max(nbytes, max(1024, cap * 2))
                glBufferData(GL_ARRAY_BUFFER, cap, None, GL_STREAM_DRAW)
                self._vbo_triple_cap[self._vbo_idx] = cap
            else:
                # Orphan the buffer
                glBufferData(GL_ARRAY_BUFFER, cap, None, GL_STREAM_DRAW)
            if nbytes > 0:
                glBufferSubData(GL_ARRAY_BUFFER, 0, nbytes, arr)
            self.point_vbo = vbo
            # Point the VAO at the current VBO
            glBindVertexArray(self.point_vao)
            glBindBuffer(GL_ARRAY_BUFFER, vbo)
            glVertexAttribPointer(
                0, 3, GL_FLOAT, GL_FALSE,
                3 * ctypes.sizeof(ctypes.c_float),
                ctypes.c_void_p(0),
            )
            glBindVertexArray(0)
        else:
            glBindBuffer(GL_ARRAY_BUFFER, self.point_vbo)
            if nbytes > self._buffer_capacity:
                self._buffer_capacity = max(nbytes, max(1024, self._buffer_capacity * 2))
                glBufferData(
                    GL_ARRAY_BUFFER, self._buffer_capacity, None, GL_STREAM_DRAW
                )
            else:
                glBufferData(
                    GL_ARRAY_BUFFER, self._buffer_capacity, None, GL_STREAM_DRAW
                )
            if nbytes > 0:
                glBufferSubData(GL_ARRAY_BUFFER, 0, nbytes, arr)

        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def _resize(self, window, width, height):
        if width <= 0 or height <= 0:
            return
        self.width = width
        self.height = height
        glViewport(0, 0, width, height)
        self._last_wh = (0, 0)
        self._ensure_fbo(width, height)

    def _get_matrices(self):
        ver = self.camera._version
        wh = (self.fbo_w, self.fbo_h)
        if ver == self._last_cam_version and wh == self._last_wh:
            return self._cached_view, self._cached_proj

        view = self.camera.view_matrix()
        # Use the scaled framebuffer dimensions for projection
        proj = self.camera.projection_matrix(self.fbo_w, self.fbo_h)
        self._cached_view = view
        self._cached_proj = proj
        self._last_cam_version = ver
        self._last_wh = wh
        return view, proj

    def _draw_fullscreen(self):
        glBindVertexArray(self.blit_vao)
        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0)

    def _draw(self):
        # Particles at the scaled resolution
        self._ensure_fbo(self.width, self.height)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glViewport(0, 0, self.fbo_w, self.fbo_h)

        glClearColor(0.0, 0.0, 0.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT)

        glEnable(GL_BLEND)
        glBlendFunc(GL_ONE, GL_ONE)
        glUseProgram(self.point_program)

        view, projection = self._get_matrices()
        glUniformMatrix4fv(self.u_view, 1, GL_TRUE, view)
        glUniformMatrix4fv(self.u_projection, 1, GL_TRUE, projection)

        glBindVertexArray(self.point_vao)
        if self.positions_count > 0:
            glDrawArrays(GL_POINTS, 0, self.positions_count)
        glBindVertexArray(0)

        glDisable(GL_BLEND)

        # Apply bloom at the same resolution
        if self.bloom_enabled and self.bright_program:
            # Extract the bright parts of the scene
            glBindFramebuffer(GL_FRAMEBUFFER, self.bloom_fbo[0])
            glViewport(0, 0, self.fbo_w, self.fbo_h)
            glClear(GL_COLOR_BUFFER_BIT)

            glUseProgram(self.bright_program)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, self.fbo_color)
            glUniform1i(self.u_bright_tex, 0)
            glUniform1f(self.u_bright_threshold, self.bloom_threshold)
            self._draw_fullscreen()

            # Blur in two passes to reduce sampling cost
            src = 0
            for _ in range(self.bloom_iterations):
                # Horizontal pass
                dst = 1 - src
                glBindFramebuffer(GL_FRAMEBUFFER, self.bloom_fbo[dst])
                glUseProgram(self.blur_program)
                glBindTexture(GL_TEXTURE_2D, self.bloom_tex[src])
                glUniform1i(self.u_blur_tex, 0)
                glUniform2f(self.u_blur_direction, 1.0 / self.fbo_w, 0.0)
                self._draw_fullscreen()

                # Vertical pass
                src = dst
                dst = 1 - src
                glBindFramebuffer(GL_FRAMEBUFFER, self.bloom_fbo[dst])
                glBindTexture(GL_TEXTURE_2D, self.bloom_tex[src])
                glUniform2f(self.u_blur_direction, 0.0, 1.0 / self.fbo_h)
                self._draw_fullscreen()
                src = dst

            bloom_result_tex = self.bloom_tex[src]

            # Combine the scene and bloom at full resolution
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glViewport(0, 0, self.width, self.height)
            glClearColor(0.0, 0.0, 0.0, 1.0)
            glClear(GL_COLOR_BUFFER_BIT)

            glUseProgram(self.composite_program)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, self.fbo_color)
            glUniform1i(self.u_comp_scene, 0)
            glActiveTexture(GL_TEXTURE1)
            glBindTexture(GL_TEXTURE_2D, bloom_result_tex)
            glUniform1i(self.u_comp_bloom, 1)
            glUniform1f(self.u_comp_strength, self.bloom_strength)
            self._draw_fullscreen()

            glActiveTexture(GL_TEXTURE1)
            glBindTexture(GL_TEXTURE_2D, 0)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, 0)
        else:
            # Draw the scene directly when bloom is disabled
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            glViewport(0, 0, self.width, self.height)
            glClearColor(0.0, 0.0, 0.0, 1.0)
            glClear(GL_COLOR_BUFFER_BIT)

            glUseProgram(self.blit_program)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, self.fbo_color)
            glUniform1i(self.u_blit_tex, 0)
            self._draw_fullscreen()
            glBindTexture(GL_TEXTURE_2D, 0)

        # Draw the helmet overlay at full resolution
        if self.helmet_program and self.helmet_tex:
            glEnable(GL_BLEND)
            glBlendEquation(GL_FUNC_ADD)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

            glUseProgram(self.helmet_program)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, self.helmet_tex)
            glUniform1i(self.u_helmet, 0)
            glBindVertexArray(self.helmet_vao)
            glDrawArrays(GL_TRIANGLES, 0, 6)
            glBindVertexArray(0)
            glBindTexture(GL_TEXTURE_2D, 0)

    def _mouse_callback(self, window, xpos, ypos):
        if self.first_mouse:
            self.last_mouse_x = xpos
            self.last_mouse_y = ypos
            self.first_mouse = False
            return
        dx = xpos - self.last_mouse_x
        dy = ypos - self.last_mouse_y
        self.last_mouse_x = xpos
        self.last_mouse_y = ypos
        self.camera.rotate(dx, dy)

    def _process_input(self, dt):
        forward = right = vertical = 0.0
        if glfw.get_key(self.window, glfw.KEY_W) == glfw.PRESS:
            forward += 1.0
        if glfw.get_key(self.window, glfw.KEY_S) == glfw.PRESS:
            forward -= 1.0
        if glfw.get_key(self.window, glfw.KEY_D) == glfw.PRESS:
            right += 1.0
        if glfw.get_key(self.window, glfw.KEY_A) == glfw.PRESS:
            right -= 1.0
        if glfw.get_key(self.window, glfw.KEY_SPACE) == glfw.PRESS:
            vertical += 1.0
        if (glfw.get_key(self.window, glfw.KEY_LEFT_CONTROL) == glfw.PRESS
                or glfw.get_key(self.window, glfw.KEY_RIGHT_CONTROL) == glfw.PRESS):
            vertical -= 1.0
        if forward or right or vertical:
            self.camera.move(forward, right, dt, vertical)

    def run(self, data, update_callback=None):
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")

        try:
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
            glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

            self.window = glfw.create_window(
                self.width, self.height, self.title, None, None
            )
            if not self.window:
                raise RuntimeError("Failed to create an OpenGL 3.3 window")

            glfw.make_context_current(self.window)
            glfw.swap_interval(0)

            glfw.set_framebuffer_size_callback(self.window, self._resize)
            glfw.set_input_mode(self.window, glfw.CURSOR, glfw.CURSOR_DISABLED)
            glfw.set_cursor_pos_callback(self.window, self._mouse_callback)

            self._init_gl()
            self._upload_points(data)

            print(
                f"[Renderer] render_scale={self.render_scale}  "
                f"FBO={self.fbo_w}x{self.fbo_h}  triple_vbo={self._use_triple}  "
                f"bloom={self.bloom_enabled} (thr={self.bloom_threshold}, "
                f"str={self.bloom_strength}, iter={self.bloom_iterations})"
            )

            self.last_frame = time.perf_counter()
            target_frame_time = (
                1.0 / self.target_fps if self.target_fps > 0 else 0.0
            )
            last_data_id = None

            while not glfw.window_should_close(self.window):
                frame_start = time.perf_counter()
                dt = min(frame_start - self.last_frame, 0.1)
                self.last_frame = frame_start

                glfw.poll_events()
                self._process_input(dt)

                if update_callback is not None:
                    try:
                        data = update_callback(self.camera)
                    except TypeError:
                        data = update_callback()
                    data_id = id(data[0]) if data is not None else None
                    if data_id != last_data_id:
                        self._upload_points(data)
                        last_data_id = data_id

                self._draw()
                glfw.swap_buffers(self.window)

                if target_frame_time > 0:
                    elapsed = time.perf_counter() - frame_start
                    remaining = target_frame_time - elapsed
                    if remaining > 0:
                        time.sleep(remaining)

        finally:
            if self.window:
                glfw.make_context_current(self.window)
                self._destroy_fbo()
                if self._use_triple:
                    for i, vbo in enumerate(self._vbo_triple):
                        if vbo:
                            glDeleteBuffers(1, [vbo])
                            self._vbo_triple[i] = None
                elif self.point_vbo:
                    glDeleteBuffers(1, [self.point_vbo])
                if self.point_vao:
                    glDeleteVertexArrays(1, [self.point_vao])
                if self.point_program:
                    glDeleteProgram(self.point_program)
                if self.blit_vbo:
                    glDeleteBuffers(1, [self.blit_vbo])
                if self.blit_vao:
                    glDeleteVertexArrays(1, [self.blit_vao])
                if self.blit_program:
                    glDeleteProgram(self.blit_program)
                if self.bright_program:
                    glDeleteProgram(self.bright_program)
                if self.blur_program:
                    glDeleteProgram(self.blur_program)
                if self.composite_program:
                    glDeleteProgram(self.composite_program)
                if self.helmet_vbo:
                    glDeleteBuffers(1, [self.helmet_vbo])
                if self.helmet_vao:
                    glDeleteVertexArrays(1, [self.helmet_vao])
                if self.helmet_tex:
                    glDeleteTextures(1, [self.helmet_tex])
                if self.helmet_program:
                    glDeleteProgram(self.helmet_program)
                glfw.destroy_window(self.window)
                self.window = None
            glfw.terminate()
