# PBO to Texture Copy for Display

Also called: OpenGL Display via PBO and Texture, OpenGL PBO Texture Upload & Display, PBO to Texture Copy, fullscreen quad render

## Overview
This method transfers the final rendered image from a CUDA-registered Pixel Buffer Object (PBO) into an OpenGL texture and displays it on screen [S1, unofficial][S2, unofficial]. It solves the problem of presenting GPU-computed volume data without incurring the latency of copying data back to the CPU system memory [G]. It differs from [Bindless Textures in CUDA](1980-bindless-textures-in-cuda.md) by using explicit buffer-object synchronization rather than direct device pointers, and from [CUDA-OpenGL Interop Surface Write](2228-cuda-opengl-interop-surface-write.md) by writing to a buffer object rather than a surface object, requiring an explicit texture upload step [G].

## How it works
**Inputs and Outputs:**
- Input: A CUDA-registered PBO (`mem_pbo_out` or `pbo`) containing the rendered image data [S1, unofficial][S2, unofficial].
- Input: OpenGL context with double buffering enabled [S2, unofficial].
- Output: The display window showing the volume rendering [S1, unofficial][S2, unofficial].

**Data Structures:**
- `tex_screen`: A 2D OpenGL texture object [S1, unofficial].
- `pbo`: A `GL_PIXEL_UNPACK_BUFFER` object [S1, unofficial][S2, unofficial].
- `c_invViewMatrix`: A constant buffer in CUDA containing the inverse view matrix, derived from the OpenGL model-view matrix [S2, unofficial].

**Steps:**
1. **Initialization:**
   - Create the PBO with size `width * height * 4` bytes (assuming 4-channel unsigned byte) [S2, unofficial].
   - Register the PBO with CUDA using `cudaGraphicsGLRegisterBuffer` [S2, unofficial].
   - Create a 2D texture `tex_screen` with nearest-neighbor filtering [S1, unofficial].
2. **Per-Frame Rendering Loop:**
   1. **Update View Matrix:** Extract the model-view matrix from OpenGL, compute its inverse, and upload it to the CUDA constant buffer `c_invViewMatrix` [S2, unofficial].
   2. **Render Volume:** Launch the CUDA volume rendering kernel [G].
   3. **Synchronize:** Ensure CUDA completion before accessing the PBO for display [G].
   4. **Clear Screen:** Clear the OpenGL color buffer [S2, unofficial].
   5. **Copy to Texture:**
      - Bind the PBO as `GL_PIXEL_UNPACK_BUFFER` [S1, unofficial][S2, unofficial].
      - Bind the texture `tex_screen` [S1, unofficial].
      - Call `glTexSubImage2D` with `data` pointer set to `NULL` (or `0`) [S1, unofficial][S2, unofficial].
      - Parameters: `width`, `height`, format `GL_RGBA` or `GL_BGRA` depending on kernel output, type `GL_UNSIGNED_BYTE` [S1, unofficial][S2, unofficial].
   6. **Display:**
      - Unbind the PBO and texture [S1, unofficial].
      - Draw a fullscreen quad. The quad vertices are typically `(-1,-1,1), (1,-1,1), (1,1,1), (-1,1,1)` [S1, unofficial].
      - Texture coordinates map the image aspect ratio to the square texture [S1, unofficial]. If the image resolution is `res_x, res_y` and the texture is `2048x2048`, the texture coordinates are `(0,0)`, `(tx,0)`, `(tx,ty)`, `(0,ty)` where `tx=float(res_x)/2048.0` and `ty=float(res_y)/2048.0` [S1, unofficial].
      - Alternatively, draw a quad from `(0,0)` to `(1,1)` in screen space if the texture covers the full viewport [S2, unofficial].
   7. **Swap Buffers:** Call `glutSwapBuffers()` or equivalent to present the frame [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard constants
GL_PIXEL_UNPACK_BUFFER = 0x88EC
GL_TEXTURE_2D = 0x0DE1
GL_RGBA = 0x1908
GL_BGRA = 0x80E1
GL_UNSIGNED_BYTE = 0x1401
GL_PROJECTION = 0x1701
GL_MODELVIEW = 0x1700
GL_QUADS = 0x0007

def display_frame(pbo, tex, width, height, res_x, res_y):
    # 1. Update inverse view matrix
    # Extract model-view matrix from OpenGL, invert, transpose, upload to CUDA constant memory [S2, unofficial]
    inv_view = invert(transpose(get_opengl_modelview_matrix()))
    cuda_set_constant('c_invViewMatrix', inv_view)

    # 2. Launch CUDA volume rendering kernel
    # Kernel writes final pixel colors to the registered PBO [G]
    cuda_launch_kernel(pbo, width, height)

    # 3. Synchronize CUDA stream
    cuda_stream_synchronize()

    # 4. Clear screen
    gl_clear_color_buffer()

    # 5. Copy PBO to OpenGL texture
    gl_bind_buffer(GL_PIXEL_UNPACK_BUFFER, pbo)
    gl_bind_texture(GL_TEXTURE_2D, tex)
    # glTexSubImage2D reads from bound PBO when data pointer is NULL [S1, unofficial][S2, unofficial]
    gl_tex_sub_image_2d(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, None)
    gl_bind_buffer(GL_PIXEL_UNPACK_BUFFER, 0)

    # 6. Render fullscreen quad
    gl_matrix_mode(GL_PROJECTION)
    gl_load_identity()
    gl_matrix_mode(GL_MODELVIEW)
    gl_load_identity()
    tx = float(res_x) / 2048.0
    ty = float(res_y) / 2048.0
    gl_begin(GL_QUADS)
    gl_tex_coord_2f(0.0, 0.0); gl_vertex_3f(-1.0, -1.0, 1.0)
    gl_tex_coord_2f(tx, 0.0); gl_vertex_3f(1.0, -1.0, 1.0)
    gl_tex_coord_2f(tx, ty); gl_vertex_3f(1.0, 1.0, 1.0)
    gl_tex_coord_2f(0.0, ty); gl_vertex_3f(-1.0, 1.0, 1.0)
    gl_end()

    # 7. Swap buffers
    glut_swap_buffers()

# Helper definitions for self-contained execution
def get_opengl_modelview_matrix():
    # Standard OpenGL matrix retrieval [G]
    pass
def invert(matrix):
    # Standard matrix inversion [G]
    pass
def transpose(matrix):
    # Standard matrix transposition [G]
    pass
def cuda_set_constant(name, value):
    # Standard CUDA constant memory upload [G]
    pass
def cuda_launch_kernel(pbo, width, height):
    # Standard CUDA kernel launch targeting the registered buffer [G]
    pass
def cuda_stream_synchronize():
    # Standard CUDA stream synchronization [G]
    pass
def gl_clear_color_buffer():
    # Standard OpenGL clear color buffer [G]
    pass
def gl_bind_buffer(target, buffer):
    # Standard OpenGL buffer binding [G]
    pass
def gl_bind_texture(target, texture):
    # Standard OpenGL texture binding [G]
    pass
def gl_tex_sub_image_2d(target, level, xoffset, yoffset, width, height, format, type, data):
    # Standard OpenGL texture sub-image upload [G]
    pass
def gl_matrix_mode(mode):
    # Standard OpenGL matrix mode selection [G]
    pass
def gl_load_identity():
    # Standard OpenGL matrix load identity [G]
    pass
def gl_begin(mode):
    # Standard OpenGL primitive start [G]
    pass
def gl_tex_coord_2f(s, t):
    # Standard OpenGL texture coordinate [G]
    pass
def gl_vertex_3f(x, y, z):
    # Standard OpenGL vertex [G]
    pass
def gl_end():
    # Standard OpenGL primitive end [G]
    pass
def glut_swap_buffers():
    # Standard GLUT buffer swap [G]
    pass
```

**Parameters:**
- `width`, `height`: Image resolution [S1, unofficial][S2, unofficial].
- `2048`: Texture size used for aspect ratio calculation [S1, unofficial].
- `GL_RGBA` / `GL_BGRA`: Color format [S1, unofficial][S2, unofficial].
- `GL_UNSIGNED_BYTE`: Data type [S1, unofficial][S2, unofficial].

**Edge Cases and Pitfalls:**
- **Format Mismatch:** Ensure the format used in `glTexSubImage2D` matches the data layout written by the CUDA kernel [S1, unofficial][S2, unofficial]. Mismatch causes color channel swapping or corruption [G].
- **Aspect Ratio:** If the texture is square (e.g., 2048x2048) but the image is not, texture coordinates must be scaled to prevent distortion [S1, unofficial].
- **Synchronization:** Failing to synchronize CUDA before accessing the PBO results in displaying stale or corrupted data [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
- **Performance:** Avoids CPU-GPU round-trip latency for the final image [G]. The `glTexSubImage2D` with a PBO is efficient as it keeps data on the GPU [S2, unofficial].
- **Strengths:** Simple integration with existing OpenGL rendering pipelines; avoids CPU overhead [G].
- **Limitations:** Requires OpenGL 2.0+ and `GL_ARB_pixel_buffer_object` extension [S2, unofficial]. Synchronization overhead between CUDA and OpenGL can limit frame rate if not managed carefully [G].

## Background
This technique is part of the CUDA-OpenGL Interoperability suite, enabling GPU-accelerated volume rendering to be displayed in standard OpenGL windows [G]. It was demonstrated in the VolumeRendering sample [S2, unofficial].

## Sources
[S1] sp4cerat/Sparse-Voxel-Octree-Raycasting, https://github.com/sp4cerat/Sparse-Voxel-Octree-Raycasting, fetched 2026-10-24 (unofficial)
[S2] RubbishKing0624/VolumeRendering, https://github.com/RubbishKing0624/VolumeRendering, fetched 2026-10-26 (unofficial)
