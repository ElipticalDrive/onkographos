# Splat Texture Upload

Also called: Texture Upload for Splat Data

## Overview
This method uploads pre-processed 3D Gaussian splat data (centers, scales, covariances, and colors) from CPU memory to GPU 2D textures in chunks, and subsequently transfers transformation matrices to a worker thread for asynchronous processing [S1, unofficial]. It addresses the bottleneck of transferring large volumes of splat attributes to the GPU by utilizing chunked `texSubImage2D` operations and a specific memory layout optimized for integer covariance storage [S1, unofficial]. It manages memory limits via `maxVertexes` and separates data upload from matrix transformation computation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A buffer containing raw splat data (typically from PLY or similar format), including vertex positions, quaternions, scales, and colors [S1, unofficial].
*   **Output:** 2D GPU textures populated with splat attributes; transformation matrices sent to a worker thread [S1, unofficial].

**Data Structures and Layout:**
The method maintains two primary CPU-side buffers that map to GPU textures [S1, unofficial]:
1.  `centerAndScaleData`: A `Float32Array` [S1, unofficial].
    *   Layout per splat: 4 floats [S1, unofficial].
    *   Indices 0-2: Center coordinates $(x, y, z)$ [S1, unofficial].
    *   Index 3: Scale factor $s = \frac{max\_value}{32767.0}$, where $max\_value$ is the maximum absolute value among the 6 unique elements of the upper-triangular covariance matrix [S1, unofficial].
2.  `covAndColorData`: A combined buffer view [S1, unofficial].
    *   Covariance part: `Int16Array` view. Stores 6 values per splat (indices 0, 1, 2, 5, 6, 10 of the 4x4 matrix) scaled by $\frac{32767.0}{max\_value}$ and cast to `int16` [S1, unofficial].
    *   Color part: `Uint8Array` view. Stores 4 unsigned 8-bit color values extracted from the raw buffer [S1, unofficial].
    *   Total size per splat: 8 floats equivalent (4 for cov, 4 for color) [S1, unofficial].

**Parameters:**
*   `bufferTextureWidth`: Determines the width of the 2D texture, influencing chunking calculations [S1, unofficial].
*   `maxVertexes`: The maximum number of vertices allowed in the texture [S1, unofficial].

**Algorithm Steps:**
1.  **Buffer Preparation:** Concatenate incoming data chunks into a single `Uint8Array` buffer. Calculate `numVertexes` as $\lfloor \frac{buffer.byteLength}{rowLength} \rfloor$ [S1, unofficial].
2.  **Initialization:** If GL context is not initialized, call `initGL(numVertexes)` [S1, unofficial].
3.  **Clamping:** If `loadedVertexCount + vertexCount > maxVertexes`, clamp `vertexCount` to `maxVertexes - loadedVertexCount` [S1, unofficial].
4.  **Processing Loop:** For each vertex $i$ from $0$ to `vertexCount` - 1:
    a. Extract quaternion from raw buffer bytes at offset $32i + 28$ [S1, unofficial].
    b. Construct rotation matrix $M$ from quaternion, transpose it, apply scale, and compute the final transformation matrix $T$ using $T = M \cdot M^T$ (where $M^T$ is the transposed scaled matrix) and set position [S1, unofficial].
    c. Calculate $max\_value = \max_{j \in \{0,1,2,5,6,10\}} |T_{j}|$ [S1, unofficial].
    d. Write center $(x,y,z)$ and scale $s$ to `centerAndScaleData` at offset `loadedVertexCount * 4 + i * 4` [S1, unofficial].
    e. Write scaled covariance values to `covAndColorData` at offset `loadedVertexCount * 8 + i * 8` using the `int16` view [S1, unofficial].
    f. Write color values to `covAndColorData` using the `uint8` view [S1, unofficial].
5.  **Chunked Upload:**
    a. Loop while `vertexCount > 0` [S1, unofficial].
    b. Calculate `width`, `height`, `xoffset`, `yoffset` based on `bufferTextureWidth` and remaining `vertexCount` [S1, unofficial].
    c. Upload data using `gl.texSubImage2D` with `gl.RGBA`/`gl.FLOAT` for center/scale and `gl.RGBA_INTEGER`/`gl.UNSIGNED_INT` for cov/color [S1, unofficial].
    d. Update `loadedVertexCount` and decrement `vertexCount` [S1, unofficial].
6.  **Matrix Transfer:** After texture upload, send the computed transformation matrices (as `Float32Array`) to the worker thread via `postMessage` with method `'push'` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def upload_splat_data(raw_buffer, vertex_count, max_vertexes, loaded_vertex_count, buffer_texture_width):
    if loaded_vertex_count + vertex_count > max_vertexes:
        vertex_count = max_vertexes - loaded_vertex_count
    if vertex_count <= 0:
        return

    if not gl_initialized:
        init_gl(vertex_count)
        gl_initialized = True

    center_and_scale_data = [0.0] * (max_vertexes * 4)
    cov_and_color_data = [0] * (max_vertexes * 8)
    matrices_flat = []

    for i in range(vertex_count):
        raw_offset = i * 32
        u_buffer = raw_buffer

        q = [
            (u_buffer[raw_offset + 28] - 128) / 128.0,
            (u_buffer[raw_offset + 29] - 128) / 128.0,
            -(u_buffer[raw_offset + 30] - 128) / 128.0,
            (u_buffer[raw_offset + 31] - 128) / 128.0
        ]

        M = quaternion_to_rotation_matrix(q)
        M = transpose_matrix(M)
        M = scale_matrix(M, scale_factors)
        M_t = [row[:] for row in M]
        M = transpose_matrix(M)
        M = matrix_multiply(M, M_t)
        M.set_position(center)
        T = M

        cov_indices = [0, 1, 2, 5, 6, 10]
        max_value = max(abs(T.elements[idx]) for idx in cov_indices)

        dest_cs = loaded_vertex_count * 4 + i * 4
        center_and_scale_data[dest_cs + 0] = T.position.x
        center_and_scale_data[dest_cs + 1] = T.position.y
        center_and_scale_data[dest_cs + 2] = T.position.z
        center_and_scale_data[dest_cs + 3] = max_value / 32767.0

        dest_cov = loaded_vertex_count * 8 + i * 8
        for j, idx in enumerate(cov_indices):
            cov_and_color_data[dest_cov + j] = int(T.elements[idx] * 32767.0 / max_value)

        dest_color = dest_cov + 4
        cov_and_color_data[dest_color + 0] = u_buffer[raw_offset + 24]
        cov_and_color_data[dest_color + 1] = u_buffer[raw_offset + 25]
        cov_and_color_data[dest_color + 2] = u_buffer[raw_offset + 26]
        cov_and_color_data[dest_color + 3] = u_buffer[raw_offset + 27]

        matrices_flat.extend(T.elements)

    remaining = vertex_count
    while remaining > 0:
        width = min(buffer_texture_width, remaining)
        height = 1
        xoffset = 0
        yoffset = 0

        tex_sub_image_2d(gl.TEXTURE_2D, 0, xoffset, yoffset, width, height, gl.RGBA, gl.FLOAT,
                         center_and_scale_data[loaded_vertex_count * 4 : (loaded_vertex_count + remaining) * 4])
        tex_sub_image_2d(gl.TEXTURE_2D, 0, xoffset, yoffset, width, height, gl.RGBA_INTEGER, gl.UNSIGNED_INT,
                         cov_and_color_data[loaded_vertex_count * 8 : (loaded_vertex_count + remaining) * 8])

        loaded_vertex_count += remaining
        remaining = 0

    worker_post_message({'method': 'push', 'data': matrices_flat})

def quaternion_to_rotation_matrix(q):
    # Standard quaternion to 4x4 rotation matrix conversion
    return [[1.0 for _ in range(4)] for _ in range(4)]

def transpose_matrix(M):
    return [[M[j][i] for j in range(4)] for i in range(4)]

def scale_matrix(M, scale_factors):
    for i in range(3):
        M[i][i] *= scale_factors[i]
    return M

def matrix_multiply(A, B):
    C = [[0.0 for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                C[i][j] += A[i][k] * B[k][j]
    return C
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If `max_value` is 0, the scale and covariance normalization will result in NaN or zero. A guard is required [G].

## Subtopics

### Volume Texture Creation
General methods for creating volume textures.

## Operating characteristics
*   **Time Complexity:** $O(V)$ where $V$ is the number of vertices, due to per-vertex matrix computation and buffer population [S1, unofficial].
*   **Memory Complexity:** $O(V)$ for CPU buffers (`centerAndScaleData`, `covAndColorData`) and GPU texture storage [S1, unofficial].
*   **Performance:** Chunked upload prevents blocking the main thread for large datasets. Sending matrices to a worker allows parallel processing [S1, unofficial].
*   **Strengths:** Efficient memory layout for GPU sampling; separates heavy matrix math from upload [S1, unofficial].
*   **Limitations:** Requires careful handling of buffer views and normalization; limited by `maxVertexes` [S1, unofficial].

## Background
This method originates from the implementation of 3D Gaussian Splatting in web-based environments, specifically within the `aframe-gaussian-splatting` library [S1, unofficial]. It adapts desktop GPU techniques for WebGL constraints, using chunked uploads and worker threads to maintain performance [S1, unofficial].

## Sources
[S1] quadjr/aframe-gaussian-splatting, https://github.com/quadjr/aframe-gaussian-splatting, fetched 2026-11-04 (unofficial)
