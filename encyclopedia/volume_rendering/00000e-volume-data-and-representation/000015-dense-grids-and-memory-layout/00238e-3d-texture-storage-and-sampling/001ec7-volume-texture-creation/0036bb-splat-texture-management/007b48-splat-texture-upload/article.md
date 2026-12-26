# Splat Texture Upload

Also called: Texture Upload for Splat Data

## Overview
This method uploads pre-processed 3D Gaussian splat data (centers, scales, covariances, and colors) from CPU memory to GPU 2D textures in chunks, and subsequently transfers transformation matrices to a worker thread for asynchronous processing [S1, unofficial]. It addresses the bottleneck of transferring large volumes of splat attributes to the GPU by utilizing chunked `texSubImage2D` operations and a specific memory layout optimized for integer covariance storage [S1, unofficial]. It differs from direct single-buffer uploads by managing memory limits via `maxVertexes` and separating data upload from matrix transformation computation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A buffer containing raw splat data (typically from PLY or similar format), including vertex positions, quaternions, scales, and colors.
*   **Output:** 2D GPU textures populated with splat attributes; transformation matrices sent to a worker thread.

**Data Structures and Layout:**
The method maintains two primary CPU-side buffers that map to GPU textures:
1.  `centerAndScaleData`: A `Float32Array`.
    *   Layout per splat: 4 floats.
    *   Indices 0-2: Center coordinates $(x, y, z)$.
    *   Index 3: Scale factor $s = \frac{max\_value}{32767.0}$, where $max\_value$ is the maximum absolute value among the 6 unique elements of the upper-triangular covariance matrix [S1, unofficial].
2.  `covAndColorData`: A combined buffer view.
    *   Covariance part: `Int16Array` view. Stores 6 values per splat (indices 0, 1, 2, 5, 6, 10 of the 4x4 matrix) scaled by $\frac{32767.0}{max\_value}$ and cast to `int16` [S1, unofficial].
    *   Color part: `Uint8Array` view. Stores 4 unsigned 8-bit color values [S1, unofficial].
    *   Total size per splat: 8 floats equivalent (4 for cov, 4 for color).

**Parameters:**
*   `bufferTextureWidth`: Determines the width of the 2D texture, influencing chunking calculations [S1, unofficial].
*   `maxVertexes`: The maximum number of vertices allowed in the texture [S1, unofficial].

**Algorithm Steps:**
1.  **Buffer Preparation:** Concatenate incoming data chunks into a single `Uint8Array` buffer. Calculate `numVertexes` as $\lfloor \frac{buffer.byteLength}{rowLength} \rfloor$ [S1, unofficial].
2.  **Initialization:** If GL context is not initialized, call `initGL(numVertexes)` [S1, unofficial].
3.  **Clamping:** If `loadedVertexCount + vertexCount > maxVertexes`, clamp `vertexCount` to `maxVertexes - loadedVertexCount` [S1, unofficial].
4.  **Processing Loop:** For each vertex $i$ from $0$ to `vertexCount` - 1:
    a. Extract quaternion from raw buffer (bytes $32i + 28$ to $32i + 31$) [S1, unofficial].
    b. Construct rotation matrix $M$ from quaternion, transpose it, apply scale, and compute the final transformation matrix $T$ using $T = M \cdot M^T$ (where $M^T$ is the transposed scaled matrix) and set position [S1, unofficial].
    c. Calculate $max\_value = \max_{j \in \{0,1,2,5,6,10\}} |T_{j}|$ [S1, unofficial].
    d. Write center $(x,y,z)$ and scale $s$ to `centerAndScaleData` at offset `loadedVertexCount * 4 + i * 4` [S1, unofficial].
    e. Write scaled covariance values to `covAndColorData` at offset `loadedVertexCount * 8 + i * 8` (using `int16` view) [S1, unofficial].
    f. Write color values to `covAndColorData` (using `uint8` view) [S1, unofficial].
5.  **Chunked Upload:**
    a. Calculate chunk dimensions based on `bufferTextureWidth` and remaining `vertexCount` [S1, unofficial].
    b. Loop while `vertexCount > 0`:
        i. Determine `width`, `height`, `xoffset`, `yoffset` [S1, unofficial].
        ii. Upload data using `gl.texSubImage2D` with `gl.RGBA`/`gl.FLOAT` for center/scale and `gl.RGBA_INTEGER`/`gl.UNSIGNED_INT` for cov/color [S1, unofficial].
        iii. Update `loadedVertexCount` and decrement `vertexCount` [S1, unofficial].
6.  **Matrix Transfer:** After texture upload, send the computed transformation matrices (as `Float32Array`) to the worker thread via `postMessage` with method `'push'` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def upload_splat_data(buffer, vertex_count, max_vertexes, loaded_vertex_count, buffer_texture_width):
    # Clamp vertex count
    if loaded_vertex_count + vertex_count > max_vertexes:
        vertex_count = max_vertexes - loaded_vertex_count
    if vertex_count <= 0:
        return

    # Initialize GL if needed
    if not gl_initialized:
        init_gl(vertex_count)
        gl_initialized = True

    # Prepare CPU buffers
    center_and_scale_data = Float32Array(max_vertexes * 4)
    cov_and_color_data = ArrayBuffer(max_vertexes * 8) # Viewed as Int16 and Uint8
    
    # Process each vertex
    for i in range(vertex_count):
        # Extract raw data from buffer (assuming 32-byte stride per splat in raw buffer)
        raw_offset = i * 32
        quaternion = extract_quaternion(buffer, raw_offset)
        
        # Compute transformation matrix T
        rotation_matrix = quaternion_to_matrix(quaternion)
        rotation_matrix.transpose()
        rotation_matrix.scale(scale_factors)
        temp_matrix = rotation_matrix.clone()
        rotation_matrix.transpose()
        rotation_matrix.premultiply(temp_matrix)
        rotation_matrix.set_position(center)
        T = rotation_matrix
        
        # Calculate max value for normalization
        cov_indices = [0, 1, 2, 5, 6, 10]
        max_value = 0.0
        for idx in cov_indices:
            val = abs(T.elements[idx])
            if val > max_value:
                max_value = val
        
        # Write Center and Scale
        dest_offset_cs = loaded_vertex_count * 4 + i * 4
        center_and_scale_data[dest_offset_cs + 0] = T.position.x
        center_and_scale_data[dest_offset_cs + 1] = T.position.y
        center_and_scale_data[dest_offset_cs + 2] = T.position.z
        center_and_scale_data[dest_offset_cs + 3] = max_value / 32767.0
        
        # Write Covariance (Int16)
        dest_offset_cov = loaded_vertex_count * 8 + i * 8
        cov_view = Int16Array(cov_and_color_data.buffer)
        for j, idx in enumerate(cov_indices):
            cov_view[dest_offset_cov + j] = int(T.elements[idx] * 32767.0 / max_value)
            
        # Write Color (Uint8) - assuming color is next in buffer or derived
        # Note: Exact color extraction logic from raw buffer not fully detailed in source snippet
        # but implied to be written to cov_and_color_data uint8 view
        color_view = Uint8Array(cov_and_color_data.buffer)
        # Placeholder for color extraction from raw buffer
        # color_view[dest_offset_cov + 4] = raw_color_r
        # ...

    # Chunked Upload
    remaining_vertices = vertex_count
    while remaining_vertices > 0:
        # Calculate chunk size based on buffer_texture_width
        width = min(buffer_texture_width, remaining_vertices)
        height = 1 # Assuming 1D texture strip per chunk for simplicity, or 2D block
        # Actual height/offset calculation depends on buffer_texture_width logic
        # For example: height = ceil(remaining_vertices / buffer_texture_width)
        
        # Upload Center/Scale
        gl.tex_sub_image_2d(
            target=gl.TEXTURE_2D,
            level=0,
            xoffset=0,
            yoffset=0,
            width=width,
            height=height,
            format=gl.RGBA,
            type=gl.FLOAT,
            pixels=center_and_scale_data.subarray(loaded_vertex_count * 4, (loaded_vertex_count + remaining_vertices) * 4)
        )
        
        # Upload Cov/Color
        gl.tex_sub_image_2d(
            target=gl.TEXTURE_2D,
            level=0,
            xoffset=0,
            yoffset=0,
            width=width,
            height=height,
            format=gl.RGBA_INTEGER,
            type=gl.UNSIGNED_INT,
            pixels=cov_and_color_data.subarray(loaded_vertex_count * 8, (loaded_vertex_count + remaining_vertices) * 8)
        )
        
        loaded_vertex_count += remaining_vertices
        remaining_vertices = 0 # In this simplified loop, process all at once or adjust logic for true chunking

    # Send Matrices to Worker
    matrices = Float32Array(vertex_count * 16)
    # Populate matrices with T.elements
    worker.postMessage({'method': 'push', 'data': matrices})
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If `max_value` is 0, the scale and covariance normalization will result in NaN or zero. A guard is required [G].
*   **Buffer Alignment:** The raw buffer assumes a 32-byte stride per splat. Misalignment will corrupt quaternion and color extraction [S1, unofficial].
*   **Integer Overflow:** Covariance values scaled by 32767.0 must fit within `int16` range [-32768, 32767]. Large covariance values may clip [S1, unofficial].

## Subtopics

### Volume Texture Creation
General methods for creating volume textures.

## Operating characteristics
*   **Time Complexity:** $O(V)$ where $V$ is the number of vertices, due to per-vertex matrix computation and buffer population.
*   **Memory Complexity:** $O(V)$ for CPU buffers (`centerAndScaleData`, `covAndColorData`) and GPU texture storage.
*   **Performance:** Chunked upload prevents blocking the main thread for large datasets. Sending matrices to a worker allows parallel processing [S1, unofficial].
*   **Strengths:** Efficient memory layout for GPU sampling; separates heavy matrix math from upload.
*   **Limitations:** Requires careful handling of buffer views and normalization; limited by `maxVertexes` [S1, unofficial].

## Background
This method originates from the implementation of 3D Gaussian Splatting in web-based environments, specifically within the `aframe-gaussian-splatting` library [S1, unofficial]. It adapts desktop GPU techniques for WebGL constraints, using chunked uploads and worker threads to maintain performance [S1, unofficial].

## Sources
[S1] quadjr/aframe-gaussian-splatting, https://github.com/quadjr/aframe-gaussian-splatting, fetched 2026-11-04 (unofficial)
