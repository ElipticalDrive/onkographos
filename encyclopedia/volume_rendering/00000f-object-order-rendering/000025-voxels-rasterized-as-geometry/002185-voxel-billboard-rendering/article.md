# Voxel Billboard Rendering

Also called: Cloud Volume Billboard Rendering, Instanced Voxel Quad Rendering, Voxel Clouds

## Overview
Voxel Billboard Rendering is a rendering technique that represents a 3D volume using a sparse set of billboards scattered within a voxel grid [S1, S2, unofficial]. It aims to emulate high-end cloud effects efficiently by combining the depth cues of voxel-based light attenuation with the texture detail of billboards, avoiding the performance cost of rendering large numbers of billboards alone [S2, unofficial]. Unlike pure voxel ray-marching or dense cube rendering, this method relies on CPU-side generation and sorting of instanced quads [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume definition (bounds, resolution), a count of billboards to generate, and noise parameters for distribution [S1, S2, unofficial].
*   **Output:** A set of instanced quads submitted to the graphics pipeline, rendered with lighting and post-processing effects [S1, S2, unofficial].

**Data Structures:**
The implementation maintains two primary data structures on the CPU side before upload [S1, unofficial]:
1.  **CloudVolume:** `dimension` (int), `position` (vec3), `xBounds`/`yBounds`/`zBounds` (vec2), `levels` (int), `volId` (GLuint), `instancedQuad` (pointer), `instancedQuadPosVBO` (GLuint), `instancedQuadScaleVBO` (GLuint), `range` (vec3), `voxelSize` (vec3) [S1, unofficial].
2.  **Billboard Data:** `count` (int), `positions` (vector<vec3>), `scales` (vector<float>), `minOffset`/`maxOffset` (vec3), `minScale`/`maxScale` (float), `fluffiness` (float) [S1, unofficial].

**Steps:**
1.  **Initialization:** Create a 3D texture with `glTexStorage3D` using format `GL_R8` and dimensions equal to `CloudVolume.dimension` [S1, unofficial]. Set filters: `GL_TEXTURE_MIN_FILTER` to `GL_LINEAR_MIPMAP_LINEAR`, `GL_TEXTURE_MAG_FILTER` to `GL_LINEAR` [S1, unofficial]. Set wrap modes: `GL_TEXTURE_WRAP_S/T/R` to `GL_CLAMP_TO_EDGE` [S1, unofficial]. Clear GPU memory with `glClearTexImage` for each mip level [S1, unofficial]. Create the base instanced quad geometry (a single quad centered at origin) [S1, unofficial].
2.  **Voxel Size Calculation:** Calculate the physical size of a voxel to map indices to world space:
    $$
    voxelSize = \frac{range}{dimension}
    $$
    Where $range = (xBounds.y - xBounds.x, yBounds.y - yBounds.x, zBounds.y - zBounds.x)$ [S1, unofficial].
3.  **Billboard Generation:** Call `regenerateBillboards(count, minOffset, maxOffset, minScale, maxScale)` [S1, unofficial]. Clear existing `positions` and `scales` lists [S1, unofficial]. Loop $i$ from 0 to $count-1$: generate random position $P_{rand} = Util::genRandomVec3(minOffset, maxOffset)$ [S1, unofficial]; generate random scale $S_{rand} = Util::genRandom(minScale, maxScale)$ [S1, unofficial]; add to lists [S1, unofficial]. Sources [S2, unofficial] describe using a custom Perlin noise function to scatter billboards smoothly rather than purely randomly. A 2D noise function returns two values based on x/y coordinates, and points are gathered and interpolated to create a turbulent distribution [S2, unofficial].
4.  **Billboard Sorting:** To ensure correct transparency blending, billboards must be sorted back-to-front relative to a reference point (e.g., camera) [S1, unofficial]. Call `sortBoards(point)` [S1, unofficial]. Perform a selection sort on the `positions` and `scales` arrays based on distance to the reference point [S1, unofficial].
5.  **GPU Upload:** Call `uploadBillboards()` [S1, unofficial]. If `count` is 0, return early [S1, unofficial]. Bind the Vertex Array Object (VAO) associated with the instanced quad [S1, unofficial]. Upload position data to `instancedQuadPosVBO` with stride $3 \times sizeof(float)$ and divisor 1 [S1, unofficial]. Upload scale data to `instancedQuadScaleVBO` with stride $sizeof(float)$ and divisor 1, applying the `fluffiness` multiplier if not 1.0 [S1, unofficial]. Unbind VAO [S1, unofficial].
6.  **Rendering (Vertex Shader Transformation):** For each instance, the vertex shader constructs a model matrix $M$ to transform the base quad [S1, unofficial]. Initialize $M$ to Identity [S1, unofficial]. Set scale components: $M[0][0] = voxelSize.x$, $M[1][1] = voxelSize.y$, $M[2][2] = voxelSize.z$ [S1, unofficial]. Set translation components: $M[3][0] = voxelPosition.x$, $M[3][1] = voxelPosition.y$, $M[3][2] = voxelPosition.z$ [S1, unofficial]. Compute clip position:
    $$
    gl\_Position = P \times V \times M \times vec4(vertPos, 1.0)
    $$
    Where $P$ is the projection matrix, $V$ is the view matrix, and $vertPos$ is the local quad vertex coordinate [S1, unofficial].
7.  **Lighting and Post-Processing:** Apply post-process effects: dynamic lighting, atmospheric lighting, scattering, and bloom [S2, unofficial]. In some implementations, individual voxels (cubes) are also rendered to provide a base sense of volume, where light rays passing through boxes are dimmed by a scalar amount [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# OpenGL API stubs (defined per evidence)
def glGenTextures(n): return 1
def glBindTexture(target, id): pass
def glTexStorage3D(target, levels, internal_format, width, height, depth): pass
def glTexParameteri(target, pname, param): pass
def glClearTexImage(texture_id, level, format, type, data): pass
def glGenBuffers(n): return 1
def glBindVertexArray(vao_id): pass
def glBindBuffer(target, buf_id): pass
def glBufferData(target, size, data, usage): pass
def glEnableVertexAttribArray(index): pass
def glVertexAttribPointer(index, size, type, normalized, stride, pointer): pass
def glVertexAttribDivisor(index, divisor): pass
def glm_distance(v1, v2): return 1.0
def Util_genRandomVec3(min_x, max_x, min_y, max_y, min_z, max_z): return (0,0,0)
def Util_genRandom(min_val, max_val): return 1.0
def Library_createQuad(): return type('Quad', (), {'vao': 1})

def init_cloud_volume(dimension, xBounds, yBounds, zBounds, mips):
    # Create 3D texture
    volId = glGenTextures(1)
    glBindTexture(GL_TEXTURE_3D, volId)
    glTexStorage3D(GL_TEXTURE_3D, mips, GL_R8, dimension, dimension, dimension)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE)
    for mip in range(mips):
        glClearTexImage(volId, mip, GL_RED, GL_UNSIGNED_BYTE, None)

    # Create base instanced quad geometry
    instancedQuad = Library_createQuad()

    # Create VBOs
    instancedQuadPosVBO = glGenBuffers(1)
    instancedQuadScaleVBO = glGenBuffers(1)

    # Calculate derived fields
    range_vec = (xBounds[1] - xBounds[0], yBounds[1] - yBounds[0], zBounds[1] - zBounds[0])
    voxelSize = (range_vec[0]/dimension, range_vec[1]/dimension, range_vec[2]/dimension)
    return {
        'dimension': dimension, 'position': (0,0,0), 'xBounds': xBounds, 'yBounds': yBounds, 'zBounds': zBounds,
        'levels': mips, 'volId': volId, 'instancedQuad': instancedQuad,
        'instancedQuadPosVBO': instancedQuadPosVBO, 'instancedQuadScaleVBO': instancedQuadScaleVBO,
        'range': range_vec, 'voxelSize': voxelSize
    }

def regenerate_billboards(count, minOffset, maxOffset, minScale, maxScale):
    positions = []
    scales = []
    for i in range(count):
        pos = Util_genRandomVec3(minOffset[0], maxOffset[0], minOffset[1], maxOffset[1], minOffset[2], maxOffset[2])
        scale = Util_genRandom(minScale, maxScale)
        positions.append(pos)
        scales.append(scale)
    return positions, scales

def sort_boards(positions, scales, point):
    count = len(positions)
    for i in range(count):
        minIdx = i
        for j in range(i + 1, count):
            dist_i = glm_distance(positions[minIdx], point)
            dist_j = glm_distance(positions[j], point)
            if dist_i > dist_j:
                minIdx = j
        if i != minIdx:
            positions[i], positions[minIdx] = positions[minIdx], positions[i]
            scales[i], scales[minIdx] = scales[minIdx], scales[i]
    return positions, scales

def upload_billboards(billboards, fluffiness, instancedQuadPosVBO, instancedQuadScaleVBO):
    if billboards['count'] == 0:
        return
    glBindVertexArray(instancedQuad['vao'])

    # Position VBO
    glBindBuffer(GL_ARRAY_BUFFER, instancedQuadPosVBO)
    glBufferData(GL_ARRAY_BUFFER, 12 * billboards['count'], billboards['positions'], GL_DYNAMIC_DRAW)
    glEnableVertexAttribArray(2)
    glVertexAttribPointer(2, 3, GL_FLOAT, False, 12, None)
    glVertexAttribDivisor(2, 1)

    # Scale VBO
    glBindBuffer(GL_ARRAY_BUFFER, instancedQuadScaleVBO)
    if fluffiness != 1.0:
        scales_buf = [s * fluffiness for s in billboards['scales']]
    else:
        scales_buf = billboards['scales']
    glBufferData(GL_ARRAY_BUFFER, 4 * billboards['count'], scales_buf, GL_DYNAMIC_DRAW)
    glEnableVertexAttribArray(3)
    glVertexAttribPointer(3, 1, GL_FLOAT, False, 4, None)
    glVertexAttribDivisor(3, 1)

    glBindVertexArray(0)

def render_billboards(billboards, voxelSize, voxelPosition, P, V):
    # Vertex shader constructs model matrix M
    # M[0][0] = voxelSize.x, M[1][1] = voxelSize.y, M[2][2] = voxelSize.z
    # M[3][0] = voxelPosition.x, M[3][1] = voxelPosition.y, M[3][2] = voxelPosition.z
    # gl_Position = P * V * M * vec4(vertPos, 1.0)
    pass
```

## Operating characteristics
*   **Time Complexity:** Billboard generation is $O(N)$ where $N$ is the count [G]. Sorting is $O(N^2)$ due to the selection sort implementation described [G]. Upload is $O(N)$ [G].
*   **Memory Complexity:** $O(N)$ for storing positions and scales on CPU and GPU [G].
*   **Performance:** More efficient than rendering thousands of individual billboards for texture detail because it scatters them sparsely within a volume [S2, unofficial].
*   **Strengths:** Good balance of visual quality (texture + volume) and performance for sky/cloud rendering [S2, unofficial].

## Background
This technique was developed as a final project for a DirectX class by Brian Geiger and peers, aiming to emulate high-end cloud effects using voxels and billboards [S2, unofficial]. It was presented as "Voxel Clouds" [S2, unofficial].

## Sources
[S1] jaafersheriff/Cloud-Renderer, https://github.com/jaafersheriff/Cloud-Renderer, fetched 2026-10-27 (unofficial)
[S2] Voxel Clouds, https://geigersgit.github.io/clouds.html, fetched 2026-10-30 (unofficial)
