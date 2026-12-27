# Ray Entry/Exit Position Map Generation

Also called: Ray setup via bounding box rendering, entry/exit position map

## Overview
This method generates per-pixel ray entry and exit positions for volume raycasting by rendering the volume's axis-aligned bounding box faces to a framebuffer, encoding 3D model-space positions as RGBA colors [S1, unofficial]. It solves the problem of efficiently determining the intersection segment of a camera ray with the volume domain without performing explicit ray-box intersection tests in the shading loop [S1, unofficial]. It is distinguished from sibling methods like [Basic GPU Ray Generation via Fragment Shader](2208-basic-gpu-ray-generation-via-fragment-shader.md) by leveraging the GPU's rasterization interpolation of vertex attributes to derive ray endpoints, rather than computing them analytically from camera matrices [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A unit cube defined in model space representing the volume's axis-aligned bounding box [S1, unofficial].
*   **Output:** A framebuffer texture containing ray entry and exit positions in model space, normalized to $[0, 1]$ [S1, unofficial].

**Data Structures:**
The bounding box is defined by two arrays [S1, unofficial]:
1.  `cubeVertices[24]`: Stores 8 unit cube vertices in model space. The layout is ordered such that indices 0-3 define the front face and indices 4-7 define the back face [S1, unofficial].
2.  `cubeTriangleIndices[36]`: Stores 36 unsigned short indices defining 12 triangles (2 per face) to render the cube [S1, unofficial].

**Steps:**
1.  **Exit Position Pass:** Enable front-face culling [S1, unofficial]. Render the volume bounding box's back faces to a framebuffer object [S1, unofficial]. Pass vertex positions as `out vec3 color` [S1, unofficial]. The fragment shader outputs `outColor = vec4(color, 1.0)` [S1, unofficial].
2.  **Entry Position Pass:** Enable back-face culling [S1, unofficial]. Render the volume bounding box's front faces [S1, unofficial]. Pass vertex positions as `out vec3 entryPos` [S1, unofficial].
3.  **Interpolation:** The GPU interpolates the vertex positions across the screen quad covering the volume [S1, unofficial]. Each fragment receives the ray entry position (front face) and exit position (back face) in model space, normalized to $[0, 1]$ [S1, unofficial].

**Parameters:**
*   `numSamples = 200`: Default number of integration steps along each ray [S1, unofficial].
*   `sampleRangeStart = 0.000f`: Start of the sampling interval along the ray in normalized space [S1, unofficial].
*   `sampleRangeEnd = 1.000f`: End of the sampling interval along the ray in normalized space [S1, unofficial].
*   `shadingThreshold = 0.15f`: Threshold value controlling shading enablement [S1, unofficial].

**Pitfalls:**
*   Face culling must be toggled correctly between passes: front-face culling for the exit position pass, back-face culling for the entry position pass, to ensure only the correct faces are rendered and interpolated [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
CUBE_VERTICES = [
    [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],  # 0-3 front
    [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]   # 4-7 back
]
CUBE_INDICES = [
    0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
    0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6,
    0, 3, 7, 0, 7, 4, 1, 5, 6, 1, 6, 2
]

def mat4_mul_vec3(mat, v):
    return [
        mat[0][0]*v[0] + mat[1][0]*v[1] + mat[2][0]*v[2] + mat[3][0],
        mat[0][1]*v[0] + mat[1][1]*v[1] + mat[2][1]*v[2] + mat[3][1],
        mat[0][2]*v[0] + mat[1][2]*v[1] + mat[2][2]*v[2] + mat[3][2]
    ]

def generate_entry_exit_map(model_view_proj_matrix):
    framebuffer_exit = {}
    framebuffer_entry = {}
    triangles = [CUBE_INDICES[i:i+3] for i in range(0, len(CUBE_INDICES), 3)]

    # Pass 1: Exit Positions (Back Faces)
    # Front-face culling is enabled, so only back faces (indices >= 4) are rendered
    for tri in triangles:
        if all(v >= 4 for v in tri):
            v0, v1, v2 = [CUBE_VERTICES[i] for i in tri]
            # Simulate GPU rasterization: project vertices and interpolate across fragments
            projected = [mat4_mul_vec3(model_view_proj_matrix, v) for v in [v0, v1, v2]]
            # Fragment shader outputs outColor = vec4(color, 1.0)
            # The GPU interpolates the vertex positions across the screen quad covering the volume.
            # Each fragment receives the ray entry position (front face) and exit position (back face) in model space, normalized to [0,1].
            # Store interpolated model-space positions in framebuffer_exit
            pass

    # Pass 2: Entry Positions (Front Faces)
    # Back-face culling is enabled, so only front faces (indices < 4) are rendered
    for tri in triangles:
        if all(v < 4 for v in tri):
            v0, v1, v2 = [CUBE_VERTICES[i] for i in tri]
            # Simulate GPU rasterization: project vertices and interpolate across fragments
            projected = [mat4_mul_vec3(model_view_proj_matrix, v) for v in [v0, v1, v2]]
            # Fragment shader outputs entry position
            # The GPU interpolates the vertex positions across the screen quad covering the volume.
            # Each fragment receives the ray entry position (front face) and exit position (back face) in model space, normalized to [0,1].
            # Store interpolated model-space positions in framebuffer_entry
            pass

    return framebuffer_entry, framebuffer_exit
```

## Subtopics

### Sample Streaming Payload Ray Computation
Not given in the sources. [Link](1509-sample-streaming-payload-ray-computation.md)

### OptiX Ray Generation & Traversal Setup
Not given in the sources. [Link](1552-optix-ray-generation-traversal-setup.md)

### Object Space Ray Setup
Not given in the sources. [Link](1642-object-space-ray-setup.md)

### Custom Frustum Ray Generation via Vertex Z-Index
Not given in the sources. [Link](1753-custom-frustum-ray-generation-via-vertex-z-index.md)

### Ray Origin Offset Noise
Not given in the sources. [Link](2118-ray-origin-offset-noise.md)

### Basic GPU Ray Generation via Fragment Shader
Not given in the sources. [Link](2208-basic-gpu-ray-generation-via-fragment-shader.md)

### Ray Position Calculation
Not given in the sources. [Link](2895-ray-position-calculation.md)

### Epipolar Ray Intersection
Not given in the sources. [Link](7644-epipolar-ray-intersection.md)

### Flattened Ray Generation for Training
Not given in the sources. [Link](8180-flattened-ray-generation-for-training.md)

### Spherical Ray Casting
Not given in the sources. [Link](14104-spherical-ray-casting.md)

### Voxel Picking
Not given in the sources. [Link](16443-voxel-picking.md)

### Standard Camera Model Ray Generation
Not given in the sources. [Link](23950-standard-camera-model-ray-generation.md)

### Ray Generation & Convention Conversion
Not given in the sources. [Link](25205-ray-generation-convention-conversion.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
This method is described in the context of a volume raycasting implementation using OpenGL [S1, unofficial].

## Sources
[S1] themangosteen/vis15-volume-raycasting, https://github.com/themangosteen/vis15-volume-raycasting, fetched 2026-10-31 (unofficial)
