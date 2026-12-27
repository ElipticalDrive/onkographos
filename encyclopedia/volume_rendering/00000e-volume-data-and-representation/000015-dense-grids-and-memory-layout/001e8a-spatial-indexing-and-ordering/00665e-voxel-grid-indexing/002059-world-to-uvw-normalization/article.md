# World to UVW Normalization

Also called: Coordinate Normalization, DCX Mesh Normalization, Voxel Coordinate Normalization, World-to-Grid Normalization

## Overview
World to UVW Normalization maps continuous 3D world coordinates into a normalized discrete grid space, typically $[0, 1]^3$ or $[-1, 1]^3$, to facilitate voxel indexing or texture sampling [S3, S5, unofficial]. It solves the alignment problem between arbitrary geometric extents and the fixed resolution of a volume grid [G]. It differs from [Coordinate Space Conversion](1785-coordinate-space-conversion.md) by explicitly handling the scaling to grid dimensions rather than just basis changes, and from [Voxel Grid Initialization](2168-voxel-grid-initialization.md) by focusing on the runtime coordinate transformation logic rather than memory allocation [G].

## How it works
The method translates and scales world positions based on the bounding volume of the scene or object and the target voxel grid dimensions [S1, S3, unofficial]. The specific formula depends on the target range ($[0,1]$ for texture/voxel indices vs $[-1,1]$ for canonical space) and the source data (meshes vs raw points) [S2, S3, S5, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   World position $P = (x, y, z)$ [S1, S3, S5, unofficial].
    *   Scene bounds: Minimum $(x_{\min}, y_{\min}, z_{\min})$ and Maximum $(x_{\max}, y_{\max}, z_{\max})$ of the geometry [S1, unofficial].
    *   Grid dimensions: $(D_x, D_y, D_z)$ in voxels [S3, unofficial].
    *   Voxel size: $(v_x, v_y, v_z)$ [S3, unofficial].
    *   Grid origin: $(O_x, O_y, O_z)$ [S3, unofficial].
*   **Outputs**:
    *   Normalized coordinates $U = (u, v, w)$ in $[0, 1]^3$ or $[-1, 1]^3$ [S1, S3, S5, unofficial].

### Data Structures
*   **Volume Metadata**:
    *   `vol.dim`: integer array $(D_x, D_y, D_z)$ [S3, unofficial].
    *   `vol.voxel_size`: floating-point array $(v_x, v_y, v_z)$ [S3, unofficial].
    *   `vol.origin`: floating-point array $(O_x, O_y, O_z)$ [S3, unofficial].
*   **Mesh Bounds** (for mesh-based normalization):
    *   `bounding_box.centroid`: computed center point [S2, unofficial].
    *   `bounding_box.extents`: bounding box dimensions used to compute the maximum scale [S2, unofficial].

### Formulas
The method supports multiple target ranges, primarily $[0, 1]$ for voxel indexing and $[-1, 1]$ for canonical space [S3, S5, unofficial].

**Variant A: $[0, 1]$ Range (Voxel Indexing/Texture)**
Used for mapping to voxel indices or 3D texture coordinates [S3, unofficial].

1.  **From World to Voxel Index (Float)**:
    $$ idx_x = \frac{x - O_x}{v_x}, \quad idx_y = \frac{y - O_y}{v_y}, \quad idx_z = \frac{z - O_z}{v_z} $$
    [S3, unofficial].
2.  **Normalization to $[0, 1]$**:
    $$ u = \text{clamp}\left(\frac{idx_x}{D_x - 1}, 0.0, 1.0\right), \quad v = \text{clamp}\left(\frac{idx_y}{D_y - 1}, 0.0, 1.0\right), \quad w = \text{clamp}\left(\frac{idx_z}{D_z - 1}, 0.0, 1.0\right) $$
    [S3, unofficial].

**Variant B: $[-1, 1]$ Range (Canonical Space/AABB)**
Used for normalizing points relative to an Axis-Aligned Bounding Box (AABB) [S5, unofficial].
$$ P_{norm} = (P - P_{min}) \cdot \frac{2}{P_{max} - P_{min}} - 1 $$
Where $P_{min}$ and $P_{max}$ are the min/max corners of the AABB [S5, unofficial].

**Variant C: Smokeview/Interactive Translation**
Specific formulas used in Smokeview for interactive coordinate system translation based on mouse input [S1, unofficial]:
$$ \hat{x} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}, \quad \hat{y} = \frac{y - y_{\min}}{y_{\max} - y_{\min}}, \quad \hat{z} = \frac{z - z_{\min}}{z_{\max} - z_{\min}} $$
Where $x_{min}, x_{max}$ etc. are the smallest/largest coordinates considering all meshes [S1, unofficial]. (Note: The source contains a typographical error in the denominator, written as $xy_{\max}$ and $xyz_{\max}$; the standard range notation is applied here [S1, unofficial]).

### Parameters
*   **Margin Factor**: In DCX Mesh Normalization, a scaling factor of $0.45$ is applied after centering to leave margin within the unit cube [S2, unofficial].
*   **Resolution**: Screen resolution $(uResolution)$ is used in UV normalization to adjust for aspect ratio [S4, unofficial].

### Pseudocode
The following implementation covers the standard Voxel Grid Normalization ($[0,1]$) and AABB Normalization ($[-1,1]$) [S2, S3, S5, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normalize_world_to_uvw_01(world_pos, vol_origin, vol_voxel_size, vol_dim):
    """
    Normalizes world position to [0, 1] range based on voxel grid metadata.
    Implements the logic from [S3, unofficial].
    """
    # 1. Compute inverse voxel sizes (safe division)
    inv_vx = 1.0 / vol_voxel_size[0] if vol_voxel_size[0] != 0.0 else 0.0
    inv_vy = 1.0 / vol_voxel_size[1] if vol_voxel_size[1] != 0.0 else 0.0
    inv_vz = 1.0 / vol_voxel_size[2] if vol_voxel_size[2] != 0.0 else 0.0

    # 2. Compute voxel indices relative to origin
    idx_x = (world_pos[0] - vol_origin[0]) * inv_vx
    idx_y = (world_pos[1] - vol_origin[1]) * inv_vy
    idx_z = (world_pos[2] - vol_origin[2]) * inv_vz

    # 3. Compute dimension minus one as floats
    dimm1_x = float(vol_dim[0] - 1)
    dimm1_y = float(vol_dim[1] - 1)
    dimm1_z = float(vol_dim[2] - 1)

    # Guard against degenerate dim=1 to prevent division by zero [G]
    if dimm1_x == 0: dimm1_x = 1.0
    if dimm1_y == 0: dimm1_y = 1.0
    if dimm1_z == 0: dimm1_z = 1.0

    # 4. Normalize and clamp to [0, 1]
    u = max(0.0, min(1.0, idx_x / dimm1_x))
    v = max(0.0, min(1.0, idx_y / dimm1_y))
    w = max(0.0, min(1.0, idx_z / dimm1_z))

    return (u, v, w)

def normalize_aabb(world_pos, aabb_min, aabb_max):
    """
    Normalizes world position to [-1, 1] range based on AABB.
    Implements the logic from [S5, unofficial].
    """
    extent_x = aabb_max[0] - aabb_min[0]
    extent_y = aabb_max[1] - aabb_min[1]
    extent_z = aabb_max[2] - aabb_min[2]

    # Guard against zero extent [G]
    inv_extent_x = 1.0 / extent_x if extent_x != 0.0 else 0.0
    inv_extent_y = 1.0 / extent_y if extent_y != 0.0 else 0.0
    inv_extent_z = 1.0 / extent_z if extent_z != 0.0 else 0.0

    x = (world_pos[0] - aabb_min[0]) * (2.0 * inv_extent_x) - 1.0
    y = (world_pos[1] - aabb_min[1]) * (2.0 * inv_extent_y) - 1.0
    z = (world_pos[2] - aabb_min[2]) * (2.0 * inv_extent_z) - 1.0

    return (x, y, z)

def normalize_mesh_to_unit_cube(mesh_vertices):
    """
    Normalizes a mesh to fit within a specific scale and center,
    handling multi-mesh scenes by concatenating geometries [S2, unofficial].
    """
    if not mesh_vertices:
        return []

    # 1. Compute bounding box of all vertices
    min_v = (min(v[0] for v in mesh_vertices), min(v[1] for v in mesh_vertices), min(v[2] for v in mesh_vertices))
    max_v = (max(v[0] for v in mesh_vertices), max(v[1] for v in mesh_vertices), max(v[2] for v in mesh_vertices))

    # 2. Compute center and extents
    centroid = ((min_v[0] + max_v[0]) / 2.0, (min_v[1] + max_v[1]) / 2.0, (min_v[2] + max_v[2]) / 2.0)
    extents = (max_v[0] - min_v[0], max_v[1] - min_v[1], max_v[2] - min_v[2])
    max_extent = max(extents[0], extents[1], extents[2])

    # 3. Apply translation to center at origin
    # 4. Apply scale: 2.0 / scale * 0.45
    # The factor 0.45 leaves margin after normalizing to unit cube [S2, unofficial]
    scale_factor = 2.0 / max_extent * 0.45 if max_extent != 0.0 else 0.0

    normalized = []
    for v in mesh_vertices:
        translated = (v[0] - centroid[0], v[1] - centroid[1], v[2] - centroid[2])
        scaled = (translated[0] * scale_factor, translated[1] * scale_factor, translated[2] * scale_factor)
        normalized.append(scaled)

    return normalized
```

### Edge Cases and Pitfalls
*   **Zero Voxel Size**: If `vol.voxel_size` contains zero, division by zero occurs. The source code returns a zero vector and triggers debug prints [S3, unofficial].
*   **Dimension 1**: If a grid dimension is 1, `dim - 1` is 0, causing division by zero in normalization. A guard is required [G].
*   **Degenerate AABB**: If `aabb_max == aabb_min`, the extent is zero. A guard is required to prevent division by zero [G].
*   **Multi-Mesh Scenes**: When handling multiple meshes, geometries must be concatenated or bounds aggregated before computing the global center and scale [S2, unofficial].

## Subtopics

### [Texture Coordinate Conversion](3581-texture-coordinate-conversion.md)
Texture Coordinate Conversion maps spatial positions (typically in world, model, or object space) into normalized texture coordinates in the $[0, 1]^3$ range required for 3D texture sampling. It solves the alignment problem between continuous geometric vertices or ray origins and the discrete texel grid of a volume texture. It differs from [Voxel Texture Atlas UV Mapping](4162-voxel-texture-atlas-uv-mapping.md) by operating on continuous 3D volumes rather than 2D atlas faces.

### UV Coordinate Normalization and Aspect Ratio Adjustment
This variant normalizes UV coordinates to $[0, 1]$, shifts them to be centered at $(0, 0)$, and adjusts them to the current aspect ratio of the screen to prevent stretching [S4, unofficial]. It uses uniforms `uResolution` (window width, height) and `uTime` (time since rendering) [S4, unofficial]. This ensures the raymarched scene appears correct regardless of screen resolution [S4, unofficial].

### AABB Normalization
Normalizes points from world coordinates to the $[-1, 1]$ range based on an Axis-Aligned Bounding Box (AABB) [S5, unofficial]. The formula is $P_{norm} = (P - min) \cdot \frac{2}{max - min} - 1$, where $min=aabb[0]$ and $max=aabb[1]$ [S5, unofficial].

### Grid Digitization
Normalizes continuous 3D world positions to discrete 2D map grid coordinates $(u,v)$ using the map resolution $s$ [S6]. It aggregates pixel features $c_i$ mapped to grid position $(u,v)$ into a single feature vector $m(u,v)$ using averaging [S6]. The mapping is defined by $X_{(u,v)} = \{ c_{h,w} \in C_t \mid u = \lfloor q_x(h,w)/s \rceil, v = \lfloor q_y(h,w)/s \rceil \}$ [S6].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per point. The operations involve basic arithmetic (subtraction, multiplication, division, clamp) [G].
*   **Memory Complexity**: $O(1)$ auxiliary memory. Requires storing bounding box or grid metadata [G].
*   **Strengths**: Fast, deterministic mapping; essential for GPU texture sampling and voxel traversal [G].
*   **Limitations**: Requires accurate bounding box or grid metadata; sensitive to zero-dimension or zero-voxel-size edge cases [G].
*   **When to use**: When sampling 3D textures, computing voxel indices, or initializing canonical space for neural rendering [G].
*   **When not to use**: When the scene topology is highly dynamic and bounding box computation is too expensive; consider spatial hashing instead [G].

## Background
The method originates from early volume visualization tools like Smokeview, which used coordinate normalization for interactive scene translation and scaling based on mouse input [S1, unofficial]. The technique is implemented in the cuVRender engine for the voxel indexing step [S3, unofficial], in the DCX pipeline for mesh normalization [S2, unofficial], and in the 4DGS framework for AABB normalization [S5, unofficial].

## Sources
[S1] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S2] jjjkkyz/DCx, https://github.com/jjjkkyz/DCx, fetched 2026-10-26 (unofficial)
[S3] Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, https://github.com/Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, fetched 2026-10-27 (unofficial)
[S4] Painting with Math: A Gentle Study of Raymarching, https://blog.maximeheckel.com/posts/painting-with-math-a-gentle-study-of-raymarching/, fetched 2026-10-27 (unofficial)
[S5] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S6] Renderable Neural Radiance Map for Visual Navigation, https://doi.org/10.1109/cvpr52729.2023.00878, fetched 2026-10-26
