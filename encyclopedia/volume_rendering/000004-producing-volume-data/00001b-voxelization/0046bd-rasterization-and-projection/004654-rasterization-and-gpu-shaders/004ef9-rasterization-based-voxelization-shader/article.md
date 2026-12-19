# Rasterization-based Voxelization Shader

Also called: GVShader, Geometry Volume (GV) Shader

## Overview
A fragment shader that rasterizes 3D geometry directly into a 3D voxel grid by mapping clip-space coordinates to integer grid indices and writing occupancy or shading data to a structured buffer [S1, unofficial][S2, unofficial]. It differs from standard 2D rasterization by projecting geometry onto a 3D volume, often using atomic operations to handle overlapping fragments [S2, unofficial]. Unlike geometric voxelization methods that rely on conservative rasterization or explicit intersection tests, this method leverages the GPU's fixed-function rasterizer combined with shader-based coordinate mapping [G].

## How it works

### Inputs and Outputs
**Inputs:**
- Vertex positions and normals from the geometry mesh [S2, unofficial].
- Grid resolution parameters: `_CVCT_GridResolutionI` (integer) or `_LPV_GridResolution` (integer) [S1, unofficial][S2, unofficial].
- Transformation matrices: `UNITY_MATRIX_MV` (Model-View) for normal transformation [S1, unofficial]; `_LPV_WorldToLightLocalMatrix` for light-space normal transformation [S2, unofficial].
- Optional orientation flags: `ORIENTATION_2` or `ORIENTATION_3` [S2, unofficial].

**Outputs:**
- `_CVCT_gv`: A `RWStructuredBuffer<int>` storing binary occupancy (1 if voxel is hit) [S1, unofficial].
- `_RSM_gv`: A `RWStructuredBuffer<int>` storing spherical harmonic coefficients weighted by normal [S2, unofficial].

### Data Structures
- **Structured Buffer (`RWStructuredBuffer<int>`)**: A GPU-accessible array of integers [G].
  - `_CVCT_gv`: 1D buffer, size equal to total voxel count ($Resolution^3$) [S1, unofficial].
  - `_RSM_gv`: 1D buffer, size equal to $4 \times Resolution^3$ (4 integers per voxel for SH coefficients) [S2, unofficial].

### Steps

1.  **Vertex Shader**: Transform vertex position to clip space and normal to world space [S2, unofficial].
    - Position: $v_{clip} = UnityObjectToClipPos(v_{vertex})$ [S1, unofficial].
2.  **Clip-Space Processing**:
    - Extract clip-space position $xyz = v_{clip}.xyz$ [S1, unofficial].
    - Handle reversed Z if applicable: if `UNITY_REVERSED_Z` is defined, $xyz.z = 1 - xyz.z$ [S1, unofficial][S2, unofficial].
3.  **Grid Coordinate Mapping**:
    - Scale Z to grid resolution: $xyz.z *= Resolution \times 0.99999$ [S1, unofficial][S2, unofficial].
    - Cast to integer grid coordinates: $pos = int3(xyz)$ [S1, unofficial].
    - *Note*: The factor `0.99999` prevents out-of-bounds writes due to floating-point precision errors at the boundary [S1, unofficial].
4.  **Orientation Permutation (Optional)**:
    - If `ORIENTATION_2` is defined: $pos = pos.yzx$, reduce factor $r = normal.y$ [S2, unofficial].
    - If `ORIENTATION_3` is defined: $pos = pos.zxy$, reduce factor $r = normal.x$ [S2, unofficial].
5.  **Index Calculation**:
    - Calculate flat index in the buffer: $index = pos.x + Resolution \times (pos.y + Resolution \times pos.z)$ [S1, unofficial][S2, unofficial].
    - For `_RSM_gv`, multiply by 4 to access the 4-component SH block: $index_{sh} = index \times 4$ [S2, unofficial].
6.  **Data Writing**:
    - **Occupancy Mode (`_CVCT_gv`)**: Write `1` to `_CVCT_gv[index]` [S1, unofficial].
    - **Shading Mode (`_RSM_gv`)**:
      - Transform normal to light local space: $n_{light} = normalize(mul((float3x3)_LPV\_WorldToLightLocalMatrix, n_{world}))$ [S2, unofficial].
      - Calculate spherical harmonic coefficients: $sh = dirToCosineLobe(n_{light}) \times SH\_F2I \times (r \times r)$ [S2, unofficial].
      - Atomically add $sh$ components to `_RSM_gv[index_{sh}]` through `_RSM_gv[index_{sh}+3]` [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dir_to_cosine_lobe(dir_xyz):
    c0 = 0.886226925
    c1 = 1.02332671
    return [c0, -c1 * dir_xyz[1], c1 * dir_xyz[2], -c1 * dir_xyz[0]]

def normalize_matrix_vector(matrix, vector):
    x = matrix[0][0]*vector[0] + matrix[0][1]*vector[1] + matrix[0][2]*vector[2]
    y = matrix[1][0]*vector[0] + matrix[1][1]*vector[1] + matrix[1][2]*vector[2]
    z = matrix[2][0]*vector[0] + matrix[2][1]*vector[1] + matrix[2][2]*vector[2]
    length = math.sqrt(x*x + y*y + z*z)
    return [x/length, y/length, z/length]

def compute_voxel_index_and_sh(clip_pos, world_normal, grid_resolution, reversed_z, orientation, sh_f2i, world_to_light_matrix):
    xyz = list(clip_pos)
    if reversed_z:
        xyz[2] = 1.0 - xyz[2]
    xyz[2] *= grid_resolution * 0.99999
    pos = [int(xyz[0]), int(xyz[1]), int(xyz[2])]

    reduce = world_normal[2]
    if orientation == 2:
        pos = [pos[1], pos[2], pos[0]]
        reduce = world_normal[1]
    elif orientation == 3:
        pos = [pos[2], pos[0], pos[1]]
        reduce = world_normal[0]

    index = pos[0] + grid_resolution * (pos[1] + grid_resolution * pos[2])
    sh_index = index * 4

    normal_light = normalize_matrix_vector(world_to_light_matrix, world_normal)
    sh_coeffs = [c * sh_f2i * (reduce * reduce) for c in dir_to_cosine_lobe(normal_light)]
    return index, sh_index, sh_coeffs
```

### Parameters
- `_GridResolution`: Integer resolution of the voxel grid (e.g., 64, 128) [S1, unofficial][S2, unofficial].
- `SH_F2I`: Scaling factor for converting floating-point SH coefficients to integers [S2, unofficial].
- `UNITY_REVERSED_Z`: Boolean flag indicating if the depth buffer uses reversed Z [S1, unofficial].

### Edge Cases and Pitfalls
- **Out-of-bounds writes**: Floating-point precision errors can cause coordinates to equal `GridResolution` exactly. The `0.99999` multiplier prevents this [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
- **Time**: $O(F)$, where $F$ is the number of rasterized fragments, as each fragment computes one grid index and performs a buffer write [S1, unofficial][S2, unofficial].
- **Memory**: $O(R^3)$ for the structured buffer, where $R$ is the grid resolution. Each voxel stores 1 integer (occupancy) or 4 integers (SH coefficients) [S1, unofficial][S2, unofficial].

### Measured Performance
- No specific hardware benchmarks provided in sources [S1, unofficial][S2, unofficial].

### Strengths and Limitations
- **Strengths**: Simple implementation using standard rasterization pipeline; efficient for sparse geometry; supports shading data integration [S1, unofficial][S2, unofficial].
- **Limitations**: Precision issues at boundaries due to floating-point coordinate mapping [S1, unofficial].

### When to Use
- Use when integrating voxelization into a shader-based pipeline (e.g., LPV, CVCT) [S1, unofficial][S2, unofficial].

## Background

### Origin
The method originates from the Cascaded Voxel Cone Tracing (CVCT) and Local Persistent Volumes (LPV) implementations by arigo [S1, unofficial][S2, unofficial].

### History
- **CVCT**: Introduced in `arigo/CascatedVoxelConeTracing` for real-time global illumination using voxel cone tracing [S1, unofficial].
- **LPV**: Extended in `arigo/LPVTest` for persistent local volumes with spherical harmonic shading [S2, unofficial].

### Usage
Used in real-time rendering engines for dynamic global illumination, particularly in Unity-based projects leveraging CVCT or LPV techniques [S1, unofficial][S2, unofficial].

## Sources

[S1] arigo/CascatedVoxelConeTracing, https://github.com/arigo/CascatedVoxelConeTracing, fetched 2026-10-26 (unofficial)
[S2] arigo/LPVTest, https://github.com/arigo/LPVTest, fetched 2026-10-27 (unofficial)
