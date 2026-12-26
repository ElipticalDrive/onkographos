# Rasterization-based Voxelization Shader

Also called: GVShader, Geometry Volume (GV) Shader

## Overview
A fragment shader that rasterizes 3D geometry directly into a 3D voxel grid by mapping clip-space coordinates to integer grid indices and writing occupancy or shading data to a structured buffer [S1, unofficial][S2, unofficial]. It differs from standard 2D rasterization by projecting geometry onto a 3D volume, often using atomic operations to handle overlapping fragments [S2, unofficial]. Unlike geometric voxelization methods that rely on conservative rasterization or explicit intersection tests, this method leverages the GPU's fixed-function rasterizer combined with shader-based coordinate mapping [G].

## How it works

### Inputs and Outputs
**Inputs:**
- Vertex positions and normals from the geometry mesh [S2, unofficial].
- Grid resolution parameter: `_CVCT_GridResolutionI` (integer) or `_LPV_GridResolution` (integer) [S1, unofficial][S2, unofficial].
- Transformation matrix: `_LPV_WorldToLightLocalMatrix` for mapping world normals to light local space [S2, unofficial].
- Optional orientation flags: `ORIENTATION_2` or `ORIENTATION_3` [S2, unofficial].
- Depth buffer layout flag: `UNITY_REVERSED_Z` [S1, unofficial][S2, unofficial].

**Outputs:**
- `_CVCT_gv`: A `RWStructuredBuffer<int>` storing binary occupancy (1 if voxel is hit) [S1, unofficial].
- `_RSM_gv`: A `RWStructuredBuffer<int>` storing spherical harmonic coefficients weighted by normal [S2, unofficial].

### Data Structures
- **Structured Buffer (`RWStructuredBuffer<int>`)**: A GPU-accessible 1D array of integers [G].
  - `_CVCT_gv`: Size $R^3$, where $R$ is the grid resolution [S1, unofficial].
  - `_RSM_gv`: Size $4 \times R^3$, storing 4 integers per voxel for spherical harmonic coefficients [S2, unofficial].

### Steps
1. **Vertex Shader**: Transform vertex position to clip space [S1, unofficial]. For the shading variant, also transform the vertex normal to world space [S2, unofficial].
2. **Clip-Space Processing**: Extract clip-space position $xyz = v_{clip}.xyz$ [S1, unofficial]. If `UNITY_REVERSED_Z` is defined, invert the Z component: $xyz.z = 1 - xyz.z$ [S1, unofficial][S2, unofficial].
3. **Grid Coordinate Mapping**: Scale the Z component to grid resolution: $xyz.z \times= R \times 0.99999$ [S1, unofficial][S2, unofficial]. Cast to integer grid coordinates: $pos = \text{int3}(xyz)$ [S1, unofficial].
4. **Orientation Permutation (Shading Variant Only)**: If `ORIENTATION_2` is defined, permute $pos = pos.yzx$ and set reduction factor $r = normal.y$. If `ORIENTATION_3` is defined, permute $pos = pos.zxy$ and set $r = normal.x$ [S2, unofficial].
5. **Index Calculation**: Compute the flat buffer index: $index = pos.x + R \times (pos.y + R \times pos.z)$ [S1, unofficial][S2, unofficial]. For the shading variant, multiply by 4 to align with the 4-component SH block: $index_{sh} = index \times 4$ [S2, unofficial].
6. **Data Writing**: For occupancy mode, write `1` to `_CVCT_gv[index]` [S1, unofficial]. For shading mode, transform the normal to light local space, compute spherical harmonic coefficients, and atomically add them to `_RSM_gv[index_{sh} \dots index_{sh}+3]` [S2, unofficial].

### Formulas
- $xyz_{z} = \begin{cases} 1 - xyz_{z} & \text{if UNITY\_REVERSED\_Z} \\ xyz_{z} & \text{otherwise} \end{cases}$
- $pos = \lfloor xyz_{z} \times R \times 0.99999 \rfloor$ (applied to the Z component only)
- $index = pos_x + R \times (pos_y + R \times pos_z)$
- $sh = \text{dirToCosineLobe}(n_{light}) \times SH\_F2I \times r^2$
- **Symbols**: $xyz$ clip-space coordinates, $R$ grid resolution, $pos$ integer grid coordinates, $index$ flat buffer index, $n_{light}$ normal in light local space, $r$ reduced normal component, $sh$ spherical harmonic coefficients, $SH\_F2I$ float-to-int scaling factor.

### Parameters
- `_CVCT_GridResolutionI` or `_LPV_GridResolution`: Integer resolution of the voxel grid (e.g., 64, 128) [S1, unofficial][S2, unofficial].
- `SH_F2I`: Scaling factor for converting floating-point SH coefficients to integers [S2, unofficial].
- `UNITY_REVERSED_Z`: Boolean flag indicating if the depth buffer uses reversed Z [S1, unofficial].

### Edge Cases and Pitfalls
- **Out-of-bounds writes**: Floating-point precision errors can cause mapped coordinates to equal `GridResolution` exactly. The `0.99999` multiplier ensures $0 \le pos.z < R$, preventing out-of-bounds buffer writes [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dir_to_cosine_lobe(dir_xyz):
    """Standard SH cosine lobe basis [G]."""
    c0 = 0.886226925
    c1 = 1.02332671
    return [c0, -c1 * dir_xyz[1], c1 * dir_xyz[2], -c1 * dir_xyz[0]]

def normalize_matrix_vector(matrix, vector):
    """Multiply 3x3 matrix by 3-vector and normalize [G]."""
    x = matrix[0][0]*vector[0] + matrix[0][1]*vector[1] + matrix[0][2]*vector[2]
    y = matrix[1][0]*vector[0] + matrix[1][1]*vector[1] + matrix[1][2]*vector[2]
    z = matrix[2][0]*vector[0] + matrix[2][1]*vector[1] + matrix[2][2]*vector[2]
    length = math.sqrt(x*x + y*y + z*z)
    return [x/length, y/length, z/length]

def rasterize_to_voxel_grid(clip_pos, world_normal, grid_resolution, reversed_z, 
                            mode, orientation, sh_f2i, world_to_light_matrix):
    """
    mode: 'occupancy' or 'shading'
    orientation: 0, 2, or 3
    """
    xyz = list(clip_pos)
    if reversed_z:
        xyz[2] = 1.0 - xyz[2]
    
    xyz[2] *= grid_resolution * 0.99999
    pos = [int(xyz[0]), int(xyz[1]), int(xyz[2])]
    
    index = pos[0] + grid_resolution * (pos[1] + grid_resolution * pos[2])
    
    if mode == 'shading':
        normal_light = normalize_matrix_vector(world_to_light_matrix, world_normal)
        reduce = normal_light[2]
        if orientation == 2:
            pos = [pos[1], pos[2], pos[0]]
            reduce = normal_light[1]
        elif orientation == 3:
            pos = [pos[2], pos[0], pos[1]]
            reduce = normal_light[0]
        
        index = pos[0] + grid_resolution * (pos[1] + grid_resolution * pos[2])
        sh_index = index * 4
        sh_coeffs = [c * sh_f2i * (reduce * reduce) for c in dir_to_cosine_lobe(normal_light)]
        return index, sh_index, sh_coeffs
    else:
        return index, None, None
```

## Operating characteristics

### Time and Memory Complexity
- **Time**: $O(F)$, where $F$ is the number of rasterized fragments, as each fragment computes one grid index and performs a single buffer write [S1, unofficial][S2, unofficial].
- **Memory**: $O(R^3)$ for the structured buffer, where $R$ is the grid resolution. Each voxel stores 1 integer (occupancy) or 4 integers (SH coefficients) [S1, unofficial][S2, unofficial].

### Measured Performance
- No specific hardware benchmarks provided in sources [S1, unofficial][S2, unofficial].

### Strengths and Limitations
- **Strengths**: Simple implementation using the standard rasterization pipeline; efficient for sparse geometry; supports direct integration of shading data [S1, unofficial][S2, unofficial].
- **Limitations**: Precision issues at boundaries due to floating-point coordinate mapping [S1, unofficial].

### When to Use
- Use when integrating voxelization into a shader-based pipeline (e.g., LPV, CVCT) where GPU rasterization throughput is preferred over CPU-side geometric traversal [S1, unofficial][S2, unofficial].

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
