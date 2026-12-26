# Raycasting Model Matrix & AABB Planes

Also called: Model matrix AABB computation, Ray-box intersection preparation

## Overview
This method computes a model matrix and axis-aligned bounding box (AABB) intercepts for ray-box intersection in volume raycasting [S1, unofficial]. It prepares the geometric state by normalizing the volume's physical dimensions to a unit extent and calculating the specific plane offsets required for the slab test [S1, unofficial].

## How it works
**Inputs:**
- `m_size`: A 3D vector representing the number of voxels along each axis ($N_x, N_y, N_z$) [S1, unofficial].
- `m_spacing`: A 3D vector representing the physical size of a single voxel along each axis ($\Delta x, \Delta y, \Delta z$) [S1, unofficial].
- `m_origin`: A 3D vector representing the volume's origin offset [S1, unofficial].
- `shift`: A boolean flag indicating whether to apply the origin offset to the plane calculations [S1, unofficial].

**Outputs:**
- `modelMatrix`: A 4×4 transformation matrix composed of translation and scaling components [S1, unofficial].
- `top`: A 3D vector representing the top plane offsets [S1, unofficial].
- `bottom`: A 3D vector representing the bottom plane offsets [S1, unofficial].

**Data Structures:**
- `modelMatrix`: A 4×4 matrix with scaling factors on the main diagonal and translation components in the fourth column [G].
- `top`, `bottom`: 3D vectors representing the plane boundaries along each axis [S1, unofficial].

**Steps:**
1. Compute physical dimensions: $\text{physical\_dims} = \text{m\_size} \times \text{m\_spacing}$ [S1, unofficial].
2. Compute scale factor: $\text{scale\_factor} = \max(\text{physical\_dims}.x, \text{physical\_dims}.y, \text{physical\_dims}.z)$ [S1, unofficial].
3. Compute normalized extent: $\text{extent} = \text{physical\_dims} / \text{scale\_factor}$, ensuring the longest side equals $1$ [S1, unofficial].
4. Compute model matrix: $\text{modelMatrix} = \text{translate}(-\text{m\_origin} / \text{scale\_factor}) \times \text{scale}(0.5 \times \text{extent})$ [S1, unofficial].
5. Compute top plane: $\text{top} = \text{extent} / 2.0 - (\text{m\_origin} / \text{scale\_factor} \text{ if shift else } \mathbf{0})$ [S1, unofficial].
6. Compute bottom plane: $\text{bottom} = -\text{extent} / 2.0 - (\text{m\_origin} / \text{scale\_factor} \text{ if shift else } \mathbf{0})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_model_matrix_and_planes(m_size, m_spacing, m_origin, shift):
    # Step 1: Physical dimensions
    physical_dims = [m_size[i] * m_spacing[i] for i in range(3)]
    # Step 2: Scale factor (longest side)
    scale_factor = max(physical_dims)
    # Step 3: Normalized extent
    extent = [p / scale_factor for p in physical_dims]
    # Step 4: Model matrix components
    translation = [-m_origin[i] / scale_factor for i in range(3)]
    scale_val = [0.5 * e for e in extent]
    # Construct 4x4 matrix (column-major: scale on diagonal, translation in last column)
    model_matrix = [
        [scale_val[0], 0.0, 0.0, 0.0],
        [0.0, scale_val[1], 0.0, 0.0],
        [0.0, 0.0, scale_val[2], 0.0],
        [translation[0], translation[1], translation[2], 1.0]
    ]
    # Step 5 & 6: Top and bottom planes
    origin_shift = [m_origin[i] / scale_factor for i in range(3)] if shift else [0.0, 0.0, 0.0]
    top = [extent[i] / 2.0 - origin_shift[i] for i in range(3)]
    bottom = [-extent[i] / 2.0 - origin_shift[i] for i in range(3)]
    return model_matrix, top, bottom
```

**Parameters:**
- `shift`: Boolean flag that applies the normalized origin offset to the plane calculations [S1, unofficial].

**Edge Cases:**
- Zero `scale_factor` causes division by zero; guard against zero-dimension volumes [G].
- Non-uniform scaling distorts aspect ratios if the ray transformation does not account for the normalized extent [G].

## Subtopics

### [Mesh Bounding Box Calculation](3612-mesh-bounding-box-calculation.md)
Computes the AABB enclosing a mesh from explicit vertex coordinates. It differs from volumetric bounds methods by targeting mesh geometry rather than point clouds or voxel grids, and should be chosen when working with explicit triangle or polygon meshes.

## Operating characteristics
- Time Complexity: $O(1)$ for the matrix and plane computation [G].
- Memory Complexity: $O(1)$ for storing the matrix and plane values [G].
- Strengths: Normalizes the volume to a unit extent for simplified slab tests [S1, unofficial].
- Limitations: Requires recomputation if physical dimensions or origin change; normalization distorts aspect ratios if rays are not transformed accordingly [G].

## Background
This method originates from a GPU-based volume raycasting implementation [S1, unofficial]. It is used to establish the geometric state required for ray-box intersection tests within the rendering pipeline [S1, unofficial].

## Sources
[S1] GitHub - m-pilia/volume-raycasting: Simple visualiser based on GPU ..., https://github.com/m-pilia/volume-raycasting, fetched 2026-10-27 (unofficial)
