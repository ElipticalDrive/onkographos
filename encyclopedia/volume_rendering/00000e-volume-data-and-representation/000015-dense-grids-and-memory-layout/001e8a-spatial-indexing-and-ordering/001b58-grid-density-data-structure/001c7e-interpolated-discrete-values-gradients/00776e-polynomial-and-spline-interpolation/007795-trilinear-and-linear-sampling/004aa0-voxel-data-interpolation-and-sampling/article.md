# Voxel Data Interpolation and Sampling

Also called: Sample Grid, Sample Grid Index, Trilinear Volume Interpolation, Voxel Trilinear Interpolation, getNextIntersectColor, getNextIntersectionGradient, getNextIntersectionScalar

## Overview
This method retrieves scalar values, gradients, and transformed colors at arbitrary 3D positions within a dense volume grid by interpolating between stored voxel data [S1, S2, unofficial]. It solves the problem of evaluating continuous fields from discrete grid samples during ray casting or field evaluation [S2, unofficial]. It distinguishes itself from its parent [Trilinear and Linear Sampling](23763-trilinear-and-linear-sampling.md) by explicitly supporting gradient retrieval and transfer function transformation modes, and from its sibling [Grid Cell Collection via Corner Indices](1518-grid-cell-collection-via-corner-indices.md) by providing the full interpolation logic rather than just index calculation [S1, S2, unofficial].

## How it works
**Inputs:**
- Volume grid dimensions: $W$ (width/X), $H$ (height/Y), $D$ (depth/Z) [S4, unofficial].
- Grid data: Scalars stored in a 1D array `scalars` and gradients in a 1D array `gradients` (vectors) [S1, unofficial].
- Query position: $\mathbf{p} = (p_x, p_y, p_z)$ in normalized texture coordinates (range $[0, 1]$) [S4, unofficial] or world space [S1, unofficial].
- Interpolation mode: `INTER_MODE` (1 for trilinear, 2 for nearest neighbor) [S1, unofficial].
- Transfer function mode: `TRN_MODE` (1 for scalar-only input, 2 for scalar + gradient magnitude input) [S1, unofficial].

**Outputs:**
- Interpolated scalar value $s$ [S1, S2, unofficial].
- Interpolated gradient vector $\mathbf{g}$ (if requested) [S1, unofficial].
- Transformed color/opacity based on `TRN_MODE` [S1, unofficial].

**Data Structures:**
The volume data is stored in two vectors: `scalars` (`vector<float>`) and `gradients` (`vector<glm::vec3>`) [S1, unofficial]. The index for a voxel at integer coordinates $(x, y, z)$ is calculated using row-major ordering:
$$ \text{index}(x, y, z) = x + (y \cdot W) + (z \cdot W \cdot H) $$
where $W, H, D$ are the grid dimensions [S1, unofficial].

**Steps:**
1. **Coordinate Mapping:** If the input position $\mathbf{p}$ is in normalized texture coordinates $[0, 1]$, convert to grid coordinates:
   $$ X = p_x \cdot W, \quad Y = p_y \cdot H, \quad Z = p_z \cdot D $$
   [S4, unofficial]. If the input is already in grid coordinates, use directly [S1, unofficial].
2. **Boundary Check:** Compute integer coordinates $i_x = \lfloor X \rfloor, i_y = \lfloor Y \rfloor, i_z = \lfloor Z \rfloor$ [S1, S4, unofficial]. Check if $0 \le i_x < W, 0 \le i_y < H, 0 \le i_z < D$ [S1, unofficial]. If out of bounds, return default value (e.g., $(0,0,0,0)$ for color or $0.0$ for scalar) [S1, S2, unofficial].
3. **Fractional Offsets:** Compute weights for interpolation:
   $$ t_x = X - i_x, \quad t_y = Y - i_y, \quad t_z = Z - i_z $$
   [S4, unofficial].
4. **Neighbor Fetching:** Retrieve the 8 corner values from the grid using the index formula [S1, S4, unofficial].
5. **Interpolation:**
   - If `INTER_MODE` == 2 (nearest neighbor), return the value at $(i_x, i_y, i_z)$ [S1, unofficial].
   - If `INTER_MODE` == 1 (trilinear), perform linear interpolation along the Z-axis for the bottom and top faces, then along Y, then along X [S4, unofficial]:
     $$ LL = \text{lerp}(V(i_x, i_y, i_z), V(i_x, i_y, i_z+1), t_z) $$
     $$ LR = \text{lerp}(V(i_x+1, i_y, i_z), V(i_x+1, i_y, i_z+1), t_z) $$
     $$ UL = \text{lerp}(V(i_x, i_y+1, i_z), V(i_x, i_y+1, i_z+1), t_z) $$
     $$ UR = \text{lerp}(V(i_x+1, i_y+1, i_z), V(i_x+1, i_y+1, i_z+1), t_z) $$
     $$ L = \text{lerp}(LL, UL, t_y) $$
     $$ R = \text{lerp}(LR, UR, t_y) $$
     $$ \text{result} = \text{lerp}(L, R, t_x) $$
     [S4, unofficial].
6. **Gradient Retrieval (Optional):** If gradients are stored, compute the interpolated gradient vector $\mathbf{g}$ using the same trilinear weights applied to the 8 corner gradient vectors [S1, unofficial].
7. **Transfer Function Application (Optional):**
   - If `TRN_MODE` == 1, pass $(s, s)$ to the transfer function [S1, unofficial].
   - If `TRN_MODE` == 2, compute gradient magnitude $|\mathbf{g}|$, clamp to $[0, 1]$, scale by 256, and pass $(s, 256 \cdot |\mathbf{g}|)$ to the transfer function [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(V, p, dims):
    """
    V: 1D list of scalars
    p: tuple (px, py, pz) in normalized [0,1] coordinates
    dims: tuple (W, H, D)
    """
    W, H, D = dims
    
    # 1. Map to grid coordinates
    X = p[0] * W
    Y = p[1] * H
    Z = p[2] * D
    
    # 2. Boundary Check
    iX = math.floor(X)
    iY = math.floor(Y)
    iZ = math.floor(Z)
    
    if iX < 0 or iX >= W or iY < 0 or iY >= H or iZ < 0 or iZ >= D:
        return 0.0
        
    # 3. Fractional Offsets
    tX = X - iX
    tY = Y - iY
    tZ = Z - iZ
    
    # 4. Fetch 8 neighbors
    def get_val(x, y, z):
        idx = x + (y * W) + (z * W * H)
        return V[idx]
        
    v000 = get_val(iX, iY, iZ)
    v100 = get_val(iX+1, iY, iZ)
    v010 = get_val(iX, iY+1, iZ)
    v110 = get_val(iX+1, iY+1, iZ)
    v001 = get_val(iX, iY, iZ+1)
    v101 = get_val(iX+1, iY, iZ+1)
    v011 = get_val(iX, iY+1, iZ+1)
    v111 = get_val(iX+1, iY+1, iZ+1)
    
    # 5. Interpolate along Z
    LL = v000 + tZ * (v001 - v000)
    LR = v100 + tZ * (v101 - v100)
    UL = v010 + tZ * (v011 - v010)
    UR = v110 + tZ * (v111 - v110)
    
    # 6. Interpolate along Y
    L = LL + tY * (UL - LL)
    R = LR + tY * (UR - LR)
    
    # 7. Interpolate along X
    return L + tX * (R - L)

def get_gradient(V_grad, p, dims):
    """
    V_grad: 1D list of vec3 gradients
    Returns interpolated vec3 gradient
    """
    W, H, D = dims
    X = p[0] * W
    Y = p[1] * H
    Z = p[2] * D
    
    iX = math.floor(X)
    iY = math.floor(Y)
    iZ = math.floor(Z)
    
    if iX < 0 or iX >= W or iY < 0 or iY >= H or iZ < 0 or iZ >= D:
        return (0.0, 0.0, 0.0)
        
    tX = X - iX
    tY = Y - iY
    tZ = Z - iZ
    
    def get_grad(x, y, z):
        idx = x + (y * W) + (z * W * H)
        return V_grad[idx]
        
    g000 = get_grad(iX, iY, iZ)
    g100 = get_grad(iX+1, iY, iZ)
    g010 = get_grad(iX, iY+1, iZ)
    g110 = get_grad(iX+1, iY+1, iZ)
    g001 = get_grad(iX, iY, iZ+1)
    g101 = get_grad(iX+1, iY, iZ+1)
    g011 = get_grad(iX, iY+1, iZ+1)
    g111 = get_grad(iX+1, iY+1, iZ+1)
    
    # Interpolate Z
    LL = (g000[0] + tZ*(g001[0]-g000[0]), g000[1] + tZ*(g001[1]-g000[1]), g000[2] + tZ*(g001[2]-g000[2]))
    LR = (g100[0] + tZ*(g101[0]-g100[0]), g100[1] + tZ*(g101[1]-g100[1]), g100[2] + tZ*(g101[2]-g100[2]))
    UL = (g010[0] + tZ*(g011[0]-g010[0]), g010[1] + tZ*(g011[1]-g010[1]), g010[2] + tZ*(g011[2]-g010[2]))
    UR = (g110[0] + tZ*(g111[0]-g110[0]), g110[1] + tZ*(g111[1]-g110[1]), g110[2] + tZ*(g111[2]-g110[2]))
    
    # Interpolate Y
    L = (LL[0] + tY*(UL[0]-LL[0]), LL[1] + tY*(UL[1]-LL[1]), LL[2] + tY*(UL[2]-LL[2]))
    R = (LR[0] + tY*(UR[0]-LR[0]), LR[1] + tY*(UR[1]-LR[1]), LR[2] + tY*(UR[2]-LR[2]))
    
    # Interpolate X
    return (L[0] + tX*(R[0]-L[0]), L[1] + tX*(R[1]-L[1]), L[2] + tX*(R[2]-L[2]))
```

## Subtopics

### [VTK Image Interpolation](18492-vtk-image-interpolation.md)
A family of VTK classes for resampling volume data, distinguishing itself by offering both polynomial (`vtkImageInterpolator`) and windowed sinc (`vtkImageSincInterpolator`) modes to balance cost and spectral fidelity.

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, as it involves a fixed number of arithmetic operations and memory accesses (8 neighbors) [S4, unofficial].
- **Memory Complexity:** $O(N)$ where $N$ is the number of voxels, for storing the scalar and gradient arrays [S1, unofficial].
- **Performance:** Linear interpolation is computationally cheap and cache-friendly due to spatial locality of the 8 neighbors [S4, unofficial]. Nearest neighbor is faster but produces blocky artifacts [S1, unofficial].
- **Strengths:** Simple implementation, smooth results compared to nearest neighbor, supports gradient computation for advanced shading [S1, S4, unofficial].
- **Limitations:** Aliasing artifacts at high frequencies; not suitable for high-fidelity spectral reconstruction compared to sinc methods [S1, unofficial].
- **When to use:** Standard volume rendering where performance is critical and visual quality requirements are moderate [S3, unofficial].
- **When not to use:** When high-frequency detail preservation is required (use sinc) or when exact integer grid access is needed without interpolation [S2, unofficial].

## Background
The method originates from standard computer graphics techniques for texture and volume sampling [S4, unofficial]. It is implemented in various open-source volume ray casting projects, such as the CSE-333-Computer-Graphics-2020 repository, which uses it for retrieving voxel colors and gradients [S1, unofficial]. It is also a core component of field evaluation in modern 3D software like Blender's Geometry Nodes, where it is exposed as the "Sample Grid" node [S2, unofficial]. VTK provides a standardized implementation for scientific visualization [S3, unofficial].

## Sources
[S1] CSE-333-Computer-Graphics-2020/VolumeRayCasting, https://github.com/CSE-333-Computer-Graphics-2020/VolumeRayCasting, fetched 2026-10-26 (unofficial)
[S2] Volume Grids in Geometry Nodes — Blender Developers Blog, https://code.blender.org/2025/10/volume-grids-in-geometry-nodes/, fetched 2026-10-27 (unofficial)
[S3] GhadaDx/Volume-Rendering-VTKjs, https://github.com/GhadaDx/Volume-Rendering-VTKjs, fetched 2026-10-27 (unofficial)
[S4] 3D Texture Only interpolates on Y-Axis, https://gamedev.stackexchange.com/questions/166205, fetched 2026-10-29 (unofficial)
