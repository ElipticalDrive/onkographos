# Implicit Surface Representation

Also called: Grid-based SDF, Tricubic SDF, Zero-level set surface

## Overview
This method represents an implicit surface as a grid-based Signed Distance Function (SDF) using tricubic interpolation to ensure continuous surface normals [S2]. It defines the surface geometry as the zero-level set of a scalar field [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D grid of scalar values representing the signed distance to the surface at grid vertices [S2].
*   **Output:** A continuous function $f_{implicit}(x, y, z)$ returning the signed distance at any query point, along with its gradient for the surface normal [S2].

**Data Structures:**
*   **Grid:** A 3D array storing scalar distance values at integer coordinates [S2].

**Steps:**
1.  **Grid Construction:** Populate the grid with signed distance values computed from the target geometry [G].
2.  **Cell Lookup:** For a query point $\mathbf{p} = (x, y, z)$, compute the integer grid indices and fractional offsets to locate the surrounding $2 \times 2 \times 2$ cell [G].
3.  **Interpolation:** Evaluate the distance value $d$ at $\mathbf{p}$ using tricubic interpolation of the 8 corner values of the identified cell [S2].
4.  **Normal Calculation:** Compute the gradient $\nabla f_{implicit}(\mathbf{p})$ analytically from the interpolation basis functions and normalize it to obtain the surface normal $\mathbf{n}$ [G].

**Formula:**
The implicit surface is defined as the zero-level set [S1, unofficial]:
$$
S_{implicit} = \left\{ \begin{pmatrix} x \\ y \\ z \end{pmatrix} \in \mathbb{R}^3 \mid f_{implicit}(x, y, z) = 0 \right\}
$$

**Parameters:**
*   **Interpolation Order:** Tricubic [S2].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The sources do not specify boundary handling for points outside the grid [G].
*   **Precision:** Tricubic interpolation ensures continuous normals, which is critical for differentiable rendering [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_tricubic_sdf(grid, point):
    ix, iy, iz = math.floor(point[0]), math.floor(point[1]), math.floor(point[2])
    fx, fy, fz = point[0] - ix, point[1] - iy, point[2] - iz
    
    # Fetch 8 corner values
    v000 = grid[ix, iy, iz]
    v100 = grid[ix+1, iy, iz]
    v010 = grid[ix, iy+1, iz]
    v110 = grid[ix+1, iy+1, iz]
    v001 = grid[ix, iy, iz+1]
    v101 = grid[ix+1, iy, iz+1]
    v011 = grid[ix, iy+1, iz+1]
    v111 = grid[ix+1, iy+1, iz+1]
    
    # Cubic Hermite basis functions and their derivatives
    h0 = 2*fx**3 - 3*fx**2 + 1
    h1 = -2*fx**3 + 3*fx**2
    dh0 = 6*fx**2 - 6*fx
    dh1 = -6*fx**2 + 6*fx
    
    h0y = 2*fy**3 - 3*fy**2 + 1
    h1y = -2*fy**3 + 3*fy**2
    dh0y = 6*fy**2 - 6*fy
    dh1y = -6*fy**2 + 6*fy
    
    h0z = 2*fz**3 - 3*fz**2 + 1
    h1z = -2*fz**3 + 3*fz**2
    dh0z = 6*fz**2 - 6*fz
    dh1z = -6*fz**2 + 6*fz
    
    # Interpolated distance
    distance = (v000*h0*h0y*h0z + v100*h1*h0y*h0z + 
                v010*h0*h1y*h0z + v110*h1*h1y*h0z +
                v001*h0*h0y*h1z + v101*h1*h0y*h1z +
                v011*h0*h1y*h1z + v111*h1*h1y*h1z)
    
    # Gradient components via product rule on basis functions
    dx = (v000*dh0*h0y*h0z + v100*dh1*h0y*h0z +
          v010*dh0*h1y*h0z + v110*dh1*h1y*h0z +
          v001*dh0*h0y*h1z + v101*dh1*h0y*h1z +
          v011*dh0*h1y*h1z + v111*dh1*h1y*h1z)
          
    dy = (v000*h0*dh0y*h0z + v100*h1*dh0y*h0z +
          v010*h0*dh1y*h0z + v110*h1*dh1y*h0z +
          v001*h0*dh0y*h1z + v101*h1*dh0y*h1z +
          v011*h0*dh1y*h1z + v111*h1*dh1y*h1z)
          
    dz = (v000*h0*h0y*dh0z + v100*h1*h0y*dh0z +
          v010*h0*h1y*dh0z + v110*h1*h1y*dh0z +
          v001*h0*h0y*dh1z + v101*h1*h0y*dh1z +
          v011*h0*h1y*dh1z + v111*h1*h1y*dh1z)
          
    norm = math.sqrt(dx**2 + dy**2 + dz**2)
    return distance, (dx/norm, dy/norm, dz/norm)
```

## Operating characteristics
*   **Performance:** Inverse rendering experiments run 30–90 minutes per optimization using 64–256 epochs, 8 views, and batch size 2 on an NVIDIA RTX 4090 [S2].

## Background
This method is used in the implementation based on the `cuda_ad_rgb` backend of Mitsuba 3 [S2]. It follows the approach described in diffsdf [Vicini et al. 2022] [S2]. The underlying concept of implicit surfaces as zero-level sets is a standard mathematical definition [S1, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Path-Space Differentiable Rendering of Implicit Surfaces, https://doi.org/10.1145/3641519.3657473, fetched 2026-10-30
