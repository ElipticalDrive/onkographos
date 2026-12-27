# RBF Surface Reconstruction

Also called: Explicit to Implicit Surface Reconstruction via Radial Basis Functions, Triharmonic Kernel SDF Reconstruction

## Overview
RBF Surface Reconstruction is a method to reconstruct a regular mesh with a Signed Distance Function (SDF) from an input point cloud that includes coordinates and normals [S1, unofficial]. It differs from sibling methods like [Depth Buffer Sign Determination](16360-depth-buffer-sign-determination.md) by constructing a global implicit field via radial basis function interpolation rather than using local geometric tests or ray casting to determine sign [S1, unofficial].

## How it works
**Inputs:**
- Point cloud file in VTK VTP format containing `nump` points [S1, unofficial].
- Each point has 3D coordinates $(x, y, z)$ and a normal vector $(n_x, n_y, n_z)$ [S1, unofficial].
- Grid resolution `mesh_size` (N x N x N) [S1, unofficial].
- Bounding box boundaries: $x_{lo}, x_{hi}, y_{lo}, y_{hi}, z_{lo}, z_{hi}$ [S1, unofficial].

**Outputs:**
- A VTK ASCII Rectilinear Grid file containing the SDF scalar field `ls_phi` [S1, unofficial].

**Data Structures:**
- `pc_coord`: List of $nump$ points, each with 3 doubles $(x, y, z)$ [S1, unofficial].
- `pc_norm`: List of $nump$ points, each with 3 doubles $(n_x, n_y, n_z)$ [S1, unofficial].
- `K`: Square matrix of size $2 \cdot nump \times 2 \cdot nump$ [S1, unofficial].
- `d`: Vector of size $2 \cdot nump$ [S1, unofficial].
- `rbf_weight`: Vector of size $2 \cdot nump$ storing the solution weights [S1, unofficial].
- `mesh_ls`: Vector of size $mesh\_size^3$ storing the SDF values [S1, unofficial].

**Parameters:**
- `EPS`: Small constant for offsetting points along normals. Value: $0.1$ [S1, unofficial].
- `mesh_size`: Resolution of the output grid along each axis [S1, unofficial].
- `xbinsize`, `ybinsize`, `zbinsize`: Grid spacing calculated as $(x_{hi} - x_{lo}) / mesh\_size$, etc. [S1, unofficial].

**Kernel Function:**
The triharmonic kernel is defined as:
$$ K(r) = r^3 $$
where $r$ is the Euclidean distance between two points [S1, unofficial].

**Steps:**
1. **Parse Input:** Read the VTP file. Identify `nump` from the `<Piece>` header [S1, unofficial]. Read `nump` coordinates into `pc_coord` and `nump` normals into `pc_norm` [S1, unofficial].
2. **Calculate Grid Spacing:** Compute `xbinsize`, `ybinsize`, and `zbinsize` using the bounding box and `mesh_size` [S1, unofficial].
3. **Construct System Matrix:** Initialize matrix $K$ of size $2 \cdot nump \times 2 \cdot nump$ and vector $d$ of size $2 \cdot nump$ [S1, unofficial].
4. **Populate Matrix and Target Vector:** For each row index $i$ from $0$ to $2 \cdot nump - 1$: Determine the source point position $(x_1, y_1, z_1)$ [S1, unofficial]. If $i < nump$: $(x_1, y_1, z_1) = pc\_coord[i]$ [S1, unofficial]. If $i \ge nump$: Let $l = i - nump$. $(x_1, y_1, z_1) = pc\_coord[l] + EPS \cdot pc\_norm[l]$ [S1, unofficial]. Set target value $d[i]$ [S1, unofficial]. If $i < nump$: $d[i] = 0.0$ [S1, unofficial]. If $i \ge nump$: $d[i] = EPS$ [S1, unofficial]. For each column index $j$ from $0$ to $2 \cdot nump - 1$: Determine the reference point position $(x_2, y_2, z_2)$ [S1, unofficial]. If $j < nump$: $(x_2, y_2, z_2) = pc\_coord[j]$ [S1, unofficial]. If $j \ge nump$: Let $l = j - nump$. $(x_2, y_2, z_2) = pc\_coord[l] + EPS \cdot pc\_norm[l]$ [S1, unofficial]. Calculate distance $r = \sqrt{(x_1-x_2)^2 + (y_1-y_2)^2 + (z_1-z_2)^2}$ [S1, unofficial]. Set $K[i, j] = r^3$ [S1, unofficial].
5. **Solve for Weights:** Compute $w = K^{-1} d$ [S1, unofficial]. Store the result in `rbf_weight` [S1, unofficial].
6. **Evaluate SDF on Grid:** For each grid point $(i, j, k)$ where $i, j, k \in [0, mesh\_size)$: Calculate grid coordinates: $mx = x_{lo} + i \cdot xbinsize$, $my = y_{lo} + j \cdot ybinsize$, $mz = z_{lo} + k \cdot zbinsize$ [S1, unofficial]. Initialize $mphi = 0.0$ [S1, unofficial]. Sum contributions from original points: For $l$ from $0$ to $nump - 1$: Calculate $r = \text{distance}((mx, my, mz), pc\_coord[l])$ [S1, unofficial]. $mphi += rbf\_weight[l] \cdot r^3$ [S1, unofficial]. Sum contributions from offset points: For $l$ from $0$ to $nump - 1$: Calculate offset position: $p_{off} = pc\_coord[l] + EPS \cdot pc\_norm[l]$ [S1, unofficial]. Calculate $r = \text{distance}((mx, my, mz), p_{off})$ [S1, unofficial]. $mphi += rbf\_weight[l + nump] \cdot r^3$ [S1, unofficial]. Store $mphi$ in `mesh_ls` at index $k \cdot mesh\_size^2 + j \cdot mesh\_size + i$ [S1, unofficial].
7. **Output:** Write the result to a VTK ASCII Rectilinear Grid file with dimensions `mesh_size` x `mesh_size` x `mesh_size`, coordinate arrays, and scalar data `ls_phi` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def triharmonic_kernel(r: float) -> float:
    return r * r * r

def distance(x1: float, y1: float, z1: float, x2: float, y2: float, z2: float) -> float:
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2 + (z1 - z2)**2)

def solve_linear_system(K: list, d: list) -> list:
    """Gaussian elimination with partial pivoting [G]."""
    n = len(d)
    # Augmented matrix
    A = [K[i][:] + [d[i]] for i in range(n)]
    for i in range(n):
        # Partial pivoting
        max_row = i
        for k in range(i + 1, n):
            if abs(A[k][i]) > abs(A[max_row][i]):
                max_row = k
        A[i], A[max_row] = A[max_row], A[i]
        pivot = A[i][i]
        if abs(pivot) < 1e-12:
            raise ValueError("Matrix is singular or nearly singular.")
        for j in range(i, n + 1):
            A[i][j] /= pivot
        for k in range(n):
            if k != i:
                factor = A[k][i]
                for j in range(i, n + 1):
                    A[k][j] -= factor * A[i][j]
    return [A[i][n] for i in range(n)]

def solve_rbf_surface_reconstruction(
    pc_coord: list, 
    pc_norm: list, 
    mesh_size: int, 
    xlo: float, xhi: float, 
    ylo: float, yhi: float, 
    zlo: float, zhi: float, 
    eps: float = 0.1
) -> list:
    nump = len(pc_coord)
    
    # Calculate grid bin sizes
    xbinsize = (xhi - xlo) / mesh_size
    ybinsize = (yhi - ylo) / mesh_size
    zbinsize = (zhi - zlo) / mesh_size
    
    # Construct system matrix K and target vector d
    size = 2 * nump
    K = [[0.0] * size for _ in range(size)]
    d = [0.0] * size
    
    for i in range(size):
        if i < nump:
            x1, y1, z1 = pc_coord[i]
            d[i] = 0.0
        else:
            l = i - nump
            x1 = pc_coord[l][0] + eps * pc_norm[l][0]
            y1 = pc_coord[l][1] + eps * pc_norm[l][1]
            z1 = pc_coord[l][2] + eps * pc_norm[l][2]
            d[i] = eps
            
        for j in range(size):
            if j < nump:
                x2, y2, z2 = pc_coord[j]
            else:
                l = j - nump
                x2 = pc_coord[l][0] + eps * pc_norm[l][0]
                y2 = pc_coord[l][1] + eps * pc_norm[l][1]
                z2 = pc_coord[l][2] + eps * pc_norm[l][2]
                
            r = distance(x1, y1, z1, x2, y2, z2)
            K[i][j] = triharmonic_kernel(r)
            
    # Solve for weights w = K^-1 * d
    rbf_weight = solve_linear_system(K, d)
    
    # Evaluate SDF on the regular grid
    mesh_ls = [0.0] * (mesh_size * mesh_size * mesh_size)
    
    for i in range(mesh_size):
        mx = xlo + i * xbinsize
        for j in range(mesh_size):
            my = ylo + j * ybinsize
            for k in range(mesh_size):
                mz = zlo + k * zbinsize
                
                mphi = 0.0
                
                for l in range(nump):
                    r = distance(mx, my, mz, pc_coord[l][0], pc_coord[l][1], pc_coord[l][2])
                    mphi += rbf_weight[l] * triharmonic_kernel(r)
                    
                for l in range(nump):
                    off_x = pc_coord[l][0] + eps * pc_norm[l][0]
                    off_y = pc_coord[l][1] + eps * pc_norm[l][1]
                    off_z = pc_coord[l][2] + eps * pc_norm[l][2]
                    r = distance(mx, my, mz, off_x, off_y, off_z)
                    mphi += rbf_weight[l + nump] * triharmonic_kernel(r)
                    
                index = k * mesh_size * mesh_size + j * mesh_size + i
                mesh_ls[index] = mphi
                    
    return mesh_ls
```

**Edge Cases and Pitfalls:**
- The source does not specify handling for degenerate inputs or numerical precision limits [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(nump^3)$ for matrix inversion (since $K$ is $2 \cdot nump \times 2 \cdot nump$) and $O(nump \cdot mesh\_size^3)$ for grid evaluation [S1, unofficial].
- **Space Complexity:** $O(nump^2)$ for matrix $K$ and $O(mesh\_size^3)$ for the output grid [S1, unofficial].
- Other performance characteristics, strengths, limitations, and usage recommendations are not given in the sources [S1, unofficial].

## Background
The method is described in an unofficial GitHub repository by Sachin Krishnan T V, dated 20 Feb 2020 [S1, unofficial]. It references lecture slides from Stanford University (CS468-10-fall) and a course on Surface Representation and Geometric Modeling by Hao Li [S1, unofficial]. The approach uses Radial Basis Functions with a triharmonic kernel to map explicit surface data (points and normals) to an implicit signed distance field [S1, unofficial].

## Sources
[S1] sachu92/explicit-to-implicit-3d, https://github.com/sachu92/explicit-to-implicit-3d, fetched 2026-11-03 (unofficial)
