# Normal Estimation based on 4D Linear Regression

Also called: 4D Linear Regression Normal Estimation

## Overview
This method estimates surface normals for volume rendering by fitting a linear function to a local neighborhood of voxels, integrating filtering and gradient computation into a single process [S1, unofficial]. It addresses staircase artifacts caused by low sampling rates in shear-warp projection, where standard trilinear interpolation is unsupported or insufficient [S1, unofficial]. Unlike [SDF Normal Estimation via Finite Differences](4619-sdf-normal-estimation-via-finite-differences.md), which relies on point-wise differences, this approach uses a least-squares fit over a neighborhood to produce a smooth approximated gradient function [S1, unofficial].

## How it works
**Inputs:** A 3D scalar volume $V$, a target voxel center $\mathbf{x}_0 = (x_0, y_0, z_0)$, and a neighborhood radius $r$ [S1, unofficial].
**Outputs:** An estimated normal vector $\mathbf{n} = (n_x, n_y, n_z)$ at $\mathbf{x}_0$ [S1, unofficial].

**Data Structures:**
The method solves a linear system $A\mathbf{c} = \mathbf{b}$ for coefficients $\mathbf{c} = [c_0, c_x, c_y, c_z]^T$, where $c_0$ is the interpolated value and $[c_x, c_y, c_z]$ is the gradient [S1, unofficial].

**Steps:**
1. Define the neighborhood $\mathcal{N}$ as all voxels $\mathbf{x}_i = (x_i, y_i, z_i)$ within distance $r$ from $\mathbf{x}_0$ [G].
2. For each $\mathbf{x}_i \in \mathcal{N}$, compute relative coordinates $\Delta x_i = x_i - x_0$, $\Delta y_i = y_i - y_0$, $\Delta z_i = z_i - z_0$, and scalar value $v_i = V(\mathbf{x}_i)$ [G].
3. Construct the symmetric matrix $A$ and vector $\mathbf{b}$ by summing over $\mathcal{N}$:
   $$A = \begin{bmatrix} N & \sum \Delta x_i & \sum \Delta y_i & \sum \Delta z_i \\ \sum \Delta x_i & \sum \Delta x_i^2 & \sum \Delta x_i \Delta y_i & \sum \Delta x_i \Delta z_i \\ \sum \Delta y_i & \sum \Delta x_i \Delta y_i & \sum \Delta y_i^2 & \sum \Delta y_i \Delta z_i \\ \sum \Delta z_i & \sum \Delta x_i \Delta z_i & \sum \Delta y_i \Delta z_i & \sum \Delta z_i^2 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} \sum v_i \\ \sum v_i \Delta x_i \\ \sum v_i \Delta y_i \\ \sum v_i \Delta z_i \end{bmatrix}$$
   where $N = |\mathcal{N}|$ [G].
4. Solve the linear system for $\mathbf{c}$. The gradient is $\nabla V = (c_x, c_y, c_z)$ [S1, unofficial].
5. Normalize the gradient to obtain the normal: $\mathbf{n} = \frac{\nabla V}{\|\nabla V\|}$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_normal_4d_linear_regression(volume, center, radius):
    x0, y0, z0 = center
    neighbors = []
    for x in range(max(0, int(x0 - radius)), min(len(volume), int(x0 + radius) + 1)):
        for y in range(max(0, int(y0 - radius)), min(len(volume[0]), int(y0 + radius) + 1)):
            for z in range(max(0, int(z0 - radius)), min(len(volume[0][0]), int(z0 + radius) + 1)):
                dx, dy, dz = x - x0, y - y0, z - z0
                if dx*dx + dy*dy + dz*dz <= radius*radius:
                    neighbors.append((dx, dy, dz, volume[x][y][z]))
    if not neighbors:
        return [0.0, 0.0, 0.0] # Fallback [G]
    sx=sy=sz=sxx=syy=szz=sxy=sxz=syz=sv=svx=svy=svz=0.0
    for dx, dy, dz, v in neighbors:
        sx += dx; sy += dy; sz += dz
        sxx += dx*dx; syy += dy*dy; szz += dz*dz
        sxy += dx*dy; sxz += dx*dz; syz += dy*dz
        sv += v; svx += v*dx; svy += v*dy; svz += v*dz
    A = [[len(neighbors), sx, sy, sz], [sx, sxx, sxy, sxz], [sy, sxy, syy, syz], [sz, sxz, syz, szz]]
    b = [sv, svx, svy, svz]
    # Gaussian elimination for 4x4 [G]
    aug = [A[i] + [b[i]] for i in range(4)]
    for i in range(4):
        pivot = max(range(i, 4), key=lambda k: abs(aug[k][i]))
        aug[i], aug[pivot] = aug[pivot], aug[i]
        for j in range(i+1, 4):
            if aug[i][i] == 0: continue
            factor = aug[j][i] / aug[i][i]
            for k in range(i, 5): aug[j][k] -= factor * aug[i][k]
    c = [0.0]*4
    for i in range(3, -1, -1):
        c[i] = aug[i][4]
        for j in range(i+1, 4): c[i] -= aug[i][j] * c[j]
        c[i] /= aug[i][i]
    grad = [c[1], c[2], c[3]]
    norm = (grad[0]**2 + grad[1]**2 + grad[2]**2)**0.5
    if norm == 0: return [0.0, 0.0, 0.0]
    return [g/norm for g in grad]
```

**Parameters:**
- Radius $r$: Determines the neighborhood size; larger $r$ increases smoothing but reduces local detail [G].

**Edge Cases:**
- If the neighborhood is empty or degenerate (e.g., all voxels have identical values), the matrix $A$ may be singular, requiring a fallback normal [G].
- Discretization artifacts mean exact surface normals are unavailable after discretization, so the method estimates inclination based on the discrete neighborhood [S1, unofficial].

## Subtopics

### [Quadratic Regression for Distance Fields](23505-quadratic-regression-for-distance-fields.md)
Extends the linear basis to quadratic terms to capture curvature and provide smoother gradient estimation.

## Operating characteristics
**Time Complexity:** $O(N)$ per voxel, where $N$ is the number of voxels in the neighborhood; solving the $4 \times 4$ system is constant time [G].
**Memory Complexity:** $O(1)$ auxiliary memory per voxel (storing sums) [G].
**Strengths:** Provides a smooth approximated gradient function, compensating for staircase artifacts in shear-warp projection [S1, unofficial]. Integrates filtering and normal computation [S1, unofficial].
**Limitations:** Computationally more expensive than simple finite differences and requires access to a neighborhood of voxels [G].

## Background
Originated in the context of fast volume rendering algorithms using shear-warp projection, where trilinear interpolation super-sampling is not supported [S1, unofficial]. The method was proposed to compensate for the disadvantages of rare resampling and low sampling rates [S1, unofficial]. It is particularly relevant for medical CT scans where exact normal vectors are unknown [S1, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
