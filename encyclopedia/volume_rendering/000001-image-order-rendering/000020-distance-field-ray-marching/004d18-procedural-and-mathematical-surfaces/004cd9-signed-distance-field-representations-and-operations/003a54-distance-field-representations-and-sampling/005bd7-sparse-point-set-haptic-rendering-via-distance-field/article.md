# Sparse Point Set Haptic Rendering via Distance Field

Also called: Augmented Point Set Rendering, Distance Field based Haptic Rendering of Scattered Oriented Points

## Overview
This method provides haptic rendering for sparse, oriented point cloud data by constructing a 3D distance field on a regular grid, enabling collision detection and force feedback without explicit mesh generation [S1]. It differs from dense point cloud implicit function methods by using embedded "packing spheres" to handle sparsity, and from point-proxy methods by defining a continuous spherical volume proxy via the distance field [S1]. The technique computes a 3D indicator function and distance field from an augmented point set, then uses gradient descent to constrain a haptic proxy to the zero iso-surface of this field [S1].

## How it works
**Inputs:** An augmented point set $s(P, n)$ consisting of $N$ points $P_i$ and their corresponding outward-facing unit normals $n_i$ [S1]. A 3D regular grid covering the interaction space [S1].
**Outputs:** A 3D distance field $\phi$ defined on the grid nodes, and a haptic reaction force $f$ for a given Haptic Interface Point (HIP) position $X_h$ [S1].

### Data Structures
1.  **Augmented Point Set:** List of $N$ tuples $(P_i, n_i)$, where $P_i \in \mathbb{R}^3$ and $n_i \in \mathbb{R}^3$ with $\|n_i\|=1$ [S1].
2.  **3D Grid:** A regular grid of size $D_x \times D_y \times D_z$ [S1]. Each node stores a scalar distance value $\phi$ [S1].
    *   Nodes outside the object are initialized to $\phi = 1$ [S1].
    *   Nodes inside the object are computed iteratively [S1].

### Step 1: Compute the Indicator Function via Packing Spheres
For each point $P_i$ in the augmented point set, determine the minimum radius $r_i$ of a sphere centered along the inward normal direction that contains at least one other sample point $P_j$ on its boundary [S1].

1.  For each point $i$ from $1$ to $N$:
    *   Initialize $r_i = \infty$.
    *   For each other point $j$ from $1$ to $N$ ($j \neq i$):
        *   Compute vector $a_{ij} = P_j - P_i$.
        *   Compute angle $\theta_{ij}$ between $a_{ij}$ and $-n_i$ (the inward normal) [S1].
        *   If $\theta_{ij} < \pi/2$ (i.e., $-n_i \cdot a_{ij} > 0$):
            *   Calculate candidate radius:
                $$ r_{ij} = \frac{1}{2} \|a_{ij}\| \sec(\theta_{ij}) $$
            *   Calculate candidate center:
                $$ c_{ij} = P_i - r_{ij} n_i $$
            *   Update minimum radius: $r_i = \min(r_i, r_{ij})$ [S1].
    *   Store the minimum radius $r_i$ and the corresponding center $c_i$ (associated with the $j$ that yielded the minimum) [S1].

2.  Map points to the grid:
    *   For each grid node $G$, if $G$ lies within any of the computed packing spheres (distance from $G$ to $c_i$ is $\le r_i$), mark it as "inside" (indicator value 1) [S1]. Otherwise, mark as "outside" (indicator value 0) [S1].

### Step 2: Compute the Distance Field from the Indicator Function
Perform an iterative erosion (distance transform) on the set of "inside" nodes $S$ [S1].

1.  Identify boundary nodes $\delta(S)$: Nodes in $S$ that have at least one neighbor in the "outside" set [S1].
2.  Initialize distance field $\phi$:
    *   For all nodes in $\delta(S)$, set $\phi = 0$ [S1].
    *   For all nodes in $S \setminus \delta(S)$, set $\phi = \text{undefined}$ (or a large negative value) [S1].
    *   For all nodes outside $S$, set $\phi = 1$ [S1].
3.  Iterative Erosion:
    *   Let $k = 1$.
    *   While $S$ is not empty:
        *   Identify new boundary nodes $\delta(S)$ within the remaining set $S$ [S1].
        *   For each node in $\delta(S)$, set $\phi = -(k-1)$ [S1].
        *   Remove $\delta(S)$ from $S$ (relabel as "outside") [S1].
        *   Increment $k$ [S1].
    *   *Optimization:* As noted in [S1], it is not required to compute the distance field for all inside nodes. The proxy rarely sinks more than 3-4 voxel lengths. Calculating up to 5 or 6 nodes inside the bounding surface is sufficient for stable feedback [S1].

### Step 3: Haptic Rendering - Collision Detection
At each haptic update cycle (target rate > 1 kHz):

1.  Let $X_h$ be the position of the Haptic Interface Point (HIP) [S1].
2.  Let $X_p$ be the position of the haptic proxy. Initially, $X_p = X_h$ [S1].
3.  Compute the interpolated distance $\phi(X_p)$ at the proxy location using trilinear interpolation of the distance field values at the 8 nearest grid nodes [S1].
4.  If $\phi(X_p) > 0$:
    *   The proxy is outside the object [S1].
    *   No collision. Set $X_p = X_h$ [S1].
    *   Reaction force $f = 0$ [S1].

### Step 4: Haptic Rendering - Proxy Constrained Motion
If $\phi(X_p) < 0$ (collision detected, proxy is inside):

1.  Minimize the objective function $\Psi(X_p)$ to find the new proxy position on the zero iso-surface:
    $$ \Psi(X_p) = \frac{1}{2} \|X_p - X_h\|^2 + \frac{\lambda}{2} |\phi(X_p)|^2 $$
    where $\lambda$ is a penalty weight [S1].
2.  Use gradient descent to update $X_p$. The gradient of $\Psi$ is:
    $$ \nabla \Psi(X_p) = (X_p - X_h) + \lambda \phi(X_p) \nabla \phi(X_p) $$
3.  Update rule for iteration $k$:
    $$ X_p^{(k+1)} = X_p^{(k)} - \beta \phi(X_p^{(k)}) \nabla \phi(X_p^{(k)}) - \gamma (X_p^{(k)} - X_h) $$
    where $\beta = \gamma \lambda$, and $\gamma$ is a step size parameter [S1].
    *   The term $\gamma (X_p - X_h)$ pulls the proxy toward the HIP [S1].
    *   The term $\beta \phi \nabla \phi$ pushes the proxy toward the surface ($\phi=0$) [S1].
4.  Iterate until convergence or a maximum number of iterations is reached [G].
5.  Compute the reaction force using Hooke's Law:
    $$ f = -k (X_h - X_p) $$
    where $k$ is the stiffness constant [S1]. The vector $(X_h - X_p)$ represents the penetration depth [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_packing_spheres(points, normals):
    """
    Computes the minimum packing sphere for each point in an augmented point set.
    Args:
        points: Nx3 array of point coordinates P_i
        normals: Nx3 array of outward unit normals n_i
    Returns:
        centers: Nx3 array of sphere centers c_i
        radii: Nx array of sphere radii r_i
    """
    N = points.shape[0]
    centers = np.zeros_like(points)
    radii = np.full(N, np.inf)
    for i in range(N):
        p_i = points[i]
        n_i = normals[i]
        inward_n = -n_i
        a_ij = points - p_i
        dot_products = np.dot(a_ij, inward_n)
        valid_mask = dot_products > 0
        if not np.any(valid_mask):
            continue
        valid_a = a_ij[valid_mask]
        norms_sq = np.sum(valid_a**2, axis=1)
        r_ij = 0.5 * norms_sq / dot_products[valid_mask]
        min_idx_in_valid = np.argmin(r_ij)
        min_r = r_ij[min_idx_in_valid]
        min_j_idx = np.where(valid_mask)[0][min_idx_in_valid]
        radii[i] = min_r
        centers[i] = p_i - min_r * n_i
    return centers, radii

def compute_distance_field(grid_shape, centers, radii, inside_nodes_mask):
    """
    Computes the distance field using iterative erosion.
    Args:
        grid_shape: Tuple (Dx, Dy, Dz)
        centers: Nx3 array of sphere centers
        radii: Nx array of sphere radii
        inside_nodes_mask: Boolean array of shape grid_shape, True if node is inside any sphere
    Returns:
        phi: Float array of shape grid_shape, distance values
    """
    phi = np.ones(grid_shape)
    inside_nodes = np.where(inside_nodes_mask)
    if len(inside_nodes[0]) == 0:
        return phi
    current_inside = set(zip(*inside_nodes))
    current_boundary = set()
    for node in current_inside:
        x, y, z = node
        is_boundary = False
        for dx, dy, dz in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
            nx, ny, nz = x+dx, y+dy, z+dz
            if not (0 <= nx < grid_shape[0] and 0 <= ny < grid_shape[1] and 0 <= nz < grid_shape[2]):
                is_boundary = True
                break
            if (nx, ny, nz) not in current_inside:
                is_boundary = True
                break
        if is_boundary:
            current_boundary.add(node)
    k = 0
    while current_boundary:
        for node in current_boundary:
            phi[node] = -k
        current_inside -= current_boundary
        new_boundary = set()
        for node in current_boundary:
            x, y, z = node
            for dx, dy, dz in [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]:
                nx, ny, nz = x+dx, y+dy, z+dz
                if 0 <= nx < grid_shape[0] and 0 <= ny < grid_shape[1] and 0 <= nz < grid_shape[2]:
                    if (nx, ny, nz) in current_inside:
                        new_boundary.add((nx, ny, nz))
        current_boundary = new_boundary
        k += 1
    return phi

def trilinear_interpolate(phi, x, y, z):
    """
    Performs trilinear interpolation on the distance field phi.
    """
    x0, y0, z0 = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    fx, fy, fz = x - x0, y - y0, z - z0
    x0 = np.clip(x0, 0, phi.shape[0]-1); x1 = np.clip(x1, 0, phi.shape[0]-1)
    y0 = np.clip(y0, 0, phi.shape[1]-1); y1 = np.clip(y1, 0, phi.shape[1]-1)
    z0 = np.clip(z0, 0, phi.shape[2]-1); z1 = np.clip(z1, 0, phi.shape[2]-1)
    c00 = phi[x0, y0, z0] * (1-fx) + phi[x1, y0, z0] * fx
    c10 = phi[x0, y1, z0] * (1-fx) + phi[x1, y1, z0] * fx
    c01 = phi[x0, y0, z1] * (1-fx) + phi[x1, y0, z1] * fx
    c11 = phi[x0, y1, z1] * (1-fx) + phi[x1, y1, z1] * fx
    d0 = c00 * (1-fy) + c10 * fy
    d1 = c01 * (1-fy) + c11 * fy
    return d0 * (1-fz) + d1 * fz

def haptic_update(phi, grid_spacing, X_h, X_p, k_stiffness, gamma, max_iter=10):
    """
    Performs one haptic update step.
    Args:
        phi: Distance field array
        grid_spacing: Float, voxel size
        X_h: HIP position (3,)
        X_p: Proxy position (3,)
        k_stiffness: Float, Hooke's constant
        gamma: Float, step size for proxy movement
        max_iter: Int, max gradient descent iterations [G]
    Returns:
        X_p_new: New proxy position (3,)
        f: Reaction force (3,)
    """
    def get_grid_coords(pos):
        gx, gy, gz = pos / grid_spacing
        return np.clip(gx, 0, phi.shape[0]-1), np.clip(gy, 0, phi.shape[1]-1), np.clip(gz, 0, phi.shape[2]-1)

    def compute_gradient(gx, gy, gz):
        eps = 1.0
        dx = (trilinear_interpolate(phi, gx+eps, gy, gz) - trilinear_interpolate(phi, gx-eps, gy, gz)) / 2
        dy = (trilinear_interpolate(phi, gx, gy+eps, gz) - trilinear_interpolate(phi, gx, gy-eps, gz)) / 2
        dz = (trilinear_interpolate(phi, gx, gy, gz+eps) - trilinear_interpolate(phi, gx, gy, gz-eps)) / 2
        return np.array([dx, dy, dz]) / grid_spacing

    gx, gy, gz = get_grid_coords(X_p)
    phi_val = trilinear_interpolate(phi, gx, gy, gz)
    if phi_val > 0:
        return X_h, np.zeros(3)

    lam = 1.0
    beta = gamma * lam
    X_p_curr = X_p.copy()
    for _ in range(max_iter):
        gx, gy, gz = get_grid_coords(X_p_curr)
        phi_curr = trilinear_interpolate(phi, gx, gy, gz)
        grad_phi = compute_gradient(gx, gy, gz)
        X_p_next = X_p_curr - beta * phi_curr * grad_phi - gamma * (X_p_curr - X_h)
        if np.linalg.norm(X_p_next - X_p_curr) < 1e-6:
            X_p_curr = X_p_next
            break
        X_p_curr = X_p_next
    f = -k_stiffness * (X_h - X_p_curr)
    return X_p_curr, f
```

### Parameters
*   **Grid Resolution:** The grid size must fit the active space of the haptic device. In experiments, a $300 \times 300 \times 300$ grid was used for a 4-inch cube interaction space [S1].
*   **Stiffness Constant ($k$):** Hooke's constant for the reaction force [S1].
*   **Step Size ($\gamma$):** Parameter in the gradient descent update rule [S1].
*   **Penalty Weight ($\lambda$):** Weight for the distance constraint in the objective function [S1].

### Edge Cases and Pitfalls
*   **Sparse Sampling Leakage:** If the input point set is not dense enough, the embedded packing spheres may leak out of the actual object boundary, causing incorrect distance field values and rendering errors, particularly near corners or concave regions [S1].
*   **Precision:** The distance field computation is pre-computed. The haptic update requires high temporal precision (< 1ms per update) [S1].
*   **Boundary Conditions:** The distance field is only computed up to 5-6 nodes inside the bounding surface for optimization, as the proxy rarely sinks deeper [S1].

## Subtopics

### [Haptic Volume Rendering via Conservative Potential Field](24171-haptic-volume-rendering-via-conservative-potential-field.md)
This method generates continuous haptic force fields directly from volumetric medical data without requiring intermediate mesh generation or surface definition. It solves the problem of unstable or discrete haptic feedback in stiff objects by computing a $C^2$-continuous conservative potential field shaped by compactly supported radial basis functions (CSRBFs) placed at voxel positions.

## Operating characteristics
*   **Time Complexity:** Pre-computation of the distance field is $O(N \cdot M)$ where $N$ is the number of points and $M$ is the number of grid nodes, but optimized by only computing inside nodes. Haptic update is $O(1)$ per step (trilinear interpolation and gradient descent) [S1].
*   **Memory Complexity:** $O(D_x \cdot D_y \cdot D_z)$ for the distance field grid [S1].
*   **Measured Performance:** On a CORE 2 QUAD CPU @ 2.66GHz with 2GB RAM, force calculation takes 0.02ms, well below the 1ms requirement for smooth haptic rendering [S1]. Pre-computation times ranged from 26.25s for 5,153 points to 110.82s for 3,751 points [S1].
*   **Strengths:** Optimized for sparse data sets; provides smooth haptic feedback; combined hapto-visual experience [S1].
*   **Limitations:** Sensitive to point density; sparse sampling can cause leakage errors; pre-computation time can be significant for large grids [S1].
*   **When to use:** When rendering haptic feedback for sparse, oriented point clouds where explicit mesh generation is undesirable or difficult [S1].

## Background
The method was proposed in 2013 by researchers publishing in the *International Journal of Computer Applications* [S1]. It builds on the concept of augmented point sets (points with normals) and uses a distance field to define a spherical volume proxy for haptic interaction [S1]. It was validated against ideal sphere forces, showing rendered forces closely match analytical sphere forces [S1].

## Sources
[S1] Distance Field based Haptic Rendering of Scattered Oriented Points, https://doi.org/10.5120/9937-4581, fetched 2026-10-26
