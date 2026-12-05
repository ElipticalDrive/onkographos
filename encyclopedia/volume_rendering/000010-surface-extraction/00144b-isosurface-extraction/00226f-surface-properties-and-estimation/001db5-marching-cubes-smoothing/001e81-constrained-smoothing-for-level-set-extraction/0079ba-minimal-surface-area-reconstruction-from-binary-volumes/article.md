# Minimal Surface Area Reconstruction from Binary Volumes

Also called: Constrained minimization for binary volumes, Level-set surface estimation from binary data

## Overview
This method estimates a continuous embedding function $\hat{\phi}$ from a binary volume $B$ by minimizing the surface area (integral of gradient magnitude) while ensuring the zero-set of $\hat{\phi}$ correctly classifies the binary data points [S1]. It solves the ill-posed inverse problem of reconstructing a smooth level-set surface from discrete, aliased binary samples by imposing a minimal surface area regularization [S1].

## How it works
**Inputs and Outputs**
- Input: A binary volume $B$ defined on a 3D grid domain $\mathcal{D}$, where $B_{i,j,k} \in \{1, -1\}$ [S1].
- Output: A scalar field $u$ representing the embedding function $\hat{\phi}$, where the zero-level set approximates the surface [S1].

**Data Structures**
- `B`: 3D array of integers, size $N_x \times N_y \times N_z$ [S1].
- `u`: 3D array of floats, same size as `B`, initialized to `B` [S1].
- `active_set`: List of 3D coordinates $(i, j, k)$ belonging to the narrow band $\mathcal{A}$ [S1].

**Algorithm Steps**
1. **Initialization**: Set $u_{i,j,k}^0 = B_{i,j,k}$ for all $(i, j, k) \in \mathcal{D}$ [S1].
2. **Narrow Band Construction**:
   - Identify $\mathcal{A}_0$: All grid points in $u^0$ adjacent to at least one point of opposite sign (i.e., where $B_{i,j,k} \neq B_{neighbor}$) [S1].
   - Iteratively expand the band: For $m = 1$ to $M$, find $\mathcal{A}_m$ as all grid points adjacent to any point in $\cup_{k=0}^{m-1} \mathcal{A}_k$ but not already in the active set [S1].
   - Define the active set $\mathcal{A} = \cup_{m=0}^{M} \mathcal{A}_m$. The band width is $2M+1$ voxels [S1].
3. **Iteration Loop** (for $n = 0, 1, \dots$ until convergence):
   - **Compute Derivatives**: For each $(i, j, k) \in \mathcal{A}$, compute first and second partial derivatives using centralized finite differences with unit grid spacing [S1]:
     $$ \delta_x u = \frac{u_{i+1,j,k}^n - u_{i-1,j,k}^n}{2}, \quad \delta_{xx} u = u_{i+1,j,k}^n + u_{i-1,j,k}^n - 2u_{i,j,k}^n $$
     (Analogous formulas apply for $y$ and $z$ directions; mixed derivatives like $\delta_{xy} u$ are computed as $\delta_x (\delta_y u)$) [S1].
   - **Compute Mean Curvature**: Calculate the discrete mean curvature $H_{i,j,k}^n$ [S1]:
     $$ H_{i,j,k}^n = \frac{N}{D} $$
     where
     $$ N = \left( (\delta_y u)^2 + (\delta_z u)^2 \right) \delta_{xx} u + \left( (\delta_x u)^2 + (\delta_z u)^2 \right) \delta_{yy} u + \left( (\delta_x u)^2 + (\delta_y u)^2 \right) \delta_{zz} u - 2 \left( \delta_x u \delta_y u \delta_{xy} u + \delta_x u \delta_z u \delta_{xz} u + \delta_y u \delta_z u \delta_{yz} u \right) $$
     $$ D = (\delta_x u)^2 + (\delta_y u)^2 + (\delta_z u)^2 $$
     [S1].
   - **Update Values**: Apply the constraint-preserving update rule [S1]:
     $$ u_{i,j,k}^{n+1} = \begin{cases} \max(u_{i,j,k}^n + \Delta t H_{i,j,k}^n, 0) & \text{if } B_{i,j,k} = 1 \\ \min(u_{i,j,k}^n + \Delta t H_{i,j,k}^n, 0) & \text{if } B_{i,j,k} = -1 \end{cases} $$
     [S1].
   - **Convergence Check**: Calculate the average change $c^n$ over the active set [S1]:
     $$ c^n = \left( \frac{1}{|\mathcal{A}|} \sum_{(i,j,k) \in \mathcal{A}} |u_{i,j,k}^{n+1} - u_{i,j,k}^n|^2 \right)^{\frac{1}{2}} $$
     If $c^n < \epsilon$ (threshold), stop. Otherwise, increment $n$ and repeat [S1].

**Parameters**
- $\Delta t$: Time step constant for stability. Set to $1/6$ [S1].
- $M$: Narrow band half-width. Typically $M=4$ (9 voxels wide) [S1]. Results are insensitive to $M$ provided it is sufficiently large [S1].
- $\epsilon$: Convergence threshold. Example value: $0.002$ [S1].

**Pitfalls**
- **Puckering**: For shapes with high curvature disparity (e.g., low-resolution torus), the minimal surface criterion causes the surface to "pucker" inward, leaving pronounced aliasing artifacts because it stretches across coarse binary features [S1].
- **Boundary Conditions**: The algorithm assumes a grid where neighbors exist. Boundary handling for points on the edge of the domain $\mathcal{D}$ is not explicitly detailed in the source; standard practice would require ghost cells or one-sided differences, but the source does not specify [G].
- **Division by Zero**: If $\delta_x u = \delta_y u = \delta_z u = 0$, the denominator $D$ is zero. This occurs in flat regions far from the interface. However, such points are not in the active set $\mathcal{A}$ (which requires adjacency to opposite signs), so this case should not arise within the loop [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def minimal_surface_reconstruction(B, M=4, dt=1/6, threshold=0.002):
    """
    Reconstructs a level-set surface from a binary volume B by minimizing surface area.
    
    Args:
        B: 3D list of lists of lists of integers (1 for inside, -1 for outside).
        M: Half-width of the narrow band.
        dt: Time step for evolution.
        threshold: Convergence threshold.
        
    Returns:
        u: 3D list of lists of lists of floats representing the embedding function.
    """
    import math
    
    # Initialize u with B
    u = [[[float(B[i][j][k]) for k in range(len(B[0][0]))] for j in range(len(B[0]))] for i in range(len(B))]
    Nx, Ny, Nz = len(u), len(u[0]), len(u[0][0])
    
    # Step 2: Construct Narrow Band
    # Find points adjacent to opposite signs
    A_0 = []
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                b_val = B[i][j][k]
                neighbors = [
                    (i+1, j, k), (i-1, j, k),
                    (i, j+1, k), (i, j-1, k),
                    (i, j, k+1), (i, j, k-1)
                ]
                has_opposite = False
                for ni, nj, nk in neighbors:
                    if 0 <= ni < Nx and 0 <= nj < Ny and 0 <= nk < Nz:
                        if B[ni][nj][nk] != b_val:
                            has_opposite = True
                            break
                if has_opposite:
                    A_0.append((i, j, k))
    
    # Expand to M layers
    active_set = set(A_0)
    current_layer = set(A_0)
    
    for m in range(1, M + 1):
        next_layer = set()
        for (i, j, k) in current_layer:
            neighbors = [
                (i+1, j, k), (i-1, j, k),
                (i, j+1, k), (i, j-1, k),
                (i, j, k+1), (i, j, k-1)
            ]
            for ni, nj, nk in neighbors:
                if 0 <= ni < Nx and 0 <= nj < Ny and 0 <= nk < Nz:
                    if (ni, nj, nk) not in active_set:
                        next_layer.add((ni, nj, nk))
                        active_set.add((ni, nj, nk))
        current_layer = next_layer
    
    active_list = list(active_set)
    N_active = len(active_list)
    
    n = 0
    while True:
        sum_sq_change = 0.0
        
        for (i, j, k) in active_list:
            # Compute derivatives
            # First order
            dx = (u[i+1][j][k] - u[i-1][j][k]) / 2.0
            dy = (u[i][j+1][k] - u[i][j-1][k]) / 2.0
            dz = (u[i][j][k+1] - u[i][j][k-1]) / 2.0
            
            # Second order
            dxx = u[i+1][j][k] + u[i-1][j][k] - 2.0 * u[i][j][k]
            dyy = u[i][j+1][k] + u[i][j-1][k] - 2.0 * u[i][j][k]
            dzz = u[i][j][k+1] + u[i][j][k-1] - 2.0 * u[i][j][k]
            
            # Mixed derivatives
            dxy = (u[i+1][j+1][k] - u[i-1][j+1][k] - u[i+1][j-1][k] + u[i-1][j-1][k]) / 4.0
            dxz = (u[i+1][j][k+1] - u[i-1][j][k+1] - u[i+1][j][k-1] + u[i-1][j][k-1]) / 4.0
            dyz = (u[i][j+1][k+1] - u[i][j-1][k+1] - u[i][j+1][k-1] + u[i][j-1][k-1]) / 4.0
            
            # Mean Curvature Numerator and Denominator
            dx2 = dx * dx
            dy2 = dy * dy
            dz2 = dz * dz
            
            denom = dx2 + dy2 + dz2
            
            if denom < 1e-12:
                # Avoid division by zero, though theoretically shouldn't happen in active set
                H = 0.0
            else:
                num = ((dy2 + dz2) * dxx + 
                       (dx2 + dz2) * dyy + 
                       (dx2 + dy2) * dzz - 
                       2.0 * (dx * dy * dxy + dx * dz * dxz + dy * dz * dyz))
                H = num / denom
            
            # Update
            old_val = u[i][j][k]
            b_val = B[i][j][k]
            
            if b_val == 1:
                new_val = max(old_val + dt * H, 0.0)
            else: # b_val == -1
                new_val = min(old_val + dt * H, 0.0)
            
            u[i][j][k] = new_val
            change = abs(new_val - old_val)
            sum_sq_change += change * change
        
        c_n = math.sqrt(sum_sq_change / N_active)
        
        if c_n < threshold:
            break
            
        n += 1
        # Optional: break if n exceeds a limit to prevent infinite loops in degenerate cases
        if n > 1000:
            break
            
    return u
```

## Operating characteristics
- **Time Complexity**: $O(|\mathcal{A}| \cdot N_{iter})$, where $|\mathcal{A}|$ is the number of voxels in the narrow band and $N_{iter}$ is the number of iterations [G].
- **Memory Complexity**: $O(N_x N_y N_z)$ for storing the volume $u$ and $B$, plus $O(|\mathcal{A}|)$ for the active set [G].
- **Performance**: Converges rapidly, typically in about 20 iterations for a $50 \times 50 \times 50$ cube [S1].
- **Strengths**: Significantly reduces aliasing artifacts, especially on flat faces, compared to the raw binary volume [S1]. Ensures the zero-set correctly classifies binary data points (same sign constraint) [S1].
- **Limitations**: Struggles with high-curvature disparity shapes (e.g., low-resolution torus), leading to "puckering" artifacts [S1]. Computationally more expensive than simple Laplacian smoothing due to the non-linear curvature calculation [S1].
- **When to use**: When a smooth, minimal-area surface is desired from binary segmentation data, and the geometry consists of flat surfaces or higher resolution [S1].
- **When not to use**: For shapes with high curvature disparity where minimal surface stretching causes significant distortion (e.g., thin tubes or low-res tori) [S1].

## Background
This method was introduced by [S1] to address the ill-posed nature of reconstructing a continuous embedding function from binary volumes. The problem is ill-posed because infinitely many level-set functions can produce the same binary sampling [S1]. The approach uses the method of undetermined multipliers to construct a Lagrangian for the constrained minimization problem, leading to a mean curvature flow that respects the binary constraints [S1]. It builds on [Constrained Smoothing for Level-Set Extraction](1784-constrained-smoothing-for-level-set-extraction.md) by specifically targeting the minimal surface area criterion rather than general Laplacian smoothing [S1].

## Sources
[S1] Reducing Aliasing Artifacts in Iso-Surfaces of Binary Volumes, https://doi.org/10.1109/vv.2000.10004, fetched 2026-10-29
