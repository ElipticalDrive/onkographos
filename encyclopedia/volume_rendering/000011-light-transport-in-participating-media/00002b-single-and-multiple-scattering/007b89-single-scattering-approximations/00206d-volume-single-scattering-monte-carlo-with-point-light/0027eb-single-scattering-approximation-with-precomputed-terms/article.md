# Single Scattering Approximation with Precomputed Terms

Also called: Precomputed Single Scattering, Single Scattering with Precomputed Terms

## Overview
This method is a rendering approximation that considers only single scattering effects and uses pre-computed, direction-independent radiance components to improve efficiency [S1]. It differs from its siblings by replacing stochastic Monte Carlo integration with deterministic ray marching and by decoupling the view-dependent phase function from the pre-computed extinction and absorption terms, allowing for faster evaluation in multi-view scenarios [S1].

## How it works
The method reconstructs or renders a volume by optimizing a physical density field $\rho$ while maintaining a linear relationship with optical properties [S1]. It relies on three key design decisions: (1) single scattering approximation, (2) pre-computing direction-independent radiance components, and (3) deterministic ray marching instead of Monte Carlo sampling [S1].

**Inputs and Outputs:**
*   **Inputs:** Target image $L_{tag}$, current density field $\rho$, gradient records $densityADRec$ (from forward pass), and extinction coefficient derivatives obtained during ray marching [S1].
*   **Outputs:** Updated density field $\rho$ and loss value [S1].

**Data Structures:**
*   **Density Field $\rho$:** A 3D grid storing density values [S1]. For production-scale resolutions exceeding $512^3$, sparse data structures (e.g., VDB) are required to decouple memory usage from grid resolution [S1].
*   **Gradient Records $densityADRec$:** Stores local gradient contributions $\dot{L}_{out}(x_u, \omega)$ at sampling positions $x_u$ along rays [S1].

**Parameters:**
*   $\alpha$: Learning rate for density update [S1].
*   Resolution: Typical pre-computation scales with $N^3$ [S1].

**Steps:**
1.  **Forward Rendering (Deterministic Ray Marching):**
    *   For each pixel $(i, j)$, cast a ray through the volume [S1].
    *   Sample density $\rho$ at sampling positions $x_u$ using trilinear interpolation to handle positions between voxel centers [S1].
    *   Compute radiance $L_{out}[i, j]$ using the single scattering approximation with pre-computed direction-independent terms [S1]. The extinction coefficient derivatives are obtained during this process [S1].
    *   Store the local gradient contribution $\dot{L}_{out}(x_u, \omega)$ in $densityADRec[i, j]$ for each sampling position $x_u$ [S1].

2.  **Loss Calculation:**
    *   Compute the Mean Squared Error (MSE) between the rendered image $L_{out}$ and the target image $L_{tag}$ [S1]:
        $$ \text{Loss} = \frac{1}{N} \sum_{i,j} \|L_{out}[i, j] - L_{tag}[i, j]\|^2 \quad (21) $$
        where $N$ is the number of pixels [S1].

3.  **Gradient Accumulation (Backward Pass):**
    *   Initialize `densityGrad` to zero [S1].
    *   For each pixel $(i, j)$:
        *   Compute difference: $diff \leftarrow 2(L_{out}[i, j] - L_{tag}[i, j])$ [S1].
        *   Iterate through each stored gradient contribution in $densityADRec[i, j]$ [S1].
        *   For each contribution at position $x_u$, distribute the gradient $\dot{L}_{out}(x_u, \omega)$ to the eight neighboring voxels using the same trilinear interpolation weights used in the forward pass [S1].
        *   This ensures consistency between forward and backward passes [S1].
        *   The final density gradient with respect to the loss is computed using the chain rule (exact expansion truncated in source) [S1].

4.  **Density Update:**
    *   Update the density field using gradient descent:
        $$ \rho[v_p] \leftarrow \rho[v_p] - \alpha \frac{\partial \text{Loss}}{\partial \rho[v_p]} $$
        where $\alpha$ is the learning rate [S1].

**Edge Cases and Pitfalls:**
*   **Multiple Scattering:** The single scattering assumption limits applicability to scenarios where multiple scattering effects are negligible, such as smoke with relatively low optical density [S1]. It may underestimate multiple scattering contributions in denser media like cumulus clouds or highly turbid liquids [S1].
*   **Phase Function:** A first-order Legendre polynomial approximation of the phase function is used, which works well for common cases [S1].
*   **Memory:** For resolutions exceeding $512^3$, dense grids become impractical due to memory constraints [S1]. Integration with sparse data structures is necessary [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(rho, x, y, z):
    """Performs trilinear interpolation of density rho at position (x, y, z)."""
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    # Clamp indices to volume bounds
    ix = max(0, min(ix, len(rho) - 2))
    iy = max(0, min(iy, len(rho[0]) - 2))
    iz = max(0, min(iz, len(rho[0][0]) - 2))
    # Standard trilinear interpolation
    c000 = rho[ix][iy][iz]
    c100 = rho[ix+1][iy][iz]
    c010 = rho[ix][iy+1][iz]
    c110 = rho[ix+1][iy+1][iz]
    c001 = rho[ix][iy][iz+1]
    c101 = rho[ix+1][iy][iz+1]
    c011 = rho[ix][iy+1][iz+1]
    c111 = rho[ix+1][iy+1][iz+1]
    lerp00 = c000 * (1-fx) + c100 * fx
    lerp10 = c010 * (1-fx) + c110 * fx
    lerp01 = c001 * (1-fx) + c101 * fx
    lerp11 = c011 * (1-fx) + c111 * fx
    lerp0 = lerp00 * (1-fy) + lerp10 * fy
    lerp1 = lerp01 * (1-fy) + lerp11 * fy
    return lerp0 * (1-fz) + lerp1 * fz

def distribute_gradient(densityGrad, x, y, z, grad_value):
    """Distributes grad_value to the 8 neighboring voxels of (x, y, z) using trilinear weights."""
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    weights = [
        (1-fx)*(1-fy)*(1-fz), fx*(1-fy)*(1-fz), (1-fx)*fy*(1-fz), fx*fy*(1-fz),
        (1-fx)*(1-fy)*fz, fx*(1-fy)*fz, (1-fx)*fy*fz, fx*fy*fz
    ]
    offsets = [
        (0,0,0), (1,0,0), (0,1,0), (1,1,0),
        (0,0,1), (1,0,1), (0,1,1), (1,1,1)
    ]
    for w, (dx, dy, dz) in zip(weights, offsets):
        densityGrad[ix+dx][iy+dy][iz+dz] += grad_value * w

def reconstruct_density(L_tag, rho, densityADRec, alpha, H, W, num_samples, step_size, precomputed_radiance):
    """
    Reconstructs the density field rho by minimizing the MSE between 
    rendered image L_out and target image L_tag.
    """
    # Step 1: Forward Rendering
    L_out = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)]
    for i in range(H):
        for j in range(W):
            radiance = 0.0
            transmittance = 1.0
            for t in range(num_samples):
                # Ray origin at (i, j), direction into volume
                x_u = i + t * step_size
                y_u = j
                z_u = 0.0
                rho_val = trilinear_interpolate(rho, x_u, y_u, z_u)
                # Single scattering approximation with precomputed direction-independent term
                scattering_contrib = transmittance * precomputed_radiance * rho_val
                radiance += scattering_contrib
                transmittance *= math.exp(-rho_val * step_size)
            L_out[i][j] = [radiance, radiance, radiance]

    # Step 2: Loss Calculation
    loss = 0.0
    N = H * W
    for i in range(H):
        for j in range(W):
            diff = [L_out[i][j][c] - L_tag[i][j][c] for c in range(3)]
            loss += sum(d*d for d in diff)
    loss /= N

    # Step 3: Gradient Accumulation
    densityGrad = [[[0.0 for _ in range(len(rho[0][0]))] for _ in range(len(rho[0]))] for _ in range(len(rho))]
    for i in range(H):
        for j in range(W):
            diff_val = 2.0 * (L_out[i][j][0] - L_tag[i][j][0])
            for k in range(len(densityADRec[i][j])):
                x_u, grad_contrib = densityADRec[i][j][k]
                distribute_gradient(densityGrad, x_u, 0.0, 0.0, grad_contrib * diff_val)

    # Step 4: Density Update
    for i in range(len(rho)):
        for j in range(len(rho[0])):
            for k in range(len(rho[0][0])):
                rho[i][j][k] -= alpha * densityGrad[i][j][k]

    return rho, loss
```

## Subtopics

### [Single Scattering Estimation for Self-Shadowing](4744-single-scattering-estimation-for-self-shadowing.md)
This method corrects the self-shadowing probability in a low-resolution voxel representation after an initial transparency matching step, which preserves macroscopic attenuation but fails to preserve the microscopic self-shadowing effects. It estimates the mean amount of single scattering energy leaving a block of input voxels and matches it to the low-resolution voxel by scaling the density and albedo parameters.

### [Single-Scattering Cached](24226-single-scattering-cached.md)
Single-Scattering Cached (SSC) is a real-time volumetric rendering optimization for stationary light sources that eliminates the runtime cost of shadow ray integration by precalculating and discretizing the shadow term within a voxel grid. It builds on [Single Scattering Approximation with Precomputed Terms](4188-single-scattering-approximation-with-precomputed-terms.md) by storing the integral value of the shadow ray directly in the data structure, allowing rendering to proceed without casting shadow rays. Unlike [Single Scattering Estimation for Self-Shadowing](4744-single-scattering-estimation-for-self-shadowing.md), which may compute shadowing dynamically or with different approximations, SSC trades spatial resolution for significant computational speedup by caching the result of the single-scattering shadow integral.

## Operating characteristics
*   **Time Complexity:** The method achieves computational efficiency through deterministic ray marching and pre-computed direction-independent radiance components [S1]. It shows notable performance advantages over traditional DRT methods, particularly in multi-view scenarios where speedups range from $5.3\times$ to $27.6\times$, and in single-view reconstruction with speedups between $1.2\times$ and $6.3\times$ [S1].
*   **Memory Complexity:** Memory usage for pre-computation scales as $O(N^3)$ [S1]. A $256^3$ volume uses 2.73 GB, while a $512^3$ volume requires approximately 22 GB [S1]. For production-scale resolutions exceeding $512^3$, the method requires integration with sparse data structures (e.g., VDB) to decouple memory usage from grid resolution [S1].
*   **Strengths:** High efficiency in multi-view scenarios; deterministic rendering avoids Monte Carlo noise; physically meaningful reconstruction via differentiable optimization [S1].
*   **Limitations:** Single scattering assumption limits applicability to scenarios where multiple scattering effects are negligible, such as smoke with relatively low optical density [S1]. It may underestimate multiple scattering contributions in denser media like cumulus clouds or highly turbid liquids [S1].
*   **When to use:** Suitable for smoke reconstruction with relatively low optical density where multiple scattering is negligible and high efficiency is required [S1].
*   **When not to use:** Unsuitable for denser media like cumulus clouds or highly turbid liquids where multiple scattering is significant [S1].

## Background
The method is described in "A High-Efficiency Physics-Based Differentiable Renderer for Smoke Reconstruction" [S1]. It is designed for smoke reconstruction, leveraging differentiable rendering to optimize the physical density field [S1].

## Sources
[S1] A High-Efficiency Physics-Based Differentiable Renderer for Smoke Reconstruction, https://doi.org/10.26599/cvm.2026.9450546, fetched 2026-10-27
