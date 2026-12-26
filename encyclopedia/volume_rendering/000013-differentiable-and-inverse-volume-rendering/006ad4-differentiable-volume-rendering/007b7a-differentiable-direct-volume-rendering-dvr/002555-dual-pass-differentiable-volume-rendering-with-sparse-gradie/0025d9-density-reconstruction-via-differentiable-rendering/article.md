# Density Reconstruction via Differentiable Rendering

Also called: Density Field Update, Density Reconstruction, Density Reconstruction via Gradient Scattering

## Overview
Density Reconstruction via Differentiable Rendering is the optimization step that updates a volumetric density field $\rho$ by backpropagating image-space errors into the volume grid [S1]. It solves the inverse problem of recovering physical density from observed images by computing the gradient of a loss function with respect to voxel values and applying gradient descent [S2]. It sets itself apart from naive differentiable rendering by avoiding a separate backward pass or recomputation of the forward ray march; instead, it relies on gradient records stored during the forward pass (provided by [Dual-Pass Differentiable Volume Rendering with Sparse Gradient Recording](3558-dual-pass-differentiable-volume-rendering-with-sparse-gradie.md)) to scatter gradients directly to neighboring voxels [S2].

## How it works
**Inputs:**
*   Target image $L_{tag}$ (ground truth or reference) [S2].
*   Rendered image $L_{out}$ (output of the forward differentiable renderer) [S2].
*   Current density field $\rho$ (volume grid) [S2].
*   Gradient records $densityADRec$: a structure containing, for each pixel $(i,j)$, a list of sampling positions $x_{u,k}$ visited during ray marching and their corresponding single-scattering gradient contributions $\dot{L}_{out}(x_{u,k}, \omega)$ [S2].

**Outputs:**
*   Updated density field $\rho$ and loss value [S2].

**Data Structures:**
*   $densityGrad$: A volume data structure (grid) of the same dimensions as $\rho$, initialized to zero, storing the accumulated gradients $\frac{\partial \text{Loss}}{\partial \rho[v_p]}$ for each voxel $v_p$ [S1, S2].

**Parameters:**
*   Learning rate $\alpha$ (denoted as $LR$ in [S1], $\alpha$ in [S2]) [S1, S2].
*   Minimum loss threshold $minLoss$ for convergence [S1].

**Algorithm Steps:**

1.  **Initialize Gradient Accumulator:**
    Set all entries in $densityGrad$ to zero [S2].

2.  **Compute Image-Space Loss Gradient:**
    For each pixel $(i,j)$, compute the difference term:
    $$ diff[i,j] = 2(L_{out}[i,j] - L_{tag}[i,j]) $$
    This represents the derivative of the Mean Squared Error (MSE) loss with respect to the rendered pixel value [S2].

3.  **Scatter Gradients to Voxels:**
    For each pixel $(i,j)$:
    For each recorded gradient contribution $k$ in $densityADRec[i,j]$:
    *   Retrieve the sampling position $x_u$ and the gradient contribution $grad = \dot{L}_{out}(x_{u,k}, \omega)$ [S2].
    *   Compute the trilinear interpolation weights $w_{v_p}(x_u)$ for the 8 neighboring voxels $v_p$ surrounding $x_u$ [S2].
    *   For each of the 8 neighboring voxels $v_p$:
        $$ densityGrad[v_p] \leftarrow densityGrad[v_p] + diff[i,j] \cdot grad \cdot w_{v_p}(x_u) $$
    This step implements the chain rule, distributing the pixel-space error back to the volume grid using the stored gradients and consistent trilinear weights [S2]. The final gradient for a voxel $v_p$ is formally:
    $$ \frac{\partial \text{Loss}}{\partial \rho[v_p]} = \sum_{(i,j)} \sum_k 2(L_{out}[i,j] - L_{tag}[i,j]) \cdot \dot{L}_{out}(x_{u,k}, \omega) \cdot w_{v_p}(x_{u,k}) \quad (22) $$
    where the summation is over all pixels and all sampling positions $k$ along the rays passing through $v_p$ [S2].

4.  **Update Density Field:**
    Iterate through each voxel position $v_p$ in the volume grid:
    $$ \rho[v_p] \leftarrow \rho[v_p] - \alpha \cdot densityGrad[v_p] $$
    where $\alpha$ is the learning rate [S1, S2].

5.  **Convergence Check:**
    Compute the total MSE loss between $L_{out}$ and $L_{tag}$ [S2]. If the loss is less than $minLoss$, terminate [S1]. Otherwise, re-render $L_{out}$ with the updated $\rho$ and repeat from Step 1 [S1].

6.  **Cleanup:**
    Release the memory allocated for $densityADRec$ and $densityGrad$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def density_reconstruction(L_tag, L_out, rho, densityADRec, LR, minLoss):
    """
    Reconstructs the density field rho by backpropagating image-space loss.
    
    Args:
        L_tag: Target image tensor (H, W, C).
        L_out: Rendered image tensor (H, W, C).
        rho: Current density field volume grid (D, Hv, Wv).
        densityADRec: List of lists of tuples. densityADRec[i][j] contains 
                      [(x_u, grad_out), ...] for pixel (i,j).
        LR: Learning rate.
        minLoss: Convergence threshold.
        
    Returns:
        rho: Updated density field.
        loss: Final MSE loss.
    """
    H, W, C = L_tag.shape
    D, Hv, Wv = rho.shape
    
    while True:
        # Compute MSE loss
        loss = 0.0
        for i in range(H):
            for j in range(W):
                for c in range(C):
                    diff_val = L_out[i, j, c] - L_tag[i, j, c]
                    loss += diff_val * diff_val
        loss /= (H * W * C)
        
        if loss < minLoss:
            break

        # Initialize gradient accumulator
        densityGrad = [[[0.0] * Wv for _ in range(Hv)] for _ in range(D)]

        # Scatter gradients
        for i in range(H):
            for j in range(W):
                diff = 2.0 * (L_out[i, j] - L_tag[i, j])
                for xu, grad_out in densityADRec[i][j]:
                    x, y, z = xu
                    ix, iy, iz = int(x), int(y), int(z)
                    fx, fy, fz = x - ix, y - iy, z - iz
                    # Trilinear weights for 8 neighbors
                    w = [
                        (1-fx)*(1-fy)*(1-fz), (1-fx)*(1-fy)*fz,
                        (1-fx)*fy*(1-fz), (1-fx)*fy*fz,
                        fx*(1-fy)*(1-fz), fx*(1-fy)*fz,
                        fx*fy*(1-fz), fx*fy*fz
                    ]
                    # Neighbor indices
                    neighbors = [
                        (ix, iy, iz), (ix, iy, iz+1),
                        (ix, iy+1, iz), (ix, iy+1, iz+1),
                        (ix+1, iy, iz), (ix+1, iy, iz+1),
                        (ix+1, iy+1, iz), (ix+1, iy+1, iz+1)
                    ]
                    for idx, (nx, ny, nz) in enumerate(neighbors):
                        # Guard against out-of-bounds indices
                        if 0 <= nx < D and 0 <= ny < Hv and 0 <= nz < Wv:
                            densityGrad[nx][ny][nz] += diff * grad_out * w[idx]

        # Update density field
        for x in range(D):
            for y in range(Hv):
                for z in range(Wv):
                    rho[x][y][z] -= LR * densityGrad[x][y][z]
                    
        # Re-render for next iteration (handled by parent differentiable renderer)
        L_out = differentiable_forward_pass(rho)

    # Cleanup
    del densityADRec
    del densityGrad
    return rho, loss
```

**Edge Cases and Pitfalls:**
*   **Trilinear Consistency:** The gradient scattering must use the exact same trilinear interpolation weights as the forward pass to ensure consistency between the forward and backward passes [S2].
*   **Memory Usage:** Storing $densityADRec$ increases memory usage compared to methods that recompute gradients on-the-fly, as it stores gradient contributions for every sampled position along every ray [S2].
*   **Single Scattering Limitation:** The method relies on the single scattering approximation [S2]. It is limited to scenarios where multiple scattering effects are negligible, such as smoke with relatively low optical density [S2]. It is not suitable for denser media like cumulus clouds or highly turbid liquids [S2].
*   **Boundary Handling:** Trilinear scattering may reference voxels outside the grid bounds; implementations must clamp indices or ignore out-of-bounds contributions to prevent memory errors [G].

## Operating characteristics
The method trades memory for computational efficiency by storing gradient contributions during the forward ray march, avoiding a separate backward pass or recomputing values [S2]. Exact time and memory complexity are not given in the sources. Strengths include efficient reconstruction without recomputing the forward pass and physically meaningful updates via the linear relationship $\kappa_t(x) = \sigma_t \rho(x)$ [S2]. Limitations include the single-scattering assumption, which restricts applicability to scenarios with negligible multiple scattering like low-density smoke, and high memory usage for dense media or long rays due to $densityADRec$ storage [S2].

## Background
This method is part of a physics-based differentiable rendering framework for fluid and smoke reconstruction [S1, S2]. The approach leverages the linear relationship between extinction coefficient and density to compute derivatives directly, enabling efficient optimization [S2]. It builds on the sparse gradient recording technique to avoid the computational cost of full backpropagation through the ray marching process [S2].

## Sources
[S1] Physics-Based Differentiable Rendering for Efficient and Plausible Fluid Modeling from Monocular Video, https://doi.org/10.3390/e25091348, fetched 2026-10-26
[S2] A High-Efficiency Physics-Based Differentiable Renderer for Smoke Reconstruction, https://doi.org/10.26599/cvm.2026.9450546, fetched 2026-10-27
