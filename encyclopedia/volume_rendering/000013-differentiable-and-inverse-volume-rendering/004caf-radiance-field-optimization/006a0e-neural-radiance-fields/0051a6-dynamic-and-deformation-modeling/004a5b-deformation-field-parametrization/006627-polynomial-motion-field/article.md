# Polynomial Motion Field

Also called: Hierarchical motion model, Parametric Motion Field, Polynomial warp field

## Overview
The Polynomial Motion Field parametrizes temporal deformation in dynamic volume rendering by representing the displacement of each voxel as a polynomial function of time [S1]. It solves the problem of reconstructing dynamic scenes from sparse or limited view measurements by warping a static canonical volume to specific time points, thereby decoupling spatial resolution from temporal sampling density [S1]. Unlike neural deformation fields that learn time as an implicit input, this method uses an explicit parametric tensor, allowing for efficient upsampling of the motion field and post-optimization generation of arbitrary frame rates [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** $N$ angular measurements sampled at times $t_{i=0 \dots N-1}$; a base resolution $\alpha$ for initialization; a target resolution $\beta$; and a polynomial coefficient count $k$ [S1].
*   **Outputs:** A motion coefficient tensor $C$ and the warped radiance field $\mathbf{V}(\mathbf{x}, t)$ for any $t \in [0, 1]$ [S1].

**Data Structures**
*   **Motion Coefficient Tensor ($C$):** A tensor of shape $\mathbb{R}^{\beta^3 \times k \times 3}$ storing $k$ polynomial coefficients for each of the 3 spatial dimensions (x, y, z) at each of the $\beta^3$ scene voxels [S1].
*   **Warp Field ($W$):** At a specific time $t_i$, a tensor of shape $\mathbb{R}^{\beta^3 \times 3}$ representing the displacement vector for each voxel [S1].

**Algorithm Steps**
1.  **Time Sampling:** Define $N$ time samples $t_{i=0 \dots N-1}$ linearly spaced within $[0, 1]$, where $N$ corresponds to the number of angular measurements [S1].
2.  **Hierarchical Initialization:** Initialize the motion field at a coarse base resolution $\alpha$ (where $\alpha < \beta$) [S1]. The initial tensor is $C_\alpha \in \mathbb{R}^{\alpha^3 \times k \times 3}$ [S1].
3.  **Iterative Upsampling:** Iteratively increase the resolution $\alpha$ (e.g., $2^3 \to 4^3 \to 8^3 \to 16^3$) during training [S1]. For each step $i$, upsample the current coefficient tensor $C_{\alpha_i}$ to the next resolution $\alpha_{i+1}$ using linear upsampling $U$: $C_{\alpha_{i+1}} = U(C_{\alpha_i})$, where $U: \mathbb{R}^{\alpha_i^3} \to \mathbb{R}^{\alpha_{i+1}^3}$ [S1].
4.  **Warp Field Computation:** For each time sample $t_i$, compute the warp field $W(C, t_i)$ using the polynomial expansion: $W(C, t_i) = \sum_{j=0}^{k-1} C_j t_i^j$, where $C_j$ is the slice $C(:, j, :)$ containing the $j$-th order coefficients for all voxels and dimensions [S1].
5.  **Differentiable Warping:** Generate the scene frame at time $t_i$ by warping the canonical volume $\hat{\sigma}$ using the computed warp field $W(C, t_i)$ via a differentiable grid sampling function: $\text{fn}(W(C, t_i), \hat{\sigma}) = \sigma(\mathbf{x}, \mathbf{y}, \mathbf{z}, t_i)$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_warp_field(C, t):
    """Computes warp field W at time t from coefficient tensor C.
    C shape: (num_voxels, k, 3)
    Returns: W shape (num_voxels, 3)
    """
    num_voxels, k, _ = C.shape
    W = [[0.0, 0.0, 0.0] for _ in range(num_voxels)]
    for i in range(num_voxels):
        for d in range(3):
            val = 0.0
            for j in range(k):
                val += C[i][j][d] * (t ** j)
            W[i][d] = val
    return W

def trilinear_upsample(C_old, alpha_old, alpha_new):
    """Upsamples 3D coefficient grid from alpha_old to alpha_new using trilinear interpolation [G].
    C_old shape: (alpha_old^3, k, 3)
    Returns: C_new shape: (alpha_new^3, k, 3)
    """
    k = len(C_old[0])
    C_new = [[[0.0 for _ in range(3)] for _ in range(k)] for _ in range(alpha_new**3)]
    scale = alpha_old / alpha_new
    for z in range(alpha_new):
        for y in range(alpha_new):
            for x in range(alpha_new):
                fx, fy, fz = x * scale, y * scale, z * scale
                x0, y0, z0 = int(fx), int(fy), int(fz)
                x1, y1, z1 = min(x0 + 1, alpha_old - 1), min(y0 + 1, alpha_old - 1), min(z0 + 1, alpha_old - 1)
                dx, dy, dz = fx - x0, fy - y0, fz - z0
                idx = lambda z, y, x: z * alpha_old**2 + y * alpha_old + x
                for c in range(k):
                    for d in range(3):
                        C_new[z * alpha_new**2 + y * alpha_new + x][c][d] = (
                            (1-dx)*(1-dy)*(1-dz)*C_old[idx(z0,y0,x0)][c][d] +
                            dx*(1-dy)*(1-dz)*C_old[idx(z0,y0,x1)][c][d] +
                            (1-dx)*dy*(1-dz)*C_old[idx(z0,y1,x0)][c][d] +
                            dx*dy*(1-dz)*C_old[idx(z0,y1,x1)][c][d] +
                            (1-dx)*(1-dy)*dz*C_old[idx(z1,y0,x0)][c][d] +
                            dx*(1-dy)*dz*C_old[idx(z1,y0,x1)][c][d] +
                            (1-dx)*dy*dz*C_old[idx(z1,y1,x0)][c][d] +
                            dx*dy*dz*C_old[idx(z1,y1,x1)][c][d]
                        )
    return C_new

def hierarchical_optimization(base_alpha, target_beta, k, N, projections):
    """Hierarchical coarse-to-fine estimation of motion coefficients."""
    alpha = base_alpha
    # Initialize coefficients at base resolution [G]
    C = [[[0.0 for _ in range(3)] for _ in range(k)] for _ in range(alpha**3)]
    
    while alpha < target_beta:
        alpha_next = alpha * 2
        C = trilinear_upsample(C, alpha, alpha_next)
        alpha = alpha_next
        # Optimize C against projections using gradient descent on reconstruction loss [G]
    return C
```

**Parameters**
*   **Polynomial Order ($k$):** The number of polynomial coefficients. Typically $k=5$ is sufficient for describing deformable and periodic motion [S1].
*   **Base Resolution ($\alpha$):** Initial grid size for motion estimation. Must be smaller than target resolution $\beta$ [S1].
*   **Target Resolution ($\beta$):** Final spatial resolution of the volume [S1].

**Edge Cases and Pitfalls**
*   **Upsampling Limitation:** Due to the parametric representation, upsampling the motion field itself is constrained to simple trilinear interpolation, which may limit accuracy compared to other interpolation methods [S1].
*   **Poor Reconstruction at Full Resolution:** Attempting to estimate the warp field directly at the full volume resolution $\beta^3$ without hierarchical initialization results in poor motion reconstruction [S1].

## Operating characteristics
*   **Memory Complexity:** The memory footprint is dominated by the coefficient tensor $C$, which scales as $\mathcal{O}(\beta^3 \cdot k \cdot 3)$ [S1].
*   **Performance:** The method allows optimization at low resolutions (e.g., $80^3$) and upsampling to high resolutions (e.g., $256^3$) post-optimization, bypassing substantial GPU memory requirements [S1].
*   **Strengths:** Enables reconstruction from limited views without specialized sampling schemes or phase information; supports arbitrary frame rate generation after optimization [S1].
*   **Limitations:** Accuracy of the motion field is limited by the polynomial coefficient count $k$ and the trilinear upsampling constraint [S1].

## Background
The Polynomial Motion Field was introduced in the context of dynamic CT reconstruction from limited views using implicit neural representations [S1]. It addresses the challenge of reconstructing objects from limited views, which is traditionally more difficult than sparse view sampling [S1]. The method leverages the parametric nature of the motion field to decouple spatial and temporal resolution, making it practical for high-resolution dynamic volume rendering [S1].

## Sources
[S1] Dynamic CT Reconstruction from Limited Views with Implicit Neural Representations and Parametric Motion Fields, https://doi.org/10.1109/iccv48922.2021.00226, fetched 2026-10-26
