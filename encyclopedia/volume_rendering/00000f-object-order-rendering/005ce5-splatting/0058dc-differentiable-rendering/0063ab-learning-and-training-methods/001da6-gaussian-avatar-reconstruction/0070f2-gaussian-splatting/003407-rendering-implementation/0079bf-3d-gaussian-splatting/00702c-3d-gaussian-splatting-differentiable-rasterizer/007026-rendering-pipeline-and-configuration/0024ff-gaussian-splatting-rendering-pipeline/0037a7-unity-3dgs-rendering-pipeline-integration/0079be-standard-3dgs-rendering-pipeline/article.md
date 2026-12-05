# Standard 3DGS Rendering Pipeline

Also called: 3D Gaussian Splatting (3DGS) Rendering Pipeline, 3DGS Rendering Pipeline, 3DGS training pipeline, Standard 3DGS, Standard 3DGS processing pipeline, Standard blending pipeline

## Overview
The Standard 3DGS Rendering Pipeline is the core method for rendering scenes represented by millions of explicit 3D Gaussians, optimizing them by projecting primitives onto a camera plane, depth-sorting, alpha-blending, and backpropagating loss to update parameters [S1, unofficial]. It differs from conventional neural implicit representations by using explicit 3D Gaussians, which captures richer spatial details and achieves significantly higher rendering efficiency [S1, unofficial]. The pipeline is characterized by a tightly coupled "checking-while-blending" dataflow where pixel validity checking, transmittance checking, and blending are executed simultaneously in each iteration due to shared alpha calculation [S2, unofficial].

## How it works
The pipeline consists of two main stages: Preprocessing, which transforms 3D Gaussians into 2D screen-space footprints, and Rendering, which performs pixel-wise alpha-blending to generate the final image [S2, unofficial].

### Inputs and Outputs
**Inputs:**
*   A set of $N$ 3D Gaussians, each parameterized by $\theta_i = \{\mu_i, R_i, S_i, o_i, c_i\}$ [S1, unofficial].
    *   $\mu_i \in \mathbb{R}^3$: 3D position (mean vector) [S1, S2, unofficial].
    *   $\Sigma_i = R_i S_i S_i^T R_i^T \in \mathbb{R}^{3 \times 3}$: 3D covariance matrix, composed of rotation matrix $R_i \in \mathbb{R}^{3 \times 3}$ and scaling factor $S_i \in \mathbb{R}^{3 \times 3}$ [S1, unofficial].
    *   $o_i$: Base opacity scalar [S1, S2, unofficial].
    *   $c_i$: View-dependent color, derived from spherical harmonics coefficients $\text{sh}_i$ [S2, unofficial].
*   Camera parameters: View transformation matrix $W$ and projection function $\pi(\cdot)$ [S2, unofficial].
*   Rendering resolution and tile configuration (e.g., $16 \times 16$ tiles) [S2, unofficial].

**Outputs:**
*   Rendered image $I$ with pixel colors $C_p$ for each pixel $p=(x,y)$ [S1, S2, unofficial].
*   (During training) Gradients for updating $\theta_i$ via backpropagation [S1, unofficial].

### Data Structures
*   **3D Gaussian Primitive:** Stores $\mu_i, R_i, S_i, o_i, \text{sh}_i$ [S1, S2, unofficial].
*   **Projected Gaussian:** Stores $\mu_i^*$ (2D center), $\Sigma_i^*$ (2D covariance inverse components $A,B,C$), $c_i$, $o_i$, and depth $d$ [S2, unofficial].
*   **Tile:** A grid partition of the screen (e.g., $16 \times 16$ pixels). Each tile maintains a list of overlapping projected Gaussians sorted by depth [S2, unofficial].
*   **Pixel State:** Accumulated color $C_p$ and residual transmittance $T_{p,i}$ [S2, unofficial].

### Numbered Steps

1.  **Frustum Culling and Projection:**
    Discard 3D Gaussians outside the camera’s field of view based on mean position $\mu$ [S1, unofficial]. For each visible 3D Gaussian $i$:
    *   Compute the projected screen-space center: $\mu_i^* = \pi(W\mu_i)$ [S2, unofficial].
    *   Compute the view-dependent color: $c_i = f(W; \mu_i; \text{sh}_i)$, where $f(\cdot)$ is spherical harmonics evaluation [S2, unofficial].
    *   Compute the 2D screen-space covariance matrix using the Jacobian $J$ of the affine approximation of the projective transformation at the transformed center:
        $$ \Sigma_i^* = J(W\Sigma_i W^\top) J^\top $$ [S2, unofficial].
    *   Compute the inverse covariance parameterization:
        $$ (\Sigma_i^*)^{-1} = \begin{bmatrix} A & B \\ B & C \end{bmatrix} $$ [S2, unofficial].
    *   Derive the coarse $3\sigma$ bounding box from $\Sigma_i^*$ [S2, unofficial].
    *   Pair the Gaussian with the tiles overlapping this bounding box [S2, unofficial].

2.  **Sorting:**
    Sort the visible 3D Gaussians in near-to-far depth order ($d$) for each tile to produce physically correct rendering results following the light propagation mechanism [S1, S2, unofficial].

3.  **Fragment Generation and Validity Checking:**
    For each projected Gaussian $i$ and each pixel $p=(x,y)$ within its bounding box:
    *   Compute displacement: $dx = x - \mu_{i,x}^*$, $dy = y - \mu_{i,y}^*$ [S2, unofficial].
    *   Compute the quadratic form:
        $$ q(x, y) = A dx^2 + 2B dx dy + C dy^2 $$ [S2, unofficial].
    *   Compute fragment opacity:
        $$ \alpha_p = o_i \cdot \exp\left(-\frac{1}{2}q(x, y)\right) $$ [S2, unofficial].
    *   Check validity: A fragment is valid if $\alpha_p \geq \epsilon$. This is equivalent to checking if $q(x, y) \leq Q_{th,i}$, where $Q_{th,i} = -2 \ln(\epsilon/o_i)$ [S2, unofficial].
    *   Discard fragments that fail the validity check [S2, unofficial].

4.  **Alpha-Blending (Checking-while-Blending):**
    Process valid fragments in near-to-far order for each pixel $p$:
    *   Initialize accumulated color $C_p = 0$ and transmittance $T_{p,1} = 1$ [S2, unofficial].
    *   For each Gaussian $i$ in sorted order:
        *   Calculate $\alpha_p$ and $q(x,y)$ as above [S2, unofficial].
        *   **Early Termination Check:** If residual transmittance $T_{p,i} < \tau$, the pixel is considered converged. Skip all remaining farther Gaussians for this pixel [S2, unofficial].
        *   **Blending:** Update color and transmittance:
            $$ C_p \leftarrow C_p + T_{p,i} \alpha_p c_i $$
            $$ T_{p,i+1} \leftarrow T_{p,i}(1 - \alpha_p) $$ [S2, unofficial].
    *   The final pixel color is $C_p$ [S1, unofficial].

5.  **Parameter Optimization (Training Only):**
    *   Calculate loss $L = L_{RGB} + \lambda L_{D-SSIM}$ between the input image and rendered image [S1, unofficial].
        *   $L_{RGB}$: RGB rendering error.
        *   $L_{D-SSIM}$: Structural dissimilarity from SSIM.
        *   $\lambda$: Weight coefficient for $L_{D-SSIM}$ (value not specified in sources) [S1, unofficial].
    *   Backpropagate through the splatting pipeline to update all Gaussian parameters $\theta_i$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_jacobian(camera_pos, fx, fy):
    """Jacobian of perspective projection at camera_pos (X, Y, Z)."""
    z = camera_pos[2]
    if z <= 0.0:
        return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    return [
        [fx / z, 0.0, -fx * camera_pos[0] / (z * z)],
        [0.0, fy / z, -fy * camera_pos[1] / (z * z)]
    ]

def evaluate_sh(sh_coeffs, view_dir):
    """Standard spherical harmonics evaluation. Returns RGB color [G]."""
    return sh_coeffs[0]

def is_in_frustum(mu_cam, width, height, z_near, z_far):
    """Basic frustum culling check based on camera-space position [G]."""
    if mu_cam[2] < z_near or mu_cam[2] > z_far:
        return False
    x_screen = mu_cam[0] / mu_cam[2]
    y_screen = mu_cam[1] / mu_cam[2]
    return -1.0 <= x_screen <= 1.0 and -1.0 <= y_screen <= 1.0

def standard_3dgs_rendering(gaussians_3d, camera_params, resolution, tile_size=16):
    height, width = resolution
    num_tiles_h = math.ceil(height / tile_size)
    num_tiles_w = math.ceil(width / tile_size)

    C_p = [[0.0, 0.0, 0.0] for _ in range(height)]
    T_p = [[1.0] * width for _ in range(height)]

    epsilon = 1.0 / 255.0
    tau = 1e-4

    tiles = [[[] for _ in range(num_tiles_w)] for _ in range(num_tiles_h)]

    for g in gaussians_3d:
        # Transform mean to camera space
        mu_cam = [
            camera_params.W[0][0]*g.mu[0] + camera_params.W[0][1]*g.mu[1] + camera_params.W[0][2]*g.mu[2] + camera_params.W[0][3],
            camera_params.W[1][0]*g.mu[0] + camera_params.W[1][1]*g.mu[1] + camera_params.W[1][2]*g.mu[2] + camera_params.W[1][3],
            camera_params.W[2][0]*g.mu[0] + camera_params.W[2][1]*g.mu[1] + camera_params.W[2][2]*g.mu[2] + camera_params.W[2][3]
        ]
        if not is_in_frustum(mu_cam, width, height, camera_params.z_near, camera_params.z_far):
            continue

        # Project to screen space
        mu_2d = [
            camera_params.focal_x * mu_cam[0] / mu_cam[2] + camera_params.principal_x,
            camera_params.focal_y * mu_cam[1] / mu_cam[2] + camera_params.principal_y
        ]

        # Sigma_3d = R @ S @ S.T @ R.T (S is diagonal scaling)
        Sigma_3d = [[0.0]*3 for _ in range(3)]
        for r in range(3):
            for c in range(3):
                for k in range(3):
                    Sigma_3d[r][c] += g.R[r][k] * (g.S[k][k] * g.S[k][k]) * g.R[c][k]

        J = compute_jacobian(mu_cam, camera_params.focal_x, camera_params.focal_y)
        # Sigma_2d = J @ (W_rot @ Sigma_3d @ W_rot.T) @ J.T
        Sigma_2d = [[0.0, 0.0], [0.0, 0.0]]
        for r in range(2):
            for c in range(2):
                for k in range(3):
                    Sigma_2d[r][c] += J[r][k] * Sigma_3d[k][k] * J[c][k]

        inv_Sigma_2d = [[0.0, 0.0], [0.0, 0.0]]
        det = Sigma_2d[0][0]*Sigma_2d[1][1] - Sigma_2d[0][1]*Sigma_2d[1][0]
        if abs(det) > 1e-6:
            inv_Sigma_2d[0][0] = Sigma_2d[1][1] / det
            inv_Sigma_2d[0][1] = -Sigma_2d[0][1] / det
            inv_Sigma_2d[1][0] = -Sigma_2d[1][0] / det
            inv_Sigma_2d[1][1] = Sigma_2d[0][0] / det
        A = inv_Sigma_2d[0][0]
        B = inv_Sigma_2d[0][1]
        C = inv_Sigma_2d[1][1]

        c_i = evaluate_sh(g.sh, mu_cam)

        # 3-sigma bounding box approximation using diagonal
        min_x = int(mu_2d[0] - 3.0 * math.sqrt(Sigma_2d[0][0]))
        max_x = int(mu_2d[0] + 3.0 * math.sqrt(Sigma_2d[0][0]))
        min_y = int(mu_2d[1] - 3.0 * math.sqrt(Sigma_2d[1][1]))
        max_y = int(mu_2d[1] + 3.0 * math.sqrt(Sigma_2d[1][1]))

        min_x = max(0, min_x)
        max_x = min(width - 1, max_x)
        min_y = max(0, min_y)
        max_y = min(height - 1, max_y)

        tile_min_x = min_x // tile_size
        tile_max_x = max_x // tile_size
        tile_min_y = min_y // tile_size
        tile_max_y = max_y // tile_size

        projected_g = {
            'mu_2d': mu_2d,
            'A': A, 'B': B, 'C': C,
            'o': g.o,
            'c': c_i,
            'depth': mu_cam[2]
        }

        for ty in range(tile_min_y, tile_max_y + 1):
            for tx in range(tile_min_x, tile_max_x + 1):
                tiles[ty][tx].append(projected_g)

    for ty in range(num_tiles_h):
        for tx in range(num_tiles_w):
            tiles[ty][tx].sort(key=lambda g: g['depth'])

    for ty in range(num_tiles_h):
        for tx in range(num_tiles_w):
            tile_gaussians = tiles[ty][tx]
            y_start = ty * tile_size
            x_start = tx * tile_size

            for y in range(y_start, min(y_start + tile_size, height)):
                for x in range(x_start, min(x_start + tile_size, width)):
                    if T_p[y][x] < tau:
                        continue

                    for proj_g in tile_gaussians:
                        dx = x - proj_g['mu_2d'][0]
                        dy = y - proj_g['mu_2d'][1]
                        q = proj_g['A'] * dx**2 + 2 * proj_g['B'] * dx * dy + proj_g['C'] * dy**2

                        threshold_q = -2.0 * math.log(epsilon / proj_g['o'])

                        if q > threshold_q:
                            continue

                        alpha_p = proj_g['o'] * math.exp(-0.5 * q)

                        if T_p[y][x] < tau:
                            break

                        C_p[y][x][0] += T_p[y][x] * alpha_p * proj_g['c'][0]
                        C_p[y][x][1] += T_p[y][x] * alpha_p * proj_g['c'][1]
                        C_p[y][x][2] += T_p[y][x] * alpha_p * proj_g['c'][2]
                        T_p[y][x] *= (1.0 - alpha_p)

    return C_p
```

### Parameters
*   $\epsilon$: Truncation threshold for fragment validity. Typically $1/255$ [S2, unofficial].
*   $\tau$: Termination threshold for early stopping. Typically $10^{-4}$ [S2, unofficial].
*   $\lambda$: Weight coefficient for the $L_{D-SSIM}$ loss term. Value not specified in the sources [S1, unofficial].

### Edge Cases and Pitfalls
*   **Tightly Coupled Checking-while-Blending:** Pixel validity checking, transmittance checking, and blending are executed simultaneously in each iteration due to shared alpha calculation. This prevents predetermination of valid pixels and causes ineffective computations due to spatial and temporal redundancy [S2, unofficial].
*   **Infinite Support:** Gaussians have infinite mathematical support, necessitating the truncation threshold $\epsilon$ to discard negligible contributions [S2, unofficial].
*   **Precision:** The quadratic form $q(x,y)$ and exponential calculations must be handled with care to avoid numerical instability for very small or large covariances [G].
*   **Degenerate Input:** If a Gaussian has zero or near-zero opacity, the threshold calculation $Q_{th,i}$ may become unstable. Guard against division by zero or log of zero [G].

## Subtopics

### DeGS (Decoupled Gaussian Splatting)
A scalable architecture that decouples the standard pipeline into parsing, reorganization, and blending stages to improve processing element (PE) utilization by eliminating redundancies [S2, unofficial].

### Splaxel
A distributed training method for large-scale scenes that uses Gaussian-level communication schemes to mitigate the communication bottleneck inherent in the standard pipeline [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The pipeline is dominated by the rasterization and blending steps. The "checking-while-blending" nature means every valid fragment requires alpha calculation and blending [S2, unofficial].
*   **Memory Complexity:** Requires storing $N$ 3D Gaussians and intermediate projected data. Tile-based storage reduces memory pressure for sparse scenes [S2, unofficial].
*   **Performance:** Achieves significantly higher rendering efficiency compared to conventional neural implicit representations [S1, unofficial]. However, scaling to large scenes is challenging due to dynamic, view-dependent access patterns [S1, unofficial].
*   **Strengths:** Real-time rendering capabilities, high-fidelity detail capture, explicit representation allows for easy manipulation [S1, unofficial].
*   **Limitations:** Tightly coupled checking and blending lead to inefficient PE utilization in hardware accelerators [S2, unofficial]. Scaling to very large scenes requires complex distributed training schemes [S1, unofficial].
*   **When to use:** Standard real-time novel view synthesis and training of moderate-scale scenes [S1, S2, unofficial].
*   **When not to use:** When hardware efficiency is critical for very large scenes without decoupling (consider DeGS [S2, unofficial]) or when distributed training communication is a bottleneck (consider Splaxel [S1, unofficial]).

## Background
3D Gaussian Splatting (3DGS) emerged as a dominant solution for high-fidelity, real-time scene rendering, training by optimizing explicit 3D Gaussians [S1, unofficial]. The standard pipeline was introduced in the foundational 3DGS paper [27, 46, 54] cited in [S1, unofficial]. It represents a scene as a collection of 3D spatial Gaussian attributes [S2, unofficial]. The method differs from neural implicit representations by using explicit primitives [S1, unofficial]. Recent work like DeGS [S2, unofficial] and Splaxel [S1, unofficial] has analyzed and optimized this standard pipeline for scalability and hardware efficiency.

## Sources
[S1] Splaxel: Efficient Distributed Training of 3D Gaussian Splatting for Large-scale Scene Reconstruction via Pixel-level Communication, https://doi.org/10.48550/arxiv.2606.18588, fetched 2026-10-26 (unofficial)
[S2] DeGS: A Scalable 3DGS Architecture via Decoupled Workload Parsing and Reorganization, https://arxiv.org/abs/2608.02099, fetched 2026-10-29 (unofficial)
