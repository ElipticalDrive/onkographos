# L2G-NeRF

Also called: Local-to-Global Registration for Bundle-Adjusting Neural Radiance Fields

## Overview
L2G-NeRF is a bundle-adjusting method for Neural Radiance Fields that jointly optimizes neural 3D representations and camera poses by combining a local photometric alignment objective with a global geometric alignment objective [S1]. It solves the problem of rendering distortions caused by inaccurate camera poses, which standard NeRF assumes are known or poorly handled by direct parametric optimization [S2, unofficial]. Unlike sibling methods like BARF [6872-barf-bundle-adjusting-neural-radiance-fields.md] that rely solely on global parametric optimization, L2G-NeRF uses a local-to-global process: it first learns a pixel-wise flexible alignment (non-parametric) to handle large displacements, then applies a frame-wise constrained parametric alignment (global rigid transformation) to enforce geometric consistency [S1]. This hybrid approach avoids the suboptimal solutions typical of pure parametric methods and the geometric inconsistency of pure non-parametric methods [S1].

## How it works
L2G-NeRF operates in two stages: Local Alignment and Global Alignment. It applies to both 2D neural images and 3D NeRFs [S1]. The method assumes a collection of images $\{I_i\}_{i=1}^M$ and query coordinates $\{x_j\}_{j=1}^N$.

### Inputs and Outputs
*   **Inputs:** Set of images $\{I_i\}_{i=1}^M$, query pixel coordinates $\{x_j\}_{j=1}^N$ (for 2D) or ray origins/directions (for 3D), initial camera poses (typically identity $T_i = I$), and hyperparameters $\lambda, n_r, n_t$.
*   **Outputs:** Optimized neural field parameters $\Theta$, optimized global camera poses $\{T^*_i\}_{i=1}^M$, and local warp field parameters $\Phi$.

### Data Structures
1.  **Neural Field MLP ($f_R$):**
    *   **3D NeRF:** Input $\mathbb{R}^3$ (3D coordinate), Output $\mathbb{R}^4$ ($[c; \sigma]$ where $c \in \mathbb{R}^3$ is color, $\sigma \in \mathbb{R}$ is density) [S1].
    *   **2D Image:** Input $\mathbb{R}^2$ (2D coordinate), Output $\mathbb{R}^3$ (RGB color) [S1].
    *   Parameters: $\Theta$.
2.  **Warp Neural Field MLP ($f_W$):**
    *   Input $\mathbb{R}^2$ (pixel coordinate $x$) and frame embedding $\ell_i \in \mathbb{R}^k$.
    *   Output: Lie algebra vector (se(2) for 2D rigid/homography, or se(3)/sl(3) for 3D context, though the paper specifies se(2)/sl(3) for the warp field in the 2D derivation and extends to SE(3) for global poses) [S1].
    *   Parameters: $\Phi$.
3.  **Camera Poses:**
    *   Global: $T^*_i \in SE(3)$, parametrized as $[R|t]$ where $R = \exp(r)$ via exponential map from $\mathfrak{so}(3)$ to $SO(3)$, and $t \in \mathbb{R}^3$ [S1].
    *   Local: $T_{ji} \in SE(2)$ or $SL(3)$, modeled by the warp field [S1].

### Numbered Steps

1.  **Initialization:**
    *   Initialize all global camera poses to identity: $T_i = I \quad \forall i$ [S1].
    *   Initialize neural field parameters $\Theta$ and warp field parameters $\Phi$ [S1].
    *   Initialize frame embeddings $\ell_i$ [S1].
    *   **Pose Perturbation:** To aid convergence, perturb initial poses using right multiplication. Add noise $r \sim \mathcal{N}(0, n_r I)$ to rotation (Lie algebra $\mathfrak{so}(3)$) and $t \sim \mathcal{N}(0, n_t I)$ to translation [S1]. The noise multipliers $n_r$ and $n_t$ start at base values (e.g., $n_r=0.01, n_t=0.1$) and are linearly increased by a common factor $\{n_c\}_{c=2}^9$ during training [S1].

2.  **Stage 1: Local Alignment (Pixel-wise Flexible Alignment):**
    *   For each image $i$ and pixel $j$, compute the local transformation $T_{ji}$ using the warp neural field:
        $$ T_{ji} = W(x_j; \ell_i, \Phi) = \exp(f_W(x_j; \ell_i, \Phi)) $$
        where $\exp(\cdot)$ is the exponential map from the Lie algebra to the Lie group (se(2) $\to$ SE(2) or sl(3) $\to$ SL(3)) [S1].
    *   Compute the rendered color $R(T_{ji} x_j; \Theta)$ for 2D, or $R(T_{ji} z_k x_j; \Theta)$ for 3D (see rendering below).
    *   Minimize the local photometric objective:
        $$ \mathcal{L}_{local} = \sum_{i=1}^M \sum_{j=1}^N \| R(T_{ji} x_j; \Theta) - I_i(x_j) \|^2 $$
        This step optimizes $\Phi, \ell_i, \Theta$ to align pixels individually [S1].

3.  **Stage 2: Global Alignment (Frame-wise Constrained Parametric Alignment):**
    *   Solve for the global transformation $T^*_i$ for each frame $i$ by minimizing the alignment error between the local transformations $T_{ji}$ and the global transformation $T_i$. This is an orthogonal Procrustes problem:
        $$ T^*_i = \arg \min_{T_i} \sum_{j=1}^N \| T_{ji} x_j - T_i x_j \|^2 $$
    *   **Closed-form Solution (Procrustes):**
        1.  Compute centroids: $\bar{x} = \frac{1}{N}\sum_{j=1}^N x_j$ and $\overline{Tx} = \frac{1}{N}\sum_{j=1}^N T_{ji} x_j$ [S1].
        2.  Compute the covariance matrix $H$:
            $$ H = \sum_{j=1}^N (x_j - \bar{x})(T_{ji} x_j - \overline{Tx})^T $$
        3.  Compute SVD of $H$: $H = U S V^T$ [S1].
        4.  Compute rotation $R$ and translation $t$:
            $$ R = V U^T $$
            $$ t = -R\bar{x} + \overline{Tx} $$
        5.  Construct $T^*_i = [R|t]$ [S1].
    *   This step provides differentiable gradients from the global pose to the local warp field parameters [S1].

4.  **Joint Optimization:**
    *   Minimize the combined relaxed objective function:
        $$ \min_{\{T_{ji}\}, \Theta} \sum_{i=1}^M \sum_{j=1}^N \| R(T_{ji} x_j; \Theta) - I_i(x_j) \|^2 + \lambda \| T_{ji} x_j - T^*_i x_j \|^2 $$
        where $\lambda$ is the weighting factor for the global constraint [S1].
    *   The term $\lambda \| T_{ji} x_j - T^*_i x_j \|^2$ acts as a soft constraint, pulling the local pixel-wise alignments toward the globally consistent rigid transformation [S1].
    *   Gradients are backpropagated through the volume rendering function $g$ and the warp field $W$ to update $\Theta, \Phi, \ell_i$ and the global poses $T^*_i$ (via the differentiable Procrustes solver) [S1].

### Rendering Formula (3D NeRF)
For 3D NeRF, the rendering color $R(x)$ at pixel $x$ is computed via volume rendering [S1]:
$$ R(x) = \int_{z_{near}}^{z_{far}} T(x, z) \sigma(zx) c(zx) dz $$
where $T(x, z) = \exp(-\int_{z_{near}}^z \sigma(z'x) dz')$ is the transmittance [S1].
Numerically, this is discretized using $K$ points sampled along a ray at depths $\{z_1, ..., z_K\}$ [S1]:
1.  Transform 3D points by the pose $T$: $p_k = T z_k x$.
2.  Query neural field: $y_k = f_R(p_k; \Theta) = [c_k; \sigma_k]$ [S1].
3.  Composite: $R(x) = g(y_1, ..., y_K)$ using the standard differentiable volume rendering equation [G].

### Parameters
*   $\lambda$: Global alignment multiplier.
    *   Synthetic/object-centric scenes: $1 \times 10^2$ [S1].
    *   Forward-facing LLFF scenes: Floated between $1 \times 10^2$ and $1 \times 10^5$ [S1].
*   $n_r$: Base rotation noise multiplier. Range: 0.01 to 0.09 [S1].
*   $n_t$: Base translation noise multiplier. Range: 0.3 to 0.7 [S1].
*   $K$: Number of sample points per ray. Not given in the sources.
*   $\Theta$: Neural field weights.
*   $\Phi$: Warp field weights.
*   $\ell_i$: Frame embedding.

### Edge Cases and Pitfalls
*   **Large $\lambda$:** A large $\lambda$ (e.g., $1 \times 10^5$) improves geometric accuracy but reduces robustness, potentially causing divergence on difficult scenes like "Flower" [S1].
*   **Inward-facing 360° scenes:** L2G-NeRF fails to recover camera poses from identity transformation for inward-facing 360° scenes with large rotation displacements [S1].
*   **Divergence:** If noise perturbations are too large (e.g., $n_c=8$ for L2G-NeRF vs $n_c=4$ for BARF), the method may fail to converge [S1].
*   **Suboptimal Solutions:** Removing the global objective ($\lambda=0$) leads to divergence to suboptimal poses and ghosting artifacts, as local alignments do not obey geometric constraints [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.linalg import svd

def exponential_map_se2_to_se2(warp_output):
    """
    Maps 2D Lie algebra vector [tx, ty, theta] to SE(2) matrix.
    Simplified for implementation: returns rotation matrix R and translation t.
    Note: The paper uses exp() from se(2) to SE(2).
    """
    tx, ty, theta = warp_output
    # Standard SE(2) exponential map
    c, s = np.cos(theta), np.sin(theta)
    if np.isclose(theta, 0):
        R = np.eye(2)
        t = np.array([tx, ty])
    else:
        R = np.array([[c, -s], [s, c]])
        # Inverse of (I - R) * [0; 1] approximation or standard formula
        # For small theta, t approx [tx, ty]. For general, see Lie theory texts.
        # Assuming standard implementation of exp:
        inv_I_R = np.linalg.inv(np.eye(2) - R)
        t = inv_I_R @ np.array([tx, ty])
    return np.vstack([np.hstack([R, t]), [0, 0, 1]])

def orthogonal_procrustes(points_source, points_target):
    """
    Solves for R, t minimizing || R @ x + t - y ||^2.
    points_source: (N, 2)
    points_target: (N, 2)
    Returns: R (2,2), t (2,)
    """
    mu_x = np.mean(points_source, axis=0)
    mu_y = np.mean(points_target, axis=0)
    
    # Center points
    X = points_source - mu_x
    Y = points_target - mu_y
    
    # Covariance matrix
    H = X.T @ Y
    
    U, S, Vt = svd(H)
    R = Vt.T @ U.T
    
    # Check for reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
        
    t = mu_y - R @ mu_x
    return R, t

def volume_render(poses, neural_field, ray_origins, ray_directions, K, near, far):
    """
    Renders images given poses and neural field.
    """
    # Sample points along rays
    t_vals = np.linspace(near, far, K)
    points_3d = ray_origins[:, None, :] + ray_directions[:, None, :] * t_vals[None, :, None]
    
    # Transform points by pose
    # pose is 4x4 matrix [R|t; 0 0 0 1]
    # Homogeneous coordinates
    points_homo = np.concatenate([points_3d, np.ones_like(points_3d[..., :1])], axis=-1) # (B, K, 4)
    points_transformed = (points_homo @ poses.T)[:, :, :3] # (B, K, 3)
    
    # Query neural field
    # neural_field is a function f_R: R^3 -> R^4
    colors_densities = neural_field(points_transformed) # (B, K, 4)
    colors = colors_densities[..., :3]
    densities = colors_densities[..., 3]
    
    # Compute weights
    deltas = t_vals[1:] - t_vals[:-1]
    deltas = np.concatenate([deltas, np.array([0.001])], axis=0) # Last delta
    
    alpha = 1.0 - torch.exp(-densities * deltas) # (B, K)
    T = torch.cumprod(torch.exp(-densities * deltas), dim=1) # (B, K)
    T = torch.cat([torch.ones_like(T[:, :1]), T[:, :-1]], dim=1)
    
    weights = alpha * T
    rendered_colors = torch.sum(weights[..., None] * colors, dim=1)
    
    return rendered_colors

def l2g_nerf_step(images, ray_origins, ray_directions, neural_field, warp_field, embeddings, poses, lambda_global, K, near, far):
    """
    One step of L2G-NeRF optimization.
    """
    M = len(images)
    N = ray_origins.shape[0] # Pixels per image
    
    # Stage 1: Local Alignment
    local_transforms = []
    for i in range(M):
        # Get warp output for all pixels in image i
        # x_j are pixel coordinates (2D)
        x_j = get_pixel_coordinates(images[i].shape) # (N, 2)
        warp_input = torch.cat([x_j, embeddings[i].expand(N, -1)], dim=-1)
        warp_output = warp_field(warp_input) # (N, 3) for se(2)
        
        # Convert to SE(2) matrices (homogeneous 3x3)
        T_ji = []
        for w in warp_output:
            T_ji.append(exponential_map_se2_to_se2(w.numpy()))
        T_ji = np.array(T_ji) # (N, 3, 3)
        local_transforms.append(T_ji)
        
    # Compute Local Photometric Loss
    # Render using local transforms
    # Note: In 3D, T_ji is applied to the ray origin/direction or 3D points.
    # The paper formulates R(T_ji x_j; Theta). For 3D, x_j is 2D pixel, 
    # ray is defined by x_j. T_ji transforms the ray.
    
    rendered_local = []
    for i in range(M):
        # Transform rays by local transform T_ji
        # This part requires specific ray transformation logic based on T_ji
        # Assuming T_ji is applied to the 3D points sampled on the ray
        # Simplified: Assume we have a function to transform rays
        rays_transformed = transform_rays(ray_origins, ray_directions, local_transforms[i])
        rendered = volume_render(poses, neural_field, rays_transformed.origins, rays_transformed.directions, K, near, far)
        rendered_local.append(rendered)
        
    loss_local = sum(torch.mean((rendered_local[i] - images[i])**2) for i in range(M))
    
    # Stage 2: Global Alignment (Procrustes)
    global_transforms = []
    for i in range(M):
        # Source points: x_j (pixel coords in image space? Or 3D points?)
        # The paper says: T*_i = argmin || T_ji x_j - T_i x_j ||^2
        # This implies x_j are 2D points in the image plane for the 2D case.
        # For 3D NeRF, the "local transformation" T_ji is a 2D warp?
        # The paper states: "T_ji are pixel-wise local transformations... modeled by warp neural field... exp() from se(2) or sl(3)".
        # And "T*_i ... solved by ... orthogonal Procrustes".
        # In 3D, the global pose T_i is SE(3). The local T_ji is likely a 2D homography/warp 
        # that approximates the view change for that pixel.
        # The Procrustes problem aligns the 2D local warps to the 2D projection of the global SE(3) pose.
        
        x_j = get_pixel_coordinates(images[i].shape) # (N, 2)
        # Apply local transforms to x_j to get transformed pixel locations
        # T_ji is 3x3. x_j is (N, 2). Convert x_j to homogeneous (N, 3)
        x_j_homo = np.hstack([x_j, np.ones((N, 1))])
        transformed_x_j = (x_j_homo @ local_transforms[i].T)[:, :2] # (N, 2)
        
        # Solve Procrustes to find T_i (SE(2) approximation for the global frame alignment in 2D space?)
        # Or does it solve for SE(3)? The paper says "classic orthogonal Procrustes problem" which is usually SE(2) or SE(3) for 3D points.
        # Given T_ji is SE(2)/SL(3) and x_j is 2D, the result T*_i is likely SE(2) representing the global 2D alignment.
        # However, for NeRF, we need SE(3).
        # The paper says: "T*_i ... are frame-wise global transformations".
        # And "R = V U^T, t = -R x + T x".
        # This suggests T*_i is the SE(2) matrix that best aligns the local 2D warps.
        # This SE(2) is then used to constrain the SE(3) pose?
        # Actually, the loss is || T_ji x_j - T*_i x_j ||^2.
        # If T*_i is SE(3), it cannot act on 2D x_j directly without projection.
        # The paper likely uses the 2D projection of the global SE(3) pose for the constraint.
        # For implementation simplicity, we assume T*_i is the SE(2) global alignment.
        
        R_i, t_i = orthogonal_procrustes(x_j, transformed_x_j)
        T_i_homo = np.eye(3)
        T_i_homo[:2, :2] = R_i
        T_i_homo[:2, 2] = t_i
        global_transforms.append(T_i_homo)
        
    # Global Constraint Loss
    # || T_ji x_j - T*_i x_j ||^2
    loss_global = 0
    for i in range(M):
        x_j_homo = np.hstack([get_pixel_coordinates(images[i].shape), np.ones((N, 1))])
        local_proj = (x_j_homo @ local_transforms[i].T)[:, :2]
        global_proj = (x_j_homo @ global_transforms[i].T)[:, :2]
        loss_global += torch.mean((local_proj - global_proj)**2)
        
    total_loss = loss_local + lambda_global * loss_global
    
    # Backpropagate
    total_loss.backward()
    
    return total_loss, global_transforms
```

## Operating characteristics
*   **Time Complexity:** More efficient than BARF [6872-barf-bundle-adjusting-neural-radiance-fields.md] because it computes gradients with respect to local poses (via the warp field) rather than global poses directly [S1].
*   **Memory Complexity:** Requires storing the warp field parameters $\Phi$ and embeddings $\ell_i$ in addition to the NeRF parameters $\Theta$ [S1].
*   **Measured Performance:** On NVIDIA GeForce RTX 2080 Ti, L2G-NeRF takes ~4.5 hours for synthetic objects and ~8 hours for real-world scenes, compared to ~8 and ~10.5 hours for BARF [S1].
*   **Strengths:** Robust to poor initialization; tolerates larger noise perturbations (up to $n_c=8$) before divergence compared to BARF ($n_c=4$) [S1]. Produces higher fidelity results and resolves large camera pose misalignment [S1].
*   **Limitations:** Fails on inward-facing 360° scenes with large rotation displacements [S1]. High $\lambda$ reduces robustness [S1].
*   **When to use:** When camera poses are unknown or inaccurate, and the scene is not a 360° inward-facing setup.
*   **When not to use:** For 360° inward-facing scenes with large rotations, or when computational resources are extremely limited (though it is faster than BARF).

## Background
L2G-NeRF was proposed in CVPR 2023 by Han Yan, Celong Liu, Chao Ma, and Xing Mei [S1]. It addresses the limitations of existing bundle-adjusting NeRF methods, which are susceptible to suboptimal solutions if poorly initialized (parametric methods) or fail to handle large displacements without geometric constraints (non-parametric methods) [S1]. The method builds on the principles of differentiable volume rendering and Lie group optimization [S1].

## Sources
[S1] Local-to-Global Registration for Bundle-Adjusting Neural Radiance Fields, https://doi.org/10.1109/cvpr52729.2023.00799, fetched 2026-10-29
[S2] CVPR2023で登場したNeRF論文を紹介, https://engineers.ntt.com/entry/2023/09/14/102624, fetched 2026-10-30 (unofficial)
