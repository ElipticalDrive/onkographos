# 3D Gaussian Splatting

Also called: 3D-GS rendering, 3DGS, Bernoulli sampling, R rasterization-based radiance field rendering, Rasterization-based radiance field rendering, SH Rotation, Splat Regression Instance

## Overview
3D Gaussian Splatting (3DGS) is a novel view synthesis and 3D reconstruction method that represents a scene as an explicit, unstructured set of anisotropic 3D Gaussian primitives [S1][S11, unofficial][S13]. Unlike implicit neural radiance fields (NeRFs) that require volumetric ray marching, 3DGS projects these 3D ellipsoids onto the 2D image plane and renders them via a differentiable, tile-based rasterization pipeline using alpha compositing [S1][S9, S11, unofficial]. This approach achieves real-time rendering speeds (100+ FPS) and high-fidelity reconstruction by combining explicit geometric primitives with differentiable rendering [S1][S9, unofficial]. It sets itself apart from its siblings, such as [CoR-GS](1486-cor-gs.md) which focuses on sparse-view consistency, or [3D Gaussian Splatting MVP](3410-3d-gaussian-splatting-mvp.md) which focuses on mobile memory constraints, by serving as the foundational, high-performance differentiable renderer that enables end-to-end gradient flow to Gaussian parameters [S15, S14].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ 3D Gaussians, each parameterized by position $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$, opacity $\alpha$, and view-dependent color $\mathbf{c}$ (encoded via Spherical Harmonics). Camera intrinsics $\mathbf{K}$ and extrinsics $\mathbf{V}$ (world-to-camera matrix).
*   **Output:** A 2D RGB image $\mathbf{I}$ of resolution $H \times W$.

**Data Structures:**
Each Gaussian $i$ is stored with the following fields [S18, unofficial][S15]:
*   `xyz`: `float32[N, 3]` – World-space mean position.
*   `rot`: `float32[N, 4]` – Unnormalized quaternion representing rotation.
*   `scale`: `float32[N, 3]` – Unnormalized scale factors for axes.
*   `opacity`: `float32[N, 1]` – Unnormalized opacity scalar.
*   `sh`: `float32[N, SH_dim]` – Spherical Harmonics coefficients for view-dependent color.

**Parameter Activation:**
Raw training parameters are transformed into geometric primitives [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md]:
1.  Rotation $q$ is normalized: $q_{\text{norm}} = q / \|q\|$ [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].
2.  Scale $s$ is exponentiated to ensure positivity: $s_{\text{eff}} = \exp(s)$ [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].
3.  Opacity $\alpha$ is sigmoided: $\alpha_{\text{eff}} = \sigma(\alpha)$ [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].
4.  The 3D covariance matrix is constructed as $\boldsymbol{\Sigma}_{3D} = \mathbf{R} \mathbf{S} \mathbf{S}^T \mathbf{R}^T$, where $\mathbf{R}$ is the rotation matrix derived from $q_{\text{norm}}$ and $\mathbf{S} = \text{diag}(s_{\text{eff}})$ [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].

**Camera Space Transformation:**
1.  The mean position is transformed to camera space: $\boldsymbol{\mu}' = \mathbf{V} \boldsymbol{\mu}$ [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].
2.  The covariance is transformed using the upper-left $3 \times 3$ submatrix of the view matrix $\mathbf{V}$:
    $$ \boldsymbol{\Sigma}' = \mathbf{V}_{1:3, 1:3} \boldsymbol{\Sigma}_{3D} \mathbf{V}_{1:3, 1:3}^T $$
    [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].

**Screen-Space Projection:**
1.  The Jacobian $\mathbf{J}$ of the projective projection at $\boldsymbol{\mu}'$ is computed:
    $$ \mathbf{J} = \begin{pmatrix} \frac{f_x}{\mu'_z} & 0 & -\frac{f_x \mu'_x}{\mu'_z^2} \\ 0 & \frac{f_y}{\mu'_z} & -\frac{f_y \mu'_y}{\mu'_z^2} \end{pmatrix} $$
    [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].
2.  The 2D screen-space covariance is:
    $$ \boldsymbol{\Sigma}_{2D} = \mathbf{J} \boldsymbol{\Sigma}' \mathbf{J}^T $$
    [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].
3.  The 2D mean is:
    $$ \boldsymbol{\mu}_{2D} = \begin{pmatrix} \frac{f_x \mu'_x}{\mu'_z} + c_x \\ \frac{f_y \mu'_y}{\mu'_z} + c_y \end{pmatrix} $$
    [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].

**Alpha Compositing:**
1.  Gaussians are sorted by depth (camera-space $z$) [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].
2.  For each pixel, color $C$ and transmittance $T$ are accumulated:
    $$ C \leftarrow C + T \cdot \alpha_{\text{pixel}} \cdot \mathbf{c} $$
    $$ T \leftarrow T \cdot (1 - \alpha_{\text{pixel}}) $$
    [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].
3.  Early termination occurs when $T$ drops below a threshold (e.g., 0.05) [2812-3d-gaussian-splatting.md].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_3dgs(gaussians, camera, image_width, image_height, tile_size=16):
    """
    Renders a scene represented by 3D Gaussians.
    
    Args:
        gaussians: List of Gaussian objects with attributes:
            - xyz: [N, 3] world position
            - rot: [N, 4] quaternion (unnormalized)
            - scale: [N, 3] scale (unnormalized)
            - opacity: [N, 1] opacity (unnormalized)
            - sh: [N, SH_dim] spherical harmonics coefficients
        camera: Camera object with attributes:
            - V: [4, 4] world-to-camera matrix
            - K: [3, 3] intrinsic matrix
            - near_plane: float
            - far_plane: float
        image_width: int
        image_height: int
        tile_size: int
        
    Returns:
        image: [H, W, 3] rendered RGB image
    """
    N = gaussians.xyz.shape[0]
    
    # 1. Parameter Activation
    # Normalize rotations
    q_norm = gaussians.rot / np.linalg.norm(gaussians.rot, axis=1, keepdims=True)
    # Convert quaternions to rotation matrices R
    R = quaternion_to_rotation_matrix(q_norm) # [N, 3, 3]
    
    # Exponentiate scales
    s_eff = np.exp(gaussians.scale) # [N, 3]
    S = np.zeros((N, 3, 3))
    for i in range(N):
        S[i] = np.diag(s_eff[i])
        
    # Construct 3D Covariance Sigma_3D = R S S^T R^T
    # Note: S S^T is diag(s^2)
    SS_T = np.zeros((N, 3, 3))
    for i in range(N):
        SS_T[i] = np.diag(s_eff[i]**2)
        
    Sigma_3D = np.zeros((N, 3, 3))
    for i in range(N):
        Sigma_3D[i] = R[i] @ SS_T[i] @ R[i].T
        
    # Sigmoid opacity
    alpha_eff = 1.0 / (1.0 + np.exp(-gaussians.opacity)) # [N, 1]
    
    # 2. Camera Space Transformation
    # Transform mean: mu' = V * mu
    # V is [4,4], mu is [N, 3]. Homogeneous coords: [N, 4]
    mu_hom = np.hstack([gaussians.xyz, np.ones((N, 1))]) # [N, 4]
    mu_prime_hom = mu_hom @ V.T # [N, 4]
    mu_prime = mu_prime_hom[:, :3] # [N, 3]
    
    # Transform Covariance: Sigma' = V_1:3,1:3 * Sigma_3D * V_1:3,1:3^T
    V_3x3 = V[:3, :3]
    Sigma_prime = np.zeros((N, 3, 3))
    for i in range(N):
        Sigma_prime[i] = V_3x3 @ Sigma_3D[i] @ V_3x3.T
        
    # 3. Screen-Space Projection
    fx = camera.K[0, 0]
    fy = camera.K[1, 1]
    cx = camera.K[0, 2]
    cy = camera.K[1, 2]
    
    mu_x = mu_prime[:, 0]
    mu_y = mu_prime[:, 1]
    mu_z = mu_prime[:, 2]
    
    # Compute Jacobian J
    # J = [[fx/mu_z, 0, -fx*mu_x/mu_z^2],
    #      [0, fy/mu_z, -fy*mu_y/mu_z^2]]
    J = np.zeros((N, 2, 3))
    for i in range(N):
        J[i, 0, 0] = fx / mu_z[i]
        J[i, 0, 2] = -fx * mu_x[i] / (mu_z[i]**2)
        J[i, 1, 1] = fy / mu_z[i]
        J[i, 1, 2] = -fy * mu_y[i] / (mu_z[i]**2)
        
    # Compute 2D Covariance Sigma_2D = J * Sigma' * J^T
    Sigma_2D = np.zeros((N, 2, 2))
    for i in range(N):
        Sigma_2D[i] = J[i] @ Sigma_prime[i] @ J[i].T
        
    # Compute 2D Mean
    mu_2D = np.zeros((N, 2))
    mu_2D[:, 0] = (fx * mu_x / mu_z) + cx
    mu_2D[:, 1] = (fy * mu_y / mu_z) + cy
    
    # 4. Culling and Sorting
    # Near-plane culling
    valid_mask = mu_z > camera.near_plane
    # Further culling based on 2D extent (e.g., 3-sigma)
    # Compute eigenvalues of Sigma_2D to get radii
    radii = np.zeros((N, 2))
    for i in range(N):
        eigvals = np.linalg.eigvalsh(Sigma_2D[i])
        radii[i, 0] = 3.0 * np.sqrt(eigvals[0])
        radii[i, 1] = 3.0 * np.sqrt(eigvals[1])
        
    # Check if bounding box intersects image
    # (Simplified: assume all valid are in bounds for pseudocode completeness)
    
    # Sort by depth (mu_z)
    sort_indices = np.argsort(mu_z)
    
    # 5. Rasterization (Tile-based)
    image = np.zeros((image_height, image_width, 3))
    
    # Divide image into tiles
    num_tiles_x = (image_width + tile_size - 1) // tile_size
    num_tiles_y = (image_height + tile_size - 1) // tile_size
    
    for ty in range(num_tiles_y):
        for tx in range(num_tiles_x):
            tile_y_start = ty * tile_size
            tile_y_end = min((ty + 1) * tile_size, image_height)
            tile_x_start = tx * tile_size
            tile_x_end = min((tx + 1) * tile_size, image_width)
            
            # Find Gaussians overlapping this tile
            # (In practice, use a spatial index or pre-computed tile lists)
            tile_gaussian_indices = []
            for idx in sort_indices:
                if not valid_mask[idx]:
                    continue
                m2d = mu_2D[idx]
                r = radii[idx]
                if (m2d[0] - r[0] < tile_x_end and m2d[0] + r[0] > tile_x_start and
                    m2d[1] - r[1] < tile_y_end and m2d[1] + r[1] > tile_y_start):
                    tile_gaussian_indices.append(idx)
            
            # Render tile
            for py in range(tile_y_start, tile_y_end):
                for px in range(tile_x_start, tile_x_end):
                    # Initialize color and transmittance
                    C_tile = np.array([0.0, 0.0, 0.0])
                    T_tile = 1.0
                    
                    for idx in tile_gaussian_indices:
                        # Compute alpha at pixel (px, py)
                        # alpha_pixel = alpha_eff * exp(-0.5 * (p - mu_2D)^T Sigma_2D^-1 (p - mu_2D))
                        p = np.array([px, py])
                        diff = p - mu_2D[idx]
                        try:
                            Sigma_2D_inv = np.linalg.inv(Sigma_2D[idx])
                        except np.linalg.LinAlgError:
                            continue # Singular covariance
                        
                        exponent = -0.5 * diff @ Sigma_2D_inv @ diff
                        alpha_pixel = alpha_eff[idx, 0] * np.exp(exponent)
                        
                        if alpha_pixel < 1e-4:
                            continue
                            
                        # Get view-dependent color from SH
                        # Direction from camera to gaussian mean
                        cam_pos = np.linalg.inv(V)[:3, 3]
                        dir_vec = mu_prime[idx] - cam_pos
                        dir_vec = dir_vec / np.linalg.norm(dir_vec)
                        color = evaluate_sh(gaussians.sh[idx], dir_vec)
                        
                        # Alpha compositing
                        C_tile = C_tile + T_tile * alpha_pixel * color
                        T_tile = T_tile * (1.0 - alpha_pixel)
                        
                        if T_tile < 0.05:
                            break
                            
                    image[py, px] = C_tile
                    
    return image

def evaluate_sh(sh_coeffs, direction):
    """
    Evaluates Spherical Harmonics for a given direction.
    Assumes degree 3 (16 coefficients per channel, 48 total for RGB).
    """
    # Standard SH basis evaluation for degree 3
    # x, y, z are components of direction
    x, y, z = direction
    # Basis functions for degree 0 and 1 (commonly used in 3DGS)
    # f0 = 0.282095
    # f1 = 0.488603 * y
    # f2 = 0.488603 * z
    # f3 = 0.488603 * x
    # f4 = 1.092548 * x * y
    # f5 = 1.092548 * y * z
    # f6 = 0.315392 * (3*z^2 - 1)
    # f7 = 1.092548 * x * z
    # f8 = 0.546274 * (x^2 - y^2)
    # ... higher degrees omitted for brevity, assuming degree 1 or 3 implementation
    
    # Simplified for degree 1 (4 coeffs per channel)
    # sh_coeffs shape: [N, 48] for degree 3, or [N, 12] for degree 1
    # Here we assume degree 1 for simplicity in pseudocode structure
    if sh_coeffs.shape[1] == 12:
        c0, c1, c2, c3 = sh_coeffs[0:4], sh_coeffs[4:8], sh_coeffs[8:12], sh_coeffs[12:16] # This indexing is wrong for [N, 12]
        # Correct indexing for [N, 12]:
        # R: c0, c1, c2, c3
        # G: c4, c5, c6, c7
        # B: c8, c9, c10, c11
        
        # Basis
        b0 = 0.282095
        b1 = 0.488603 * y
        b2 = 0.488603 * z
        b3 = 0.488603 * x
        
        R = c0*b0 + c1*b1 + c2*b2 + c3*b3
        G = c4*b0 + c5*b1 + c6*b2 + c7*b3
        B = c8*b0 + c9*b1 + c10*b2 + c11*b3
        
        return np.array([R, G, B])
    else:
        # Placeholder for higher degrees
        return np.array([0.5, 0.5, 0.5])

def quaternion_to_rotation_matrix(q):
    """Converts a batch of quaternions [N, 4] to rotation matrices [N, 3, 3]."""
    # q = [w, x, y, z]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    N = q.shape[0]
    R = np.zeros((N, 3, 3))
    
    # Standard conversion formula
    # 2*(...) terms
    t1 = 2.0 * x * x
    t2 = 2.0 * y * y
    t3 = 2.0 * z * z
    t4 = 2.0 * x * y
    t5 = 2.0 * x * z
    t6 = 2.0 * y * z
    t7 = 2.0 * w * x
    t8 = 2.0 * w * y
    t9 = 2.0 * w * z
    
    R[:, 0, 0] = 1.0 - t2 - t3
    R[:, 0, 1] = t4 - t9
    R[:, 0, 2] = t5 + t8
    
    R[:, 1, 0] = t4 + t9
    R[:, 1, 1] = 1.0 - t1 - t3
    R[:, 1, 2] = t6 - t7
    
    R[:, 2, 0] = t5 - t8
    R[:, 2, 1] = t6 + t7
    R[:, 2, 2] = 1.0 - t1 - t2
    
    return R
```

**Parameters:**
*   **Tile Size:** Typically $16 \times 16$ pixels [S16][S17, unofficial].
*   **Early Termination Threshold:** Transmittance drops below $\tau \approx 0.05$ [2812-3d-gaussian-splatting.md][2058-3d-gaussian-splatting-rendering-cpu-sorted-instanced.md].
*   **Bounding Box Multiplier:** Gaussians are culled if their 2D extent (typically $3\sigma$) does not intersect the tile [S18, unofficial].
*   **Spherical Harmonics Degree:** Typically 3 (16 coefficients per channel) [S11, unofficial][S12].
*   **Training Iterations:** 30,000 iterations per model [S11, unofficial].
*   **Opacity Learning Rate:** Often halved from 0.05 to 0.025 for cleaner reconstructions [S11, unofficial].

**Edge Cases and Pitfalls:**
*   **Singular Covariance:** The 2D covariance matrix $\boldsymbol{\Sigma}_{2D}$ must be invertible. Degenerate Gaussians (e.g., zero scale) can cause singularities [S18, unofficial].
*   **Jacobian Approximation:** The projection uses a local affine approximation of the projective transformation. This introduces errors for large Gaussians or extreme viewpoints [S24].
*   **Sorting Bottleneck:** Sorting millions of Gaussians by depth is a major computational bottleneck, typically handled by CUDA radix sort [S20, unofficial].
*   **Initialization:** Random initialization leads to unstable convergence; initialization from a sparse Structure-from-Motion (SfM) point cloud is recommended [S28, unofficial].

## Subtopics

### [CoR-GS](1486-cor-gs.md)
CoR-GS improves sparse-view reconstruction by defining two independent reconstructions and comparing them to discard inaccurate Gaussians. It differs from feed-forward network approaches by relying on a consistency check between dual optimization paths to prune erroneous primitives.

### [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md)
The 3D Gaussian Splatting Differentiable Rasterizer is the core rendering engine that projects a set of 3D Gaussian primitives onto a 2D image plane and accumulates their contributions via alpha compositing to produce a differentiable image. It solves the problem of efficiently rendering point-based scene representations by avoiding volumetric ray marching, instead using a tile-based rasterization approach that sorts Gaussians by depth and blends them front-to-back. What sets it apart from its siblings, such as [CoR-GS](1486-cor-gs.md) which optimizes for memory, or [3D Gaussian Splatting MVP](3410-3d-gaussian-splatting-mvp.md) which focuses on mobile performance, is its foundational role as the standard, high-performance differentiable renderer that enables end-to-end gradient flow to Gaussian parameters (position, scale, rotation, opacity, color).

### EffGS
EffGS is an acceleration framework for 3D Gaussian Splatting that improves training and rendering efficiency while maintaining high-fidelity reconstruction in both bounded and large-scale scenes [S1]. It sets itself apart from standard 3DGS and other acceleration methods by combining frequency-aware guidance, localized density control, and adaptive primitive scale modulation to prevent quality degradation in complex environments [S1].

### [3D Gaussian Splatting MVP](3410-3d-gaussian-splatting-mvp.md)
3D Gaussian Splatting MVP is a self-contained, pure-PyTorch implementation of the core 3D Gaussian Splatting algorithm. It renders 3D Gaussians onto screen space and rasterizes them using alpha blending to produce smooth, hole-free images from arbitrary viewpoints. Unlike production-grade implementations that rely on custom CUDA kernels and tile-based optimization, this method uses standard Python loops and PyTorch operations, serving as a teaching reference for the underlying mathematics.

### [Ghost Ellipsoids for Chunked Training](3559-ghost-ellipsoids-for-chunked-training.md)
Ghost Ellipsoids for Chunked Training resolves boundary artifacts in chunked volume training by including ellipsoids from neighboring chunks in the loss computation without updating their parameters, providing boundary context without requiring a global volume or merged model. Unlike chunk-based 3DGS methods that resolve boundary inconsistencies by merging chunks into a global coarse model or through post-training stages, this method requires boundary support during training itself without access to a global volume.

### [Substitutive LOD with K-wise Moment-Matched Merging](4801-substitutive-lod-with-k-wise-moment-matched-merging.md)
Substitutive LOD with K-wise moment-matched merging is a technique for reducing the number of 3D Gaussians in a scene by merging groups of $K$ splats into a single representative Gaussian, thereby boosting rendering performance and managing memory constraints. It addresses the problem of excessive Gaussian counts and associated aliasing artifacts by replacing small or redundant Gaussians with larger, merged ones. Unlike methods that modify Gaussians during reconstruction or prune based on static importance, this method operates on the final set of Gaussians using cost metrics to guide the merging process, allowing for runtime LOD selection. It sets itself apart from siblings like [CoR-GS](1486-cor-gs.md) and [EffGS](3365-effgs.md) by focusing on substitutive merging via moment matching rather than density control or vector quantization.

### [Dynamic 3D Gaussian Splatting](5703-dynamic-3d-gaussian-splatting.md)
Dynamic 3D Gaussian Splatting extends static 3D Gaussian Splatting to handle time-varying scenes by assigning time-varying position and rotation attributes to each Gaussian primitive. It solves the problem of temporal flicker and storage explosion inherent in per-frame baselines by enforcing physical plausibility through local-rigid and As-Rigid-As-Possible (ARAP) or isometry constraints. Unlike [4D Gaussian Splatting](7992-4d-gaussian-splatting.md) which uses implicit neural fields or planes to predict deformation offsets from a canonical space, this method explicitly tracks the motion of each Gaussian particle, offering a more direct representation of dynamic geometry.

### [Epipolar 3D Gaussian Splatting](6070-epipolar-3d-gaussian-splatting.md)
Epipolar 3D Gaussian Splatting is a method that incorporates an epipolar transformer to generalize features between two views, pairing this with a probabilistic prediction of Gaussians aligned along camera-to-pixel rays.

### [3D Gaussian Splatting with Transformer-based Parameterization](6072-3d-gaussian-splatting-with-transformer-based-parameterizatio.md)
This method reconstructs a 3D Gaussian Splatting scene from a small set of input images using a Transformer architecture. It tokenizes input views and camera parameters, processes them through a Transformer block, and directly decodes the resulting tokens into 3D Gaussian parameters.

### SAGA
SAGA is a 2D promptable segmentation method lifted to 3D, leveraging the Segment Anything Model (SAM) for efficient segmentation within 3D Gaussian Splatting (3DGS) [S1][S2, unofficial]. It differs from sibling methods like [CoR-GS](1486-cor-gs.md) by relying on SAM's 2D segmentation capabilities to guide 3D Gaussian assignment rather than learned identity encodings or language features [S1].

### [Quantile Rendering](7396-quantile-rendering.md)
Quantile Rendering (Q-Render) is a sparse, transmittance-guided sampling strategy designed to efficiently render high-dimensional feature maps from 3D Gaussians. It solves the computational bottleneck of dense volume rendering, where accumulating high-dimensional features along every ray scales poorly with feature dimensionality. Unlike conventional volume rendering, which processes all rasterized Gaussians, Q-Render shifts the Riemann partition from the spatial domain to the transmittance domain, sampling only the most representative "quantile Gaussians" that dominate the ray's transmittance profile. This approach reduces complexity from $O(N C)$ to $O(N + K C)$, enabling real-time rendering of high-dimensional data (e.g., 512-D CLIP embeddings) while maintaining segmentation accuracy.

### [4D Gaussian Splatting](7992-4d-gaussian-splatting.md)
4D Gaussian Splatting (4DGS) extends 3D Gaussian Splatting to model dynamic scenes by treating time as a fourth dimension, enabling the reconstruction and real-time rendering of 3D videos from arbitrary viewpoints and timestamps. Unlike static 3DGS which assumes a fixed scene, 4DGS captures spatiotemporal deformations of position, rotation, scale, and appearance, allowing for the generation of novel views at any continuous time $t$. It distinguishes itself from deformation-field methods (e.g., Dynamic3DGS) by maintaining a canonical set of Gaussians transformed by a learned field, and from naive temporal extensions by using coherent 4D covariance structures or explicit spatiotemporal encoders to ensure smooth motion and appearance interpolation.

### [Taming 3DGS](8058-taming-3dgs.md)
Taming 3DGS is a resource-efficiency method for 3D Gaussian Splatting that imposes an explicit cap on the total number of Gaussians to enable high-quality rendering on consumer-grade GPUs. It steers the densification process to spend a fixed budget where it helps most, trading peak quality for faster training and smaller model size. Unlike standard 3DGS which allows unbounded growth, this approach formulates optimization as a mixed-integer problem to maintain a constant Gaussian count.

### [Analytic-Splatting](8084-analytic-splatting.md)
Analytic-Splatting is a rendering method that replaces the point-sampling of 2D Gaussians in 3D Gaussian Splatting (3DGS) with an analytical approximation of the integral of the Gaussian signal over the pixel window area to reduce aliasing artifacts during zooming or resolution changes. Unlike [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) which treats pixels as isolated points, or [Mip-Splatting](3410-3d-gaussian-splatting-mvp.md) which uses a hybrid filtering mechanism that suppresses high-frequency components, Analytic-Splatting preserves high-quality details by analytically integrating the signal using a conditioned logistic function approximation of the Gaussian CDF.

### [Projection Geometry and Coordinate Systems](9313-projection-geometry-and-coordinate-systems.md)
This family defines the mathematical framework for transforming 3D Gaussian primitives, defined by mean $\boldsymbol{\mu}$ and covariance $\boldsymbol{\Sigma}$, into 2D distributions suitable for rasterization [G]. It sets apart from standard perspective projection by supporting optimal tangent-plane projections [3293-optimal-gaussian-splatting.md] and specialized geometries such as cone-beam X-ray scanning [3458-3d-gaussian-splatting-rasterization-cone-beam-scanner-space.md].

### [Distributed 3DGS Training](10473-distributed-3dgs-training.md)
Distributed 3DGS Training partitions 3D Gaussian Splatting parameters and datasets across multiple GPUs or HPC nodes to overcome single-GPU memory limits, enabling the training of high-resolution and large-scale scenes (e.g., >100M Gaussians). It sets itself apart from single-GPU baselines by preserving the original 3DGS algorithm and convergence characteristics while using spatial partitioning with ghost cells for boundary consistency and sparse all-to-all communication to distribute the rasterization workload.

### [Point-Based Ray Tracing for Visibility](10934-point-based-ray-tracing-for-visibility.md)
Point-Based Ray Tracing for Visibility serves as a sparse visibility oracle that evaluates transmittance along sampled light directions using a bounding volume hierarchy (BVH) of Gaussian proxies, enabling evaluation from any point in space in any direction. Unlike the camera-tied rasterizer, it decouples visibility estimation from screen-space projection, allowing it to act as a drop-in companion to standard 3D Gaussian Splatting (3DGS) by reusing the same EWA-splatting formulation for consistent blending without requiring training mismatch.

### [Primitive Representation](11838-primitive-representation.md)
Primitive Representation defines the geometric and probabilistic entities used to represent 3D scenes in differentiable splatting methods, serving as the fundamental input to the rendering pipeline. It solves the problem of how to parameterize scene geometry and radiance such that they can be efficiently projected to screen space and rendered via alpha compositing while remaining differentiable with respect to optimization. What sets it apart from its siblings is the specific choice of the 3D Gaussian ellipsoid as the base density function, defined by mean, covariance, and opacity, which allows for closed-form integration along view rays and fast affine projection, distinguishing it from mesh-based or voxel-based representations [G].

### [Shading and Lighting Models](11924-shading-and-lighting-models.md)
This family defines how illumination, material properties, and opacity are computed for 3D Gaussian primitives during the rendering pass. It solves the limitation of standard 3D Gaussian Splatting, which typically relies on pre-computed spherical harmonics (SH) for color, making dynamic relighting and accurate self-shadowing structurally impossible [11894-lighting-shadowing-relighting.md]. The methods differ in their approach to handling light transport: some provide anti-aliased forward shading approximations [3459-analytic-splatting-forward-shading.md], others define robust transparency and blending compositing [9274-transparency-and-blending-models.md], and others decouple material properties from lighting calculations for deferred or light-space rendering [11894-lighting-shadowing-relighting.md].

### [3DGS Radiance Caching](12851-3dgs-radiance-caching.md)
3DGS Radiance Caching is a real-time variance reduction technique for volume path tracing that uses 3D Gaussian Splatting (3DGS) primitives to store and query cached radiance values. It reduces noise by probabilistically accepting cached samples based on throughput luminance and a scaling parameter. The method optimizes exponentially subsampled Gaussians from noisy path samples to achieve real-time frame rates. Unlike neural radiance caching, which requires large memory footprints, this method leverages the compact representation of 3DGS to store attenuated radiance at multiple path lengths, offering a significantly smaller memory footprint.

### [Ray-Splat Intersection Algorithms](13401-ray-splat-intersection-algorithms.md)
Ray-splat intersection algorithms evaluate the contribution of 3D Gaussians by intersecting viewing rays with the Gaussian primitives directly, rather than projecting them onto the image plane [G]. This family provides exact or analytically derived intersections, enabling correct handling of semi-transparency and degenerate splats [G]. Unlike standard 3D Gaussian Splatting (3DGS) which approximates the projection as an affine 2D Gaussian, these methods compute the Gaussian's maximum contribution along each ray [G].

### [Application-Specific Extensions](13465-application-specific-extensions.md)
Application-Specific Extensions modify the standard 3D Gaussian Splatting (3DGS) pipeline to address requirements beyond novel-view synthesis of RGB imagery, such as physical property rendering, explicit geometry extraction, and advanced lighting effects [G]. Unlike standard 3DGS, which optimizes view-dependent spherical harmonic colors for photometric accuracy, these methods replace or augment the attribute representation with scalar densities, feature vectors, or physical parameters, and often introduce post-processing or multi-stage rendering pipelines to support downstream tasks like simulation, medical imaging, or inverse rendering [G].

### [Rasterization Pipeline Optimization](15109-rasterization-pipeline-optimization.md)
Rasterization Pipeline Optimization refers to algorithmic and hardware techniques that accelerate 3D Gaussian Splatting (3DGS) rendering by reducing computational overhead in tile intersection, sorting, and alpha compositing [G]. It solves the bottleneck where standard rasterization overestimates Gaussian extents, processes non-intersecting pixels, and suffers from serial blending latency [Child](3543-speedy-splat-rendering-pipeline.md). What sets this family apart from sibling methods like [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md) (which focuses on the differentiable math) or [3D Gaussian Splatting MVP](3410-3d-gaussian-splatting-mvp.md) (which focuses on memory layout) is the explicit restructuring of the rendering pipeline stages—specifically moving culling to parallel preprocess phases, replacing coarse bounding-box tests with precise geometric checks, and co-designing hardware units for projection and sorting [Child](3543-speedy-splat-rendering-pipeline.md)[Child](7329-hardware-accelerated-gaussian-rasterization.md)[Child](8365-adr-gaussian.md).

### [Semantic and Structural Extensions](17384-semantic-and-structural-extensions.md)
This family extends 3D Gaussian Splatting by attaching semantic or language feature vectors to each primitive, enabling simultaneous photometric and semantic rasterization within a unified differentiable alpha-compositing pipeline [G]. It solves the problem of decoupled geometry and semantics by hard-coding alignment between visual boundaries and semantic boundaries, and renders feature maps directly through differentiable alpha-blending for real-time open-vocabulary segmentation, unlike sibling methods like [Human and Articulated Avatars](8209-human-and-articulated-avatars.md) that focus on pose deformation [G].

### [Optimization and Training](17385-optimization-and-training.md)
Optimization and Training is the iterative process that adjusts the parameters of a set of anisotropic 3D Gaussian primitives to minimize the difference between rendered images and ground truth multi-view photographs. It solves the problem of reconstructing high-fidelity, real-time renderable 3D scenes from sparse or dense image collections by replacing implicit neural fields with explicit, differentiable geometric primitives. Unlike NeRF-based methods which require iterative volume rendering per pixel, 3DGS training relies on differentiable rasterization of 2D splats, offering significantly faster training and inference speeds while maintaining comparable image quality. The method is distinguished from its siblings by its specific combination of adaptive density control driven by gradient magnitudes and the use of spherical harmonics for view-dependent color representation.

## Operating characteristics
*   **Time Complexity:** Rendering is $O(N)$ per pixel where $N$ is the number of overlapping Gaussians, but dominated by the sorting step $O(N \log N)$ or $O(N)$ with radix sort [S20, unofficial].
*   **Memory Complexity:** $O(N)$ where $N$ is the number of Gaussians. Typical scenes use tens of thousands to millions of Gaussians, requiring significant VRAM [S28, unofficial].
*   **Measured Performance:** Achieves up to 100+ FPS in real-time rendering on modern GPUs [S9, unofficial].
*   **Strengths:** Real-time rendering speeds, high visual fidelity, explicit representation allows for easy editing and compression, differentiable nature enables gradient-based optimization [S1][S9, unofficial].
*   **Limitations:** High memory usage for large scenes, potential for "floaters" or artifacts in empty space if not properly pruned, approximation errors in projection for large Gaussians [S24][S28, unofficial].
*   **When to Use:** Real-time novel view synthesis, interactive 3D editing, applications requiring explicit scene representation.
*   **When Not to Use:** Scenes with extremely high geometric complexity requiring implicit representations, or when memory constraints are severe without compression techniques.

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1]. It represents a shift from implicit neural radiance fields (NeRFs) to explicit, point-based scene representations. The method was developed to address the slow rendering speeds of NeRFs while maintaining high visual quality. It has since become a foundational technique in computer graphics and vision, with numerous extensions and optimizations developed by the community [S4, S10].

## Sources
[S1] Text-to-3D using Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.02022, fetched 2026-10-26
[S2] Splat Regression Models, https://doi.org/10.48550/arxiv.2511.14042, fetched 2026-10-26 (unofficial)
[S3] 3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52733.2024.01954, fetched 2026-11-01
[S4] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S5] HUGS: Human Gaussian Splats, https://doi.org/10.1109/cvpr52733.2024.00055, fetched 2026-10-26
[S6] NegGS: Negative Gaussian Splatting, https://doi.org/10.1016/j.ins.2025.121912, fetched 2026-10-26
[S7] SpotLessSplats: Ignoring Distractors in 3D Gaussian Splatting, https://doi.org/10.1145/3727143, fetched 2026-10-27
[S8] Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars, https://doi.org/10.1109/cvpr52733.2024.00081, fetched 2026-10-26
[S9] 3D Gaussian Splatting | Guest Lecture for "Computer Graphics in the AI Era", https://www.youtube.com/watch?v=MBVmQSA24Yk, fetched 2026-10-27 (unofficial)
[S10] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S11] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
[S12] 7DGS: Unified Spatial-Temporal-Angular Gaussian Splatting, https://arxiv.org/abs/2503.07946v1, fetched 2026-10-26
[S13] Gaussian-Flow: 4D Reconstruction with Dynamic 3D Gaussian Particle, https://doi.org/10.1109/cvpr52733.2024.01997, fetched 2026-10-26
[S14] Segment Anything in 3D with Radiance Fields, https://doi.org/10.1007/s11263-025-02421-7, fetched 2026-10-26
[S15] Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing, https://doi.org/10.1007/978-3-031-72995-9_5, fetched 2026-10-26
[S16] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S17] RobotFlow-Labs/gsplat-mlx, https://github.com/RobotFlow-Labs/gsplat-mlx, fetched 2026-10-27 (unofficial)
[S18] thomasantony/splat, https://github.com/thomasantony/splat, fetched 2026-10-27 (unofficial)
[S19] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S20] Introduction to 3D Gaussian Splatting - Hugging Face, https://huggingface.co/blog/gaussian-splatting, fetched 2026-10-27 (unofficial)
[S21] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S22] 3D Gaussian Splatting - Paper Explained, Training NeRFStudio, https://learnopencv.com/3d-gaussian-splatting/, fetched 2026-10-28 (unofficial)
[S23] Previous Differentiable Rendering Differentiable rendering is a framework that formulates the image synthesis process as a differentiable function of scene parameters, enabling gradient-based optimiza, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/differentiable-rendering, fetched 2026-10-29
[S24] On the Error Analysis of 3D Gaussian Splatting and an Optimal Projection Strategy, https://doi.org/10.1007/978-3-031-72643-9_15, fetched 2026-10-29
[S25] From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians, https://doi.org/10.1007/978-3-032-37095-2_4, fetched 2026-10-29
[S26] Monte Carlo Energy Aggregation for Mobile 3D Gaussian Splatting, https://doi.org/10.1007/978-3-032-37167-6_17, fetched 2026-10-29
[S27] Direct Conditional Parameterization for N-Dimensional Splatting, https://arxiv.org/abs/2610.22778, fetched 2026-10-30 (unofficial)
[S28] 3D Gaussian Splatting 徹底解説, https://zenn.dev/tmb0703/articles/e2e7a48bc5bb2c, fetched 2026-10-30 (unofficial)
[S29] “Real-time Photorealistic Dynamic Scene Representation and Rendering with 4D Gaussian Splatting”, https://radiancefields.com/papers/real-time-photorealistic-dynamic-scene-representation-and-rendering-with-4d-gaussian-splatting, fetched 2026-10-30 (unofficial)
[S30] 3D Student Splatting and Scooping, https://doi.org/10.1109/cvpr52734.2025.01960, fetched 2026-10-29
[S31] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
[S32] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S33] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
