# 3D Gaussian Splatting MVP

Also called: 3DGS MVP, Adaptive Surface Splatting Using Elliptical Gaussians, Differentiable 3D Gaussian Splatting, pure PyTorch 3DGS

## Overview
3D Gaussian Splatting MVP is a self-contained, pure-PyTorch implementation of the core 3D Gaussian Splatting algorithm [S1, unofficial]. It renders 3D Gaussians onto screen space and rasterizes them using alpha blending to produce smooth, hole-free images from arbitrary viewpoints [S2]. Unlike production-grade implementations that rely on custom CUDA kernels and tile-based optimization, this method uses standard Python loops and PyTorch operations, serving as a teaching reference for the underlying mathematics [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ 3D Gaussians defined by their parameters, and a camera configuration (position, orientation, intrinsics) [S1, unofficial].
*   **Outputs:** A rendered RGB image of resolution $H \times W$.

**Data Structures:**
Each Gaussian $k$ is parameterized by 11 values [S2]:
1.  **Mean ($p_k$):** 3D position $(x, y, z)$ in world space [S1, unofficial].
2.  **Scale ($s_k$):** 3D scale factors $(\sigma_x, \sigma_y, \sigma_z)$ stored in log-space [S1, unofficial].
3.  **Rotation ($q_k$):** Unit quaternion $(q_w, q_x, q_y, q_z)$ [S1, unofficial].
4.  **Opacity ($o_k$):** Scalar opacity value [S1, unofficial].
5.  **Color ($c_k$):** RGB color vector [S1, unofficial].

The covariance matrix $\Sigma_k$ is constructed from scale and rotation to ensure it is symmetric positive semi-definite (PSD) [S1, unofficial]:
$$ \Sigma_k = R S S^T R^T $$
where $R$ is the rotation matrix derived from the unit quaternion $q_k$, and $S$ is the diagonal scale matrix constructed from $s_k$ [S1, unofficial].

**Algorithm Steps:**

1.  **Camera Model Setup:**
    Initialize a pinhole camera model using a `look_at` function with OpenCV/COLMAP conventions [S1, unofficial]. Define the viewing transformation $W$ using camera rotation $T$ and translation $t$:
    $$ W = \begin{bmatrix} T & t \\ 0 & 1 \end{bmatrix} $$
    [S2]

2.  **World-to-Camera Transformation:**
    Transform the Gaussian mean $p_k$ from world space to camera space [S1, unofficial].

3.  **Covariance Transformation:**
    Transform the 3D covariance matrix $\Sigma_k$ into the camera frame using the upper-left $3 \times 3$ submatrix of $W$ [S1, unofficial].

4.  **Screen-Space Projection:**
    Project the 3D covariance $\Sigma_k$ onto the 2D screen space using the EWA (Elliptical Weighted Average) / Zwicker-style projection Jacobian $J$ [S1, unofficial]:
    $$ \Sigma_{2d} = J W \Sigma W^T J^T $$
    [S1, unofficial]
    The Jacobian $J$ is defined as:
    $$ J = \begin{bmatrix} f_x/z & 0 & -f_x x/z^2 \\ 0 & f_y/z & -f_y y/z^2 \end{bmatrix} $$
    where $f_x, f_y$ are focal lengths, and $x, y, z$ are the camera-space coordinates of the projected point [S2].
    A small isotropic dilation/blur is added to $\Sigma_{2d}$ for numerical stability [S1, unofficial].

5.  **Splat Boundary Determination:**
    Determine the bounding box for each splat by setting a threshold of three times the standard deviation of the Gaussian [S2].

6.  **Depth Sorting:**
    Sort the set of splats $U$ covering the image by depth (the $z$ coordinate in camera space) [S2]. Note: The implementation uses `argsort`, which is non-differentiable across order changes; gradients flow through the values given the fixed ordering [S1, unofficial].

7.  **Per-Pixel Rasterization:**
    For each pixel at screen-space coordinate $x$, identify the set of splats $U = \{ \langle G(p_k + \delta_k, \Sigma_k), o_k, c_k \rangle \mid k = 1, \dots, K \}$ that cover the pixel [S2].
    
    Calculate the opacity $\alpha_k$ of the $k$-th splat by evaluating the Gaussian density at the pixel, weighted by the estimated opacity $o_k$ [S2]:
    $$ \alpha_k = o_k \cdot e^{-\frac{1}{2} d_k^T \Sigma_{k(s)}^{-1} d_k} $$
    where $\Sigma_{k(s)}$ is the screen-space covariance matrix and $d_k$ is the distance between the pixel point and the Gaussian center in screen space [S2].

8.  **Alpha Compositing:**
    Perform per-pixel front-to-back alpha compositing using the volume-rendering equation [S1, unofficial]. The rendered color $C$ at pixel $x$ is:
    $$ C = \sum_{k=1}^{K} T_k \alpha_k c_k $$
    where $T_k = \prod_{j=1}^{k-1} (1 - \alpha_j)$ is the accumulated transmittance [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def render_gaussians_mvp(gaussians, camera, image_h, image_w):
    """
    Render 3D Gaussians using pure PyTorch.
    
    Args:
        gaussians: Dict containing:
            - means: (N, 3) World space positions
            - scales: (N, 3) Log-space scales
            - quaternions: (N, 4) Unit quaternions (w, x, y, z)
            - opacities: (N, 1) Scalar opacities
            - colors: (N, 3) RGB colors
        camera: Dict containing:
            - R_cam: (3, 3) Camera rotation matrix (world to camera)
            - t_cam: (3,) Camera translation vector (world to camera)
            - fx: float Focal length x
            - fy: float Focal length y
        image_h: int Height of output image
        image_w: int Width of output image
        
    Returns:
        rendered_image: (image_h, image_w, 3) Rendered RGB image
    """
    N = gaussians['means'].shape[0]
    
    # 1. Transform means to camera space
    means_world = gaussians['means']  # (N, 3)
    means_cam = means_world @ camera['R_cam'].T + camera['t_cam']  # (N, 3)
    
    # 2. Construct 3D Covariance Matrices
    scales = torch.exp(gaussians['scales'])  # (N, 3)
    S = torch.diag_embed(scales)  # (N, 3, 3)
    
    quats = gaussians['quaternions']  # (N, 4)
    qw, qx, qy, qz = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    R = torch.stack([
        1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy),
        2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx),
        2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)
    ], dim=1).reshape(N, 3, 3)
    
    Sigma_3d = R @ S @ S.transpose(1, 2) @ R.transpose(1, 2)  # (N, 3, 3)
    
    # 3. Transform Covariance to Camera Space
    Sigma_cam = camera['R_cam'] @ Sigma_3d @ camera['R_cam'].transpose(1, 2)  # (N, 3, 3)
    
    # 4. Project to Screen Space
    x_cam, y_cam, z_cam = means_cam[:, 0], means_cam[:, 1], means_cam[:, 2]
    eps = 1e-6
    z_cam_safe = torch.clamp(z_cam, min=eps)
    
    J = torch.zeros(N, 2, 3)
    J[:, 0, 0] = camera['fx'] / z_cam_safe
    J[:, 0, 2] = -camera['fx'] * x_cam / (z_cam_safe**2)
    J[:, 1, 1] = camera['fy'] / z_cam_safe
    J[:, 1, 2] = -camera['fy'] * y_cam / (z_cam_safe**2)
    
    Sigma_2d = J @ Sigma_cam @ J.transpose(1, 2)  # (N, 2, 2)
    
    # Add small isotropic dilation for stability
    Sigma_2d[:, 0, 0] += 0.3
    Sigma_2d[:, 1, 1] += 0.3
    
    # 5. Determine Splat Boundaries
    eigenvalues = torch.linalg.eigvalsh(Sigma_2d)  # (N, 2)
    std_devs = torch.sqrt(eigenvalues)  # (N, 2)
    bounds = 3.0 * std_devs  # (N, 2)
    
    # 6. Sort Gaussians by depth (front-to-back)
    sorted_indices = torch.argsort(z_cam, descending=True)
    
    sorted_means_cam = means_cam[sorted_indices]
    sorted_Sigma_2d = Sigma_2d[sorted_indices]
    sorted_opacities = gaussians['opacities'][sorted_indices]
    sorted_colors = gaussians['colors'][sorted_indices]
    sorted_bounds = bounds[sorted_indices]
    
    # Initialize output buffers
    rendered_image = torch.zeros((image_h, image_w, 3), dtype=torch.float32)
    transmittance = torch.ones((image_h, image_w), dtype=torch.float32)
    
    # 7. Rasterize (Python loop over Gaussians for readability)
    for k in range(N):
        mean = sorted_means_cam[k]
        sigma_2d = sorted_Sigma_2d[k]
        opacity = sorted_opacities[k]
        color = sorted_colors[k]
        bound = sorted_bounds[k]
        
        # Project mean to screen space (pixels)
        x_screen = mean[0] * camera['fx'] / mean[2]
        y_screen = mean[1] * camera['fy'] / mean[2]
        
        # Bounding box in pixel coordinates
        min_x = int(max(0, x_screen - bound[0]))
        max_x = int(min(image_w, x_screen + bound[0]))
        min_y = int(max(0, y_screen - bound[1]))
        max_y = int(min(image_h, y_screen + bound[1]))
        
        if min_x >= max_x or min_y >= max_y:
            continue
            
        # Iterate over pixels in bounding box
        for py in range(min_y, max_y):
            for px in range(min_x, max_x):
                dx = px - x_screen
                dy = py - y_screen
                d = torch.tensor([dx, dy], dtype=torch.float32)
                
                # Compute opacity
                inv_sigma = torch.linalg.inv(sigma_2d)
                exponent = -0.5 * (d @ inv_sigma @ d)
                alpha = opacity * torch.exp(exponent)
                alpha = torch.clamp(alpha, 0.0, 1.0)
                
                # Composite
                t = transmittance[py, px]
                if t > 1e-6:
                    rendered_image[py, px] += alpha * t * color
                    transmittance[py, px] *= (1.0 - alpha)
                    
    return rendered_image
```

**Parameters:**
*   **Camera Model:** Pinhole camera with `look_at` function using OpenCV/COLMAP convention [S1, unofficial].
*   **Threshold:** 3 times the standard deviation for splat boundaries [S2].
*   **Stability:** Small isotropic dilation added to screen-space covariance [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Depth Sort:** The implementation uses `argsort` for depth sorting, which is non-differentiable across order changes. Gradients flow through the values given the ordering, which is accepted for the fit-from-scratch demo [S1, unofficial].
*   **Performance:** The rasterizer uses a Python loop over Gaussians rather than vectorizing over all $(H, W, N)$ at once for readability [S1, unofficial].
*   **Exclusions:** This MVP implementation intentionally skips tile-based CUDA rasterizer, spherical-harmonics view-dependent color, adaptive density control, real captures, and SSIM losses [S1, unofficial].

## Subtopics

### [Relightable 3DGS](7851-relightable-3dgs.md)
Relightable 3DGS extends standard 3D Gaussian Splatting to handle complex appearances such as reflections, transparency, and glossy materials, which standard rasterization approximates poorly. It embeds physically-based material properties into each Gaussian for deferred shading, decomposing outgoing radiance into a BRDF integration that respects material parameters. This approach enables relighting the entire scene under novel illumination conditions while preserving real-time performance during view synthesis.

### [HiFi4G](8045-hifi4g.md)
HiFi4G is a 3D Gaussian Splatting method that combines 3DGS with a dual-graph mechanism for non-rigid tracking to achieve high-fidelity rendering. It successfully preserves spatial-temporal consistency in a more compact manner than standard 3DGS.

### [PRoGS](8773-progs.md)
PRoGS is a post-training technique for 3D Gaussian Splatting that approximates each Gaussian's contribution to the final scene to construct a prioritization order, enabling progressive rendering or streaming by dynamically selecting splats to display or transmit. Unlike existing web-viewers that require full scene retrieval before rendering, PRoGS loads a representative subset early, significantly reducing time-to-first-paint while maintaining perceptual quality. It is designed for on-device rendering applications constrained by memory and streaming applications requiring minimal bandwidth.

### [3D Gaussian Splatting Rendering Pipeline (RViz Plugin)](10297-3d-gaussian-splatting-rendering-pipeline-rviz-plugin.md)
This article describes the OpenGL-based rendering pipeline for visualizing 3D Gaussian Splatting data within the ROS RViz environment. It solves the problem of efficiently rendering millions of 2D-projected Gaussian splats as a single instanced draw call while handling depth sorting and view-dependent shading. It differs from pure software implementations by leveraging GPU-based sorting and texture buffer objects (TBOs) for data storage, and from other RViz plugins by supporting both exact back-to-front sorting and Order-Independent Transparency (WBOIT) approximations.

### [CPU-based Gaussian Splatting Thumbnailer with JIT Optimization](14069-cpu-based-gaussian-splatting-thumbnailer-with-jit-optimizati.md)
This method provides a lightweight, CPU-only pipeline for generating rapid visual thumbnails from 3D Gaussian Splatting datasets, prioritizing responsiveness and portability over high-fidelity rendering. It distinguishes itself from standard GPU-accelerated splatting by omitting rotation parameters, approximating Gaussians as spheres, and leveraging Python's Numba JIT compiler to achieve near-real-time performance on constrained hardware.

### [OmniGS](15409-omnigs.md)
OmniGS is a method for fast radiance field reconstruction and real-time omnidirectional novel view synthesis using calibrated monocular 360-degree images and sparse SfM point clouds. It replaces the standard perspective camera model with an omnidirectional equirectangular projection model, allowing 3D Gaussians to be splatted directly onto the equirectangular screen space. Unlike sibling methods such as 360-GS, which rely on tangent-plane approximations and two-stage projection, OmniGS uses direct screen-space splatting without requiring scene assumptions or deep networks.

### [TR-Gaussians](17588-tr-gaussians.md)
TR-Gaussians is a 3D Gaussian Splatting-based representation designed for the high-fidelity, real-time rendering of planar transmission and reflection effects, such as those found in indoor glass panes. Unlike vanilla 3D Gaussian Splatting, which overfits training images by mixing transmission and reflection into low-opacity artifacts, TR-Gaussians explicitly decomposes the scene into real geometry (transmission) and virtual geometry (reflection) using a learnable reflection plane. This separation prevents the entanglement of real scene geometry with virtual reflections, ensuring that reflections remain coherent and artifact-free in novel views where the real scene is occluded or unobserved.

### [DOF-GS](18284-dof-gs.md)
DOF-GS is a 3D Gaussian Splatting framework that incorporates a finite-aperture camera model to explicitly model and render depth-of-field (DOF) effects, enabling post-capture control of aperture and focal distance. Unlike previous NeRF-based techniques that simulate defocus via expensive per-ray blur kernels or recent 3DGS methods that use black-box neural networks for shape offsets, DOF-GS blurs individual Gaussians based on learnable Circle-of-Confusion (CoC) cues before compositing, allowing efficient, differentiable, and intuitive DOF adjustment.

### [Temporal Gaussian Splatting](18651-temporal-gaussian-splatting.md)
Temporal Gaussian Splatting (TemporalGS) is a training-free, plug-and-play acceleration method for 3D Gaussian Splatting (3DGS) that leverages temporal priors from previous frames to reduce computational redundancy in Gaussian preprocessing, sorting, and rasterization. It solves the challenge of high FPS and low latency rendering by culling unnecessary Gaussians and approximating static regions via warped buffers, achieving up to 1.48× acceleration over vanilla 3DGS while maintaining competitive quality. Unlike sibling methods that may require post-training compression or hardware-specific optimizations, TemporalGS operates as a software rasterization plugin that interleaves dynamic culling and selective rendering intervals.

### [Geometry and Representation Adaptation](21351-geometry-and-representation-adaptation.md)
This family of methods adapts the volumetric 3D Gaussian Splatting representation to better handle geometric constraints, sparse inputs, or surface-oriented rendering tasks [G]. While standard 3DGS relies on dense multi-view photometric consistency to implicitly define geometry, these variants introduce explicit geometric supervision, surface parameterizations, or thickness regularization to resolve ambiguities inherent in sparse or deformable scenarios [G]. They differ from standard 3DGS by decoupling or constraining the spatial distribution of Gaussians to align with known geometric priors (meshes, depth maps, or height fields) rather than relying solely on appearance optimization [G].

### [3DGS Implementation on Gaian](24133-3dgs-implementation-on-gaian.md)
This method implements the 3D Gaussian Splatting (3DGS) algorithm [40] using Gaian’s programming abstractions for point-based differentiable rendering (PBDR). It solves the problem of efficiently training large-scale 3D Gaussian representations across multiple GPUs by combining data parallelism (partitioning the point cloud) with image parallelism (partitioning the rendering views). It sets itself apart from single-GPU implementations by explicitly handling distributed communication patterns for culling results and splat states, and from other Gaian examples by focusing on the standard anisotropic 3D Gaussian representation rather than variants like 3D Convex Splatting or 4D Gaussian Splatting.

### 3D Gaussian Splatting with Vector Clustering and Entropy Encoding
A method that utilizes vector clustering to encode color and geometric attributes into two codebooks, using a sensitivity-aware KMeans method [S3]. For disk data storage, SASCGS utilizes the entropy encoding method DEFLATE, which combines the LZ77 algorithm and Huffman coding, to compress the data [S3]. On the MipNeRF360 dataset, SASCGS achieves SSIM 0.801, PSNR 26.98, LPIPS 0.238, and a size of 28.80 MB [S3].

### Vol3DGS
Enforces that alpha blending exactly satisfies the front-to-back absorption-emission model by deriving discrete compositing as an unbiased Monte Carlo estimator of the continuous integral [S4, unofficial]. Introduces a continuous density field along the ray to resolve artifacts in scenes with semi-transparent objects [S4, unofficial]. Volumetric alpha computation: $\alpha_i = 1 - \exp(-\int G_i(x) dx)$, accumulating density along the ray in accordance with volume rendering equation [S4, unofficial].

### Modified Alpha-Blending
A modified alpha-blending function designed to perform image rendering over re-sketched Gaussian lines and Gaussian triangles [S5, unofficial]. Render the re-sketched primitives using the modified alpha-blending function in a similar manner as original Gaussian ellipses [S5, unofficial].

### Depth Generation via Linear Interpolation
A method to compute accurate depth $\hat{D}$ for a pixel by treating it as a linear interpolation of distances from 3D Gaussians to the image plane, avoiding the floating problem and disc aliasing associated with peak selection in forward mapping splatting [S6]. For each pixel, render the view using 3D Gaussians to obtain $T_i$, $\alpha_i$, $d_i$, and $n_i$ for all contributing Gaussians $i$ [S6]. Formula: $\hat{D} = \sum_{i=1}^{N} \hat{w}_i d_i$, where $\hat{w}_i = \frac{T_i \alpha_i}{\sum_{i=1}^{N} T_i \alpha_i}$, $d_i$ is the distance from the i-th Gaussian to the image plane, $T_i$ is accumulated transmittance, and $\alpha_i$ is opacity [S6].

## Operating characteristics
*   **Time Complexity:** The MVP implementation uses a Python loop over Gaussians and pixels, resulting in $O(N \cdot H \cdot W)$ complexity in the worst case (where $N$ is number of Gaussians, $H, W$ are image dimensions), though bounding box culling reduces this [S1, unofficial]. Performance: End-to-end run takes ~30 seconds on CPU for a 64x64 image [S1, unofficial].
*   **Memory Complexity:** Stores $N$ Gaussians with 11 parameters each. No tile-based buffers or CUDA textures [S1, unofficial].
*   **Strengths:** Pure PyTorch implementation allows for easy debugging, modification, and integration into standard deep learning pipelines without custom CUDA extensions [S1, unofficial].
*   **Limitations:** Significantly slower than production implementations due to lack of GPU acceleration (CUDA kernels, tile-based rasterization) [S1, unofficial].
*   **When to use:** Teaching, debugging, or small-scale experiments where ease of implementation outweighs rendering speed [S1, unofficial].
*   **When not to use:** Real-time applications, large-scale scenes, or production rendering [S1, unofficial].

## Background
3D Gaussian Splatting MVP is based on the core algorithm introduced by Kerbl et al. in SIGGRAPH 2023 [S1, unofficial]. The MVP implementation was created as a self-contained Jupyter notebook to serve as a teaching reference, implementing the algorithm in pure PyTorch without custom CUDA kernels [S1, unofficial]. It was developed as part of the `diffuse-experiment` repository [S1, unofficial].

## Sources
[S1] Add 3D Gaussian Splatting MVP notebook, https://github.com/fangyuan-ksgk/diffuse-experiment/pull/3, fetched 2026-10-26 (unofficial)
[S2] Low Latency Point Cloud Rendering with Learned Splatting, https://doi.org/10.1109/cvprw63382.2024.00584, fetched 2026-10-26
[S3] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S4] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S5] A Mixed-Primitive-based Gaussian Splatting Method for Surface Reconstruction, https://core.ac.uk/works/308836756, fetched 2026-10-30 (unofficial)
[S6] GS-IR: 3D Gaussian Splatting for Inverse Rendering, https://doi.org/10.1109/cvpr52733.2024.02045, fetched 2026-10-26
