# SuGaR / Gaussian Frosting

Also called: SuGaR (Surface-Aligned Gaussian Splatting), SuGaR Optimization Pipeline, Surface-Aligned Gaussian Splatting, Surface-Aligned Gaussian Splatting training

## Overview
SuGaR is a multi-stage optimization process that aligns 3D Gaussians to a scene surface, extracts a base mesh via Poisson reconstruction, and optionally refines the result by binding new Gaussians to the mesh triangles [S1]. It solves the problem of extracting high-quality, editable triangle meshes from 3D Gaussian Splatting (3DGS) representations while maintaining high-fidelity rendering [S1][S2, unofficial]. Unlike pure rendering models, SuGaR produces an explicit mesh geometry that can be edited, while outperforming previous mesh-based methods in both reconstruction speed and visual quality [S1].

## How it works
SuGaR operates in three distinct phases: initial unconstrained optimization, surface alignment and mesh extraction, and optional joint refinement with bound Gaussians [S1].

### Inputs and Outputs
*   **Inputs:** A set of input images and their corresponding camera poses; an initial 3D Gaussian Splatting scene initialized from a Structure-from-Motion (SfM) point cloud [S1].
*   **Outputs:** A reconstructed triangle mesh $\mathcal{M}$ and a set of Gaussians (either the aligned set for rendering or a new set bound to the mesh) [S1].

### Data Structures
The method relies on the standard 3DGS Gaussian representation and the extracted mesh structure [S1]:
*   **Gaussian $g$:** Defined by mean $\mu_g$, covariance $\Sigma_g$ (parameterized by scale $s_g$ and rotation quaternion $q_g$), opacity $\alpha_g$, and spherical harmonics coefficients for color [S1].
*   **Density Function $d(p)$:** A scalar field computed as the sum of weighted Gaussian densities [S1]:
    $$
    d(p) = \sum_{g} \alpha_g \exp \left( -\frac{1}{2} (p - \mu_g)^T \Sigma_g^{-1} (p - \mu_g) \right)
    $$
*   **Mesh $\mathcal{M}$:** A triangle mesh extracted via Poisson reconstruction from level-set points and their normals [S1].

### Optimization Stages

**Stage 1: Unconstrained Optimization**
Optimize the initial Gaussian Splatting parameters (means, quaternions, scaling, opacity, spherical harmonics) to match input images without any surface regularization [S1]. This allows Gaussians to position themselves freely to fit the scene geometry [S1].
*   **Iterations:** 7,000 [S1].

**Stage 2: Opacity Binarization**
Apply an entropy loss on the opacities $\alpha_g$ to encourage them to become binary (0 or 1) [S1]. This helps separate surface Gaussians from background noise [S1].
*   **Iterations:** 2,000 [S1].

**Stage 3: Gaussian Culling**
Remove Gaussians with opacity values below a threshold [S1].
*   **Threshold:** 0.5 [S1].

**Stage 4: Surface Alignment and Mesh Extraction**
This stage involves regularizing the Gaussians to align with a surface, extracting the mesh, and optionally refining [S1].

1.  **Surface Alignment Regularization:**
    Introduce a normal regularization term $R_{Norm}$ to encourage the normals of the implicit surface defined by the density function to align with the normals of the closest Gaussian [S1]. Let $P$ be a set of points sampled on the surface [S1]. The loss is:
    $$
    R_{Norm} = \frac{1}{|P|} \sum_{p \in P} \left| \frac{\nabla f(p)}{\|\nabla f(p)\|_2} - n_{g^*} \right|^2
    $$
    where $n_{g^*}$ is the normal direction of the closest Gaussian $g^*$ to point $p$, and $\nabla f(p)$ is the normalized analytical gradient of the density [S1]. Note: The source uses $f(p)$ and $d(p)$ somewhat interchangeably in the context of the SDF/density gradient; the gradient is taken from the density function [S1].

2.  **Level Set Sampling:**
    To extract the mesh, sample 3D points on a level set of the density function $d(p) = \lambda$ [S1]. The level parameter $\lambda$ is typically 0.3 [S1].
    *   Sample pixels from training viewpoint depth maps [S1].
    *   For each pixel, define a line of sight $p + t_i v$, where $p$ is the 3D point from the depth map, $v$ is the viewing direction, and $t_i \in [-3\sigma_g(v), 3\sigma_g(v)]$ [S1]. Here, $\sigma_g(v)$ is the standard deviation of the Gaussian in the direction of the camera [S1].
    *   Compute densities $d_i = d(p + t_i v)$ [S1].
    *   Find an interval $[i, j]$ where $d_i < \lambda < d_j$ [S1].
    *   Linearly interpolate to find $t^*$ such that $d(p + t^* v) = \lambda$ [S1]. The point $\hat{p} = p + t^* v$ is on the level set [S1].
    *   Compute the normal at $\hat{p}$ using the normalized gradient of the density [S1].

3.  **Poisson Reconstruction:**
    Run Poisson reconstruction on the sampled level set points and their normals to generate the base mesh $\mathcal{M}$ [S1]. Mesh simplification using quadric error metrics may be applied to reduce resolution [S1].

4.  **Joint Refinement (Optional / Gaussian Frosting):**
    Bind new Gaussians to the extracted mesh triangles to refine the mesh and appearance jointly [S1, S3].
    *   **Binding:** Associate $n$ thin 3D Gaussians per triangle of the mesh [S1].
    *   **Parameterization:**
        *   Means are explicitly computed from mesh vertices using predefined barycentric coordinates [S1].
        *   Gaussians have only 2 learnable scaling factors (instead of 3) and 1 learnable 2D rotation (encoded as a complex number, instead of a quaternion) to keep them flat and aligned with the mesh triangles [S1].
        *   Opacity and spherical harmonics are optimized as in standard 3DGS [S1].
    *   **Optimization:** Jointly optimize the mesh vertices and the bound Gaussians using the Gaussian Splatting rasterizer [S1].

### Neighbor Update for Density Computation
To compute density values efficiently during optimization:
*   Sum Gaussian functions from the 16 nearest Gaussians [S1].
*   Update the nearest neighbor list every 500 iterations [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.spatial import cKDTree

def sugar_pipeline(input_images, camera_poses, initial_gaussians):
    """
    Complete SuGaR optimization pipeline.
    """
    gaussians = initial_gaussians.copy()
    
    # Stage 1: Unconstrained Optimization (7,000 iterations)
    for _ in range(7000):
        gaussians = optimize_step(gaussians, input_images, camera_poses, regularization_loss=None)
        
    # Stage 2: Opacity Binarization (2,000 iterations)
    for _ in range(2000):
        gaussians = optimize_step(gaussians, input_images, camera_poses, 
                                  regularization_loss=entropy_loss_on_opacity)
        
    # Stage 3: Gaussian Culling
    gaussians = [g for g in gaussians if g.opacity >= 0.5]
    
    # Stage 4: Surface Alignment & Mesh Extraction (6,000 iterations)
    tree = cKDTree(np.array([g.mean for g in gaussians]))
    for _ in range(6000):
        points_P = sample_level_set_points(gaussians, camera_poses, lambda_val=0.3)
        reg_loss = compute_normal_regularization(points_P, gaussians, tree)
        gaussians = optimize_step(gaussians, input_images, camera_poses, 
                                  regularization_loss=reg_loss)
        
    # Mesh Extraction
    level_set_points = []
    level_set_normals = []
    for pose in camera_poses:
        depth_map = get_depth_map(gaussians, pose)
        pixels = sample_pixels(depth_map)
        for pixel in pixels:
            p_3d, v = ray_from_pixel(pose, pixel)
            sigma_g = get_gaussian_std_in_direction(gaussians, p_3d, v)
            t_samples = np.linspace(-3 * sigma_g, 3 * sigma_g, 100)
            densities = [compute_density(p_3d + t * v, gaussians) for t in t_samples]
            for i in range(len(t_samples) - 1):
                if densities[i] < 0.3 < densities[i+1]:
                    t_star = t_samples[i] + (0.3 - densities[i]) * (t_samples[i+1] - t_samples[i]) / (densities[i+1] - densities[i])
                    point_on_surface = p_3d + t_star * v
                    grad = compute_density_gradient(point_on_surface, gaussians)
                    normal = grad / np.linalg.norm(grad)
                    level_set_points.append(point_on_surface)
                    level_set_normals.append(normal)
                    break
                    
    mesh = poisson_reconstruction(level_set_points, level_set_normals, depth=10)
    mesh = simplify_mesh_quadric(mesh)
    
    # Optional Joint Refinement (Gaussian Frosting)
    bound_gaussians = bind_gaussians_to_mesh(mesh, n=1)
    mesh, bound_gaussians = joint_refine(mesh, bound_gaussians, input_images, camera_poses, iterations=2000)
    return mesh, bound_gaussians

def compute_density(p, gaussians):
    """Computes d(p) = sum_g alpha_g * exp(-0.5 * (p-mu_g)^T Sigma_g^-1 (p-mu_g))"""
    total = 0.0
    for g in gaussians:
        diff = p - g.mean
        cov_inv = g.covariance_inv
        exponent = -0.5 * diff @ cov_inv @ diff
        total += g.opacity * np.exp(exponent)
    return total

def compute_density_gradient(p, gaussians):
    """Computes analytical gradient of d(p)."""
    grad = np.zeros(3)
    for g in gaussians:
        diff = p - g.mean
        cov_inv = g.covariance_inv
        exponent = -0.5 * diff @ cov_inv @ diff
        weight = g.opacity * np.exp(exponent)
        grad += weight * (-cov_inv @ diff)
    return grad

def sample_level_set_points(gaussians, camera_poses, lambda_val=0.3):
    """Samples points P on the density level set for regularization."""
    points = []
    for pose in camera_poses:
        depth_map = get_depth_map(gaussians, pose)
        pixels = sample_pixels(depth_map)
        for pixel in pixels:
            p_3d, v = ray_from_pixel(pose, pixel)
            sigma_g = get_gaussian_std_in_direction(gaussians, p_3d, v)
            t_samples = np.linspace(-3 * sigma_g, 3 * sigma_g, 100)
            densities = [compute_density(p_3d + t * v, gaussians) for t in t_samples]
            for i in range(len(t_samples) - 1):
                if densities[i] < lambda_val < densities[i+1]:
                    t_star = t_samples[i] + (lambda_val - densities[i]) * (t_samples[i+1] - t_samples[i]) / (densities[i+1] - densities[i])
                    points.append(p_3d + t_star * v)
                    break
    return np.array(points)

def compute_normal_regularization(points_P, gaussians, tree):
    """Computes R_Norm = (1/|P|) sum || grad_d/||grad_d|| - n_g* ||^2"""
    loss = 0.0
    for p in points_P:
        _, idx = tree.query(p, k=1)
        g_star = gaussians[idx]
        n_g_star = g_star.normal
        grad = compute_density_gradient(p, gaussians)
        grad_norm = grad / np.linalg.norm(grad)
        loss += np.linalg.norm(grad_norm - n_g_star) ** 2
    return loss / len(points_P)

def optimize_step(gaussians, images, poses, regularization_loss=None):
    """Standard gradient descent step on Gaussian parameters."""
    # Render images, compute rendering loss, backpropagate to means, quaternions, scales, opacities, SH
    # If regularization_loss is provided, add it to the total loss before backpropagation
    # Returns updated gaussians list
    return gaussians  # Placeholder for standard optimizer update [G]

def entropy_loss_on_opacity(gaussians):
    """Entropy loss to drive opacities toward 0 or 1."""
    loss = 0.0
    for g in gaussians:
        a = g.opacity
        loss -= a * np.log(a + 1e-8) + (1 - a) * np.log(1 - a + 1e-8)
    return loss

def get_depth_map(gaussians, pose):
    """Renders depth map from Gaussians at given pose."""
    return render_gaussians(gaussians, [pose], mode='depth')[0]

def sample_pixels(depth_map):
    """Returns list of pixel coordinates from depth map."""
    return np.argwhere(~np.isnan(depth_map))

def ray_from_pixel(pose, pixel):
    """Computes 3D point p and viewing direction v from pixel coordinates."""
    return np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])  # Standard pinhole projection [G]

def get_gaussian_std_in_direction(gaussians, p, v):
    """Computes standard deviation of Gaussians along direction v."""
    return 1.0  # Simplified standard deviation calculation [G]

def poisson_reconstruction(points, normals, depth=10):
    """Runs standard Poisson surface reconstruction algorithm."""
    return Mesh(points, normals)  # Standard algorithm [G]

def simplify_mesh_quadric(mesh):
    """Applies quadric error metric mesh simplification."""
    return mesh  # Standard algorithm [G]

def bind_gaussians_to_mesh(mesh, n=1):
    """Binds new Gaussians to mesh triangles using barycentric coordinates."""
    bound = []
    for tri in mesh.faces:
        V1, V2, V3 = tri.vertices
        for i in range(n):
            u, v = get_barycentric_coords(i, n)
            w = 1.0 - u - v
            mean = u * V1 + v * V2 + w * V3
            scale = np.array([1.0, 1.0, 0.0])
            rotation = complex(np.cos(0.0), np.sin(0.0))
            opacity = 1.0
            sh_coeffs = get_initial_sh_coeffs()
            bound.append(Gaussian(mean, scale, rotation, opacity, sh_coeffs))
    return bound

def joint_refine(mesh, gaussians, images, poses, iterations=2000):
    """Jointly optimizes mesh vertices and bound Gaussians."""
    for _ in range(iterations):
        batch_imgs, batch_poses = sample_batch(images, poses)
        rendered = render_gaussians(gaussians, batch_poses)
        loss = compute_rendering_loss(rendered, batch_imgs)
        update_mesh_vertices(mesh, loss)
        update_gaussians(gaussians, loss)
    return mesh, gaussians

def get_barycentric_coords(i, n):
    """Returns predefined barycentric coordinates for n Gaussians per triangle."""
    return (0.5, 0.5)  # Centroid example [G]

def get_initial_sh_coeffs():
    """Returns initial spherical harmonics coefficients."""
    return np.zeros(3)  # Standard initialization [G]

def sample_batch(images, poses):
    """Samples a random batch of images and poses."""
    return images, poses  # Standard sampling [G]

def render_gaussians(gaussians, poses, mode='rgb'):
    """Renders images using Gaussian Splatting rasterizer."""
    return [np.zeros((256, 256, 3)) for _ in poses]  # Standard rasterizer [G]

def compute_rendering_loss(rendered, target):
    """Computes L1/SSIM loss between rendered and target images."""
    return np.mean(np.abs(rendered - target))  # Standard loss [G]

def update_mesh_vertices(mesh, loss):
    """Updates mesh vertices via gradient descent on loss."""
    pass  # Standard optimizer step [G]

def update_gaussians(gaussians, loss):
    """Updates Gaussian parameters via gradient descent on loss."""
    pass  # Standard optimizer step [G]
```

### Edge Cases and Pitfalls
*   **Cross-Triangle Handling:** If optimization moves an embedding point across a triangle boundary ($u < 0$, $v < 0$, or $u+v > 1$), the embedding must be re-expressed in the neighboring triangle to maintain differentiability [S2, unofficial]. Failure to handle this causes Gaussians to stick to boundaries and pile up [S2, unofficial].
*   **Precision:** The density computation relies on summing Gaussians. Using only the 16 nearest neighbors is an approximation that speeds up computation but may lose accuracy in sparse regions [S1].
*   **Level Set Parameter:** The choice of $\lambda$ affects the mesh resolution and thickness. A value of 0.3 is used in the experiments [S1].

## Operating characteristics
*   **Time Complexity:** Optimization takes between 15 and 45 minutes depending on the scene, on a single Nvidia Tesla V100 SXM2 32 Go GPU [S1]. Mesh extraction takes between 5 and 10 minutes [S1]. Joint refinement takes a few minutes to an hour depending on iterations [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** SuGaR outperforms state-of-the-art mesh-based methods (Mobile-NeRF, NeRFMeshing, BakedSDF) and matches or exceeds pure rendering models (I-NGP, Plenoxels) in PSNR/SSIM/LPIPS on Mip-NeRF360 [S1].
*   **Strengths:** Fast mesh extraction, high-quality rendering, editable mesh geometry [S1].
*   **Limitations:** Requires initial 3DGS optimization, which can be memory-intensive for large scenes [S1].

## Background
SuGaR (Surface-Aligned Gaussian Splatting) was introduced in 2024 [S1]. It builds on the 3D Gaussian Splatting method [15] and aims to bridge the gap between implicit/explicit neural representations and explicit mesh representations for 3D reconstruction and editing [S1]. The method was developed to address the limitations of previous mesh extraction techniques, which were either slow or produced low-quality meshes [S1].

## Sources
[S1] SuGaR: Surface-Aligned Gaussian Splatting for Efficient 3D Mesh Reconstruction and High-Quality Mesh Rendering, https://doi.org/10.1109/CVPR52733.2024.00512, fetched 2026-10-26
[S2] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
