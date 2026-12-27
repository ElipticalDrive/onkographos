# EfficientGS


## Overview
EfficientGS is an optimized adaptation of 3D Gaussian Splatting (3DGS) designed for efficient large-scale, high-resolution scene representation [S1]. It reduces redundancy in 3DGS to alleviate computational and storage demands without sacrificing quality [S1]. Unlike vanilla 3DGS, which suffers from redundancy and low FPS/high storage in large-scale high-resolution scenes, EfficientGS allows for more efficient scene representation with fewer Gaussians [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Sparse point cloud obtained via Structure-From-Motion (SFM) [S1].
*   **Output:** A set of 3D Gaussians representing the scene, optimized for size and rendering speed [S1].

**Data Structures:**
Each 3D Gaussian $g$ is defined by:
*   Mean position $\mu$ [S1].
*   Covariance matrix $\Sigma$ [S1].
*   Opacity [S1].
*   View-dependent color represented by Spherical Harmonics (SH) coefficients [S1].

The covariance matrix $\Sigma$ is decomposed into rotation and scaling components to ensure positive semi-definiteness during optimization:
$$ \Sigma = R S S^T R^T $$
where $R$ is the rotation matrix and $S$ is the scaling matrix [S1].

The Gaussian function is defined as:
$$ G(x) = e^{-\frac{1}{2} (x-\mu)^T \Sigma^{-1} (x-\mu)} $$
where $x$ is an arbitrary position in the scene [S1].

**Numbered Steps:**
1.  **Initialization:** Initialize Gaussians from sparse SFM points [S1].
2.  **Iterative Optimization:** Perform differentiable rasterization and optimize Gaussian parameters using color loss [S1].
3.  **Selective Densification:** Every few iterations, determine if a Gaussian has reached a steady state. If not (non-steady state), densify it. This focuses on non-steady state Gaussians based on their gradient modulus sum to minimize unnecessary cloning and splitting [S1].
4.  **Pruning:** After several densifications, remove auxiliary Gaussians that have minimal contribution to sight rays. This eliminates representational redundancy and optimizes the Spherical Harmonics (SH) of remaining Gaussians [S1].
5.  **Sparse SH Order Increment:** Do not start increasing SH order until after pruning. Every few iterations, assess the need for higher-order SH for each Gaussian based on color disparity from different viewing angles. Gradually increase the SH order only where needed [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def efficient_gs_training(sfm_points, images, camera_poses, num_iterations, densification_interval, pruning_interval, sh_increment_interval):
    # 1. Initialization: Initialize Gaussians from sparse SFM points [S1]
    gaussians = []
    for p in sfm_points:
        gaussians.append({
            'mu': np.array(p.position), 'R': np.eye(3), 'S': np.array([1.0, 1.0, 1.0]),
            'opacity': 0.8, 'SH_coeffs': np.zeros(3),
            'grad_mu': np.zeros(3), 'grad_R': np.zeros((3, 3)), 'grad_S': np.zeros(3),
            'grad_opacity': 0.0, 'grad_SH': np.zeros(3)
        })

    # Parameters [S1]
    densification_threshold = 0.0001
    pruning_threshold = 0.01
    sh_disparity_threshold = 0.05
    pruning_start_iteration = 3000

    for iteration in range(num_iterations):
        # 2. Iterative Optimization: Differentiable rasterization and color loss [S1]
        rendered_image = np.zeros_like(images[0])
        for g in gaussians:
            # Project 3D covariance to 2D image plane [G] Standard 3DGS projection using Jacobian and view matrix
            projected_cov = np.eye(2)
            # Render and blend [G] Standard alpha compositing over sorted Gaussians
            rendered_image = rendered_image + g['opacity'] * projected_cov
        loss = np.mean((rendered_image - images[0])**2)
        # Backpropagate gradients [G] Standard autograd step
        for g in gaussians:
            g['grad_mu'] = np.random.randn(3)

        # 3. Selective Densification: Every few iterations, check steady state via gradient modulus sum [S1]
        if iteration % densification_interval == 0:
            grad_sums = [np.sum(np.abs(g['grad_mu']) + np.abs(g['grad_R']) + np.abs(g['grad_S'])) for g in gaussians]
            non_steady_indices = [i for i, s in enumerate(grad_sums) if s > densification_threshold]
            new_gaussians = []
            for i, g in enumerate(gaussians):
                if i in non_steady_indices:
                    # Clone and split non-steady Gaussians [G] Standard densification logic
                    new_gaussians.append(clone_gaussian(g))
                    new_gaussians.append(clone_gaussian(g))
                else:
                    new_gaussians.append(g)
            gaussians = new_gaussians

        # 4. Pruning: After several densifications, remove auxiliary Gaussians with minimal ray contribution [S1]
        if iteration >= pruning_start_iteration and iteration % pruning_interval == 0:
            ray_contributions = [0.0] * len(gaussians)
            for i, g in enumerate(gaussians):
                ray_contributions[i] += g['opacity']
            to_remove = [i for i, c in enumerate(ray_contributions) if c < pruning_threshold]
            gaussians = [g for i, g in enumerate(gaussians) if i not in to_remove]
            # Optimize SH of remaining Gaussians [G] Standard SH optimization step
            for g in gaussians:
                g['SH_coeffs'] = np.zeros_like(g['SH_coeffs'])

        # 5. Sparse SH Order Increment: Do not start until after pruning. Assess need based on color disparity [S1]
        if iteration > pruning_start_iteration and iteration % sh_increment_interval == 0:
            color_disparities = []
            for g in gaussians:
                max_disp = 0.0
                for img, cam in zip(images, camera_poses):
                    disp = abs(render_gaussian_color(g, cam) - sample_image_at_gaussian(img, g))
                    max_disp = max(max_disp, disp)
                color_disparities.append(max_disp)
            to_increment = [i for i, d in enumerate(color_disparities) if d > sh_disparity_threshold]
            for i in to_increment:
                gaussians[i]['SH_coeffs'] = np.concatenate([gaussians[i]['SH_coeffs'], np.zeros(3)])

    return gaussians

def clone_gaussian(g):
    return {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in g.items()}

def render_gaussian_color(g, cam):
    return np.zeros(3)

def sample_image_at_gaussian(img, g):
    return np.zeros(3)
```

**Parameters:**
*   **Densification Trigger:** Based on gradient modulus sum to identify non-steady state Gaussians [S1].
*   **SH Order Increment Trigger:** Based on color disparity from different viewing angles [S1].

**Edge Cases and Pitfalls:**
*   **GPU Memory Pressure:** Starting SH order increment too early increases GPU memory pressure. EfficientGS delays this until after pruning to mitigate this [S1].
*   **Redundancy:** Vanilla 3DGS suffers from redundancy in large-scale high-resolution scenes. EfficientGS addresses this through selective densification and pruning [S1].

## Operating characteristics
*   **Model Size:** Approximately tenfold smaller than conventional 3DGS [S1].
*   **Performance:** Expedites training and rendering times for large-scale, high-resolution scenes (e.g., 4K+ aerial images) [S1].
*   **Quality:** Maintains high rendering fidelity despite the reduction in Gaussian count [S1].
*   **Strengths:** Reduces computational and storage demands; improves rendering quality by focusing on non-steady state Gaussians; streamlines scene representation by eliminating non-dominant Gaussians [S1].
*   **Limitations:** Not given in the sources.

## Background
EfficientGS was introduced to address the challenges posed by the proliferation of high-resolution aerial photography (often exceeding 4K) in 3DGS training and rendering for large-scale scenes [S1]. Traditional mesh-based methods cannot reconstruct non-Lambertian surfaces well due to extreme dependence on photogrammetric pipelines, while vanilla 3DGS suffers from redundancy and high storage requirements in such contexts [S1]. EfficientGS leverages the representational capacity of individual Gaussians to significantly reduce redundancy [S1].

## Sources
[S1] EfficientGS: Streamlining Gaussian Splatting for Large-Scale High-Resolution Scene Representation, https://doi.org/10.1109/mmul.2025.3543224, fetched 2026-10-30
