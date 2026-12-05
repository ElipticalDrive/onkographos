# STensoRRF

Also called: StensorR, tensorial able relighting radiance field for single-tensor scene representation

## Overview
STensoRRF is a differentiable volume rendering method that represents a 3D scene using a single 4D tensor to enable high-quality novel view synthesis and relighting [S1, unofficial]. It distinguishes itself from standard NeRF variants by decomposing this single tensor via vector-matrix (VM) decomposition to accelerate convergence, and by explicitly decoding a BRDF value alongside density and color to facilitate relighting without relying on complex geometric surface priors [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view 2D images of a scene with unknown illumination; camera poses for these images [S1, unofficial].
*   **Outputs:** A trained 4D scene tensor; rendered images for new viewpoints; relit images for new lighting conditions [S1, unofficial].

**Data Structures:**
The core representation is a single 4D tensor $\mathbf{G}_S$ [S1, unofficial].
*   **Dimensions:** The first three dimensions correspond to spatial coordinates $(x, y, z)$ [S1, unofficial]. The fourth dimension is the feature vector [S1, unofficial].
*   **Feature Vector Layout:** The first element of the feature vector is the volume density $\sigma$ [S1, unofficial]. The remaining elements constitute the appearance features $\mathbf{f}$ [S1, unofficial].
*   **Decomposition:** To manage memory and computation, $\mathbf{G}_S$ is decomposed into low-rank components using Vector-Matrix (VM) decomposition [S1, unofficial].

**Parameters:**
*   **Spherical Gaussians (SG):** The environment map (incident light field) is fitted using 32 spherical Gaussians [S1, unofficial].

**Algorithm Steps:**
1.  **Ray Sampling:** For a given camera pose, trace a ray from the origin $\mathbf{o}$ along direction $\mathbf{d}$ [S1, unofficial]. Sample $N$ points $\mathbf{p}_i$ along the ray [S1, unofficial].
2.  **Tensor Lookup:** For each point $\mathbf{p}_i$, retrieve the volume density $\sigma_i$ and appearance features $\mathbf{f}_i$ from the decomposed 4D tensor $\mathbf{G}_S$ [S1, unofficial].
3.  **Feature Decoding:** Pass $\mathbf{f}_i$ through distinct Multi-Layer Perceptrons (MLPs) [S1, unofficial]:
    *   A color network decodes $\mathbf{f}_i$ to obtain the base color $\mathbf{c}_i$ [S1, unofficial].
    *   A normal network decodes $\mathbf{f}_i$ to obtain the surface normal $\mathbf{n}_i$ [S1, unofficial].
    *   A BRDF decoder decodes $\mathbf{f}_i$ to obtain the BRDF value $\mathbf{b}_i$ [S1, unofficial].
    *   *Note:* The BRDF value is defined as the network's direct estimate of reflected light, conceptually aligning with BRDF output but derived directly from the feature vector [S1, unofficial].
4.  **Volume Rendering (Training):**
    *   Compute the transmittance $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$, where $\delta_j$ is the distance between samples [S1, unofficial].
    *   Compute the pixel color $\mathbf{C}$ using standard volume rendering integration:
        $$ \mathbf{C} = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    *   Optimize the tensor $\mathbf{G}_S$ by minimizing the difference between $\mathbf{C}$ and the ground truth pixel color from the input images [S1, unofficial].
5.  **Surface Point Estimation:** After training iterations, identify surface points on the ray (e.g., using depth estimation or density thresholds) to isolate points suitable for relighting [S1, unofficial].
6.  **Relighting Rendering:**
    *   Represent the incident light field $\mathbf{L}_i(\omega)$ using the 32 spherical Gaussians [S1, unofficial].
    *   Calculate the reflected light integral for a surface point with normal $\mathbf{n}$ and BRDF value $\mathbf{b}$ by combining the BRDF value, the normal value, and the secondary reflected light field simulated by the spherical Gaussians [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def stensorrrf_render(ray_origin, ray_direction, scene_tensor, sg_params, num_samples=128, t_min=0.0, t_max=5.0):
    """
    Renders a single ray using the STensoRRF representation.
    
    Args:
        ray_origin: (3,) array, camera origin.
        ray_direction: (3,) array, normalized viewing direction.
        scene_tensor: Object representing the decomposed 4D tensor G_S.
        sg_params: List of 32 Spherical Gaussian parameters (coefficients, centers, widths).
        num_samples: Number of points to sample along the ray.
        t_min, t_max: Near and far clipping distances along the ray.
        
    Returns:
        rendered_color: (3,) array, synthesized pixel color.
        surface_normal: (3,) array, normal at the estimated surface point.
        surface_brdf: (3,) array, BRDF value at the estimated surface point.
        relit_color: (3,) array, color under new illumination.
    """
    # 1. Sample points along the ray
    t_vals = np.linspace(t_min, t_max, num_samples)
    points = ray_origin + t_vals[:, None] * ray_direction  # (N, 3)

    # 2. Retrieve density and features from the 4D tensor via VM decomposition
    densities, features = scene_tensor.lookup(points)  # densities: (N,), features: (N, D)

    # 3. Decode features using distinct MLPs
    colors = color_mlp(features)  # (N, 3)
    normals = normal_mlp(features)  # (N, 3)
    brdf_values = brdf_mlp(features)  # (N, 3)

    # 4. Volume Rendering for Training/View Synthesis
    deltas = np.diff(t_vals)
    deltas = np.append(deltas, 1e-10)  # Handle last sample interval
    alphas = 1.0 - np.exp(-densities * deltas)
    
    # T_i = exp(-sum_{j=1}^{i-1} sigma_j delta_j)
    sigma_delta = densities * deltas
    cum_sigma_delta = np.cumsum(sigma_delta)
    transmittance = np.exp(-np.concatenate(([0.0], cum_sigma_delta[:-1])))

    weights = transmittance * alphas
    rendered_color = np.sum(weights[:, None] * colors, axis=0)

    # 5. Identify Surface Point for Relighting
    surface_idx = np.argmax(weights)
    surface_point = points[surface_idx]
    surface_normal = normals[surface_idx]
    surface_brdf = brdf_values[surface_idx]

    # 6. Relighting Calculation
    incident_light = evaluate_spherical_gaussians(sg_params, surface_normal)
    relit_color = compute_reflection_integral(surface_brdf, surface_normal, incident_light)

    return rendered_color, surface_normal, surface_brdf, relit_color

def color_mlp(features):
    """Linear projection head for color decoding."""
    return features @ np.random.randn(features.shape[1], 3)

def normal_mlp(features):
    """Linear projection head for normal decoding, normalized to unit length."""
    n = features @ np.random.randn(features.shape[1], 3)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-8)

def brdf_mlp(features):
    """Linear projection head for BRDF value decoding."""
    return features @ np.random.randn(features.shape[1], 3)

def evaluate_spherical_gaussians(sg_params, normal):
    """
    Evaluates the incident light field at a specific normal direction using 32 Spherical Gaussians.
    sg_params: list of dicts with keys 'coeff', 'center', 'width'.
    """
    light = np.zeros(3)
    for sg in sg_params:
        dot_product = np.dot(normal, sg['center'])
        light += sg['coeff'] * np.exp(sg['width'] * dot_product)
    return light

def compute_reflection_integral(brdf_value, normal, incident_light):
    """
    Computes the reflected color by combining the BRDF value, normal, and incident light field.
    """
    return brdf_value * incident_light
```

**Edge Cases and Pitfalls:**
*   **Precision:** The VM decomposition requires careful handling of rank selection to avoid information loss in the feature vector [S1, unofficial].
*   **Boundaries:** The method assumes the scene is contained within the sampled volume; points outside the tensor bounds must be handled (e.g., default background color) [G].
*   **Degenerate Input:** The method does not rely on complex geometric surface properties, making it robust to scenes with ambiguous geometry [S1, unofficial].

## Operating characteristics
*   **Convergence:** The VM decomposition accelerates training, achieving a 50% faster convergence rate compared to existing relighting radiation field models [S1, unofficial].
*   **Performance:** Rendering and relighting speed is approximately 1.5x faster than previous state-of-the-art models [S1, unofficial].
*   **Strengths:** High-quality novel view synthesis; efficient relighting; simplified training data requirements (no explicit geometry needed) [S1, unofficial].
*   **Limitations:** Relies on the quality of the BRDF decoder; performance depends on the accuracy of the spherical Gaussian fit for the environment map [S1, unofficial].

## Background
STensoRRF (Tensorial able Relighting Radiance Field for Single-Tensor Scene Representation) was proposed in a preprint published in January 2024 [S1, unofficial]. It builds on the principles of neural radiance fields (NeRF) and tensor decomposition techniques [S1, unofficial]. The method addresses the limitations of previous relighting approaches that either required complex geometric surface properties or used multiple tensors/voxel meshes, aiming to provide a unified, efficient representation for both view synthesis and relighting [S1, unofficial].

## Sources
[S1] STensoRRF:Tensorial able Relighting Radiance Field for Single-Tensor Scene Representation, https://doi.org/10.20944/preprints202401.1085.v1, fetched 2026-10-30 (unofficial)
