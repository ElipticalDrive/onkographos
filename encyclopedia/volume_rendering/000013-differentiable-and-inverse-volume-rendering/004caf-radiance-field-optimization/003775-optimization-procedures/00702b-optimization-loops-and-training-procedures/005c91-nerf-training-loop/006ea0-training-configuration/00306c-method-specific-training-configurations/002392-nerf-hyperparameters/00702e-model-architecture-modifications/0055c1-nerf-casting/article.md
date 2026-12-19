# NeRF-Casting
## Overview
NeRF-Casting synthesizes photorealistic specular reflections and view-dependent appearance in neural radiance fields by replacing expensive neural network queries for outgoing radiance with ray tracing [S1]. Unlike standard NeRF or Ref-NeRF, which require large MLPs to encode environment maps or reparameterize radiance, NeRF-Casting casts reflection rays from points along camera rays into the NeRF geometry to render feature vectors, which are then decoded into color by a small MLP [S1]. This approach naturally synthesizes consistent reflections of nearby and distant content with low computational overhead compared to Monte Carlo inverse rendering methods [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera rays (origin $\mathbf{o}$, direction $\mathbf{d}$), depth samples $t^{(i)}$, the trained NeRF geometry model (density $\tau$), a feature field (or density proxy), and a small color decoder MLP [S1].
*   **Outputs:** Volume-rendered color $\bar{\mathbf{c}}$ for the camera ray [S1].

**Data Structures:**
*   **NeRF Geometry Model:** An MLP or grid-based structure that outputs volume density $\tau(\mathbf{x})$ at any 3D point $\mathbf{x}$ and does not output view-dependent color directly for the final rendering step [S1].
*   **Color Decoder:** A small, inexpensive MLP that maps feature vectors to RGB color [S1].
*   **Spatial Contraction Function $C(\mathbf{x})$:** Maps points in $\mathbb{R}^3$ to a sphere of radius 2 to increase representational capacity near cameras [S1].

**Steps:**

1.  **Ray Sampling:** For each camera ray, sample $N$ points $\mathbf{x}^{(i)}$ along the ray at depths $t^{(i)}$ using stratified or importance sampling based on the density field [G].
2.  **Reflection Ray Casting:** For each sample point $\mathbf{x}^{(i)}$ along the camera ray:
    a. Compute the surface normal $\mathbf{n}^{(i)}$ at $\mathbf{x}^{(i)}$ by estimating the gradient of the density field [G].
    b. Compute the reflection direction $\mathbf{r}^{(i)}$ using the incident camera direction $\mathbf{d}$ and normal $\mathbf{n}^{(i)}$ as $\mathbf{r}^{(i)} = \mathbf{d} - 2(\mathbf{d} \cdot \mathbf{n}^{(i)})\mathbf{n}^{(i)}$ [G].
    c. Cast a reflection ray from $\mathbf{x}^{(i)}$ in direction $\mathbf{r}^{(i)}$ into the NeRF geometry [S1].
    d. Render the feature vector $\mathbf{f}^{(i)}$ for this reflection ray by integrating the NeRF's feature field along the reflection ray using volume rendering [S1].
3.  **Color Decoding:** Pass the sampled feature vector $\mathbf{f}^{(i)}$ through the small color decoder MLP to obtain the reflected color $\mathbf{c}^{(i)}$ [S1].
4.  **Volume Rendering:** Combine the colors $\mathbf{c}^{(i)}$ and weights $w^{(i)}$ from all samples along the original camera ray using the standard volume rendering equation [S1]:

$$ \bar{\mathbf{c}} = \sum_{i=1}^{N-1} w^{(i)} \mathbf{c}^{(i)} $$

where the weight $w^{(i)}$ for the $i$-th sample is:

$$ w^{(i)} = \left( 1 - \exp\left(-\tau^{(i)} \left( t^{(i+1)} - t^{(i)} \right) \right) \right) \exp\left( -\sum_{j < i} \tau^{(j)} \left( t^{(j+1)} - t^{(j)} \right) \right) $$

Here, $\tau^{(i)}$ is the volume density at $\mathbf{x}^{(i)}$, and $t^{(i)}$ is the depth of the $i$-th sample [S1].

**Parameters:**
*   **Spatial Contraction Function $C(\mathbf{x})$:** Maps points in $\mathbb{R}^3$ to a sphere of radius 2 to increase representational capacity near cameras [S1].
    *   If $\|\mathbf{x}\| \le 1$, $C(\mathbf{x}) = \mathbf{x}$ [S1].
    *   If $\|\mathbf{x}\| > 1$, $C(\mathbf{x}) = \frac{1}{2 - \|\mathbf{x}\|} \frac{\mathbf{x}}{\|\mathbf{x}\|}$ [S1].
*   **Number of Samples:** Not given in the sources [S1].
*   **Reflection Ray Samples:** Not given in the sources [S1]. The method contrasts with inverse rendering methods that use hundreds to thousands of rays, implying NeRF-Casting uses significantly fewer, typically one per camera sample point [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def spatial_contraction(x):
    """Maps point x in R3 to a sphere of radius 2."""
    norm_x = np.linalg.norm(x)
    if norm_x <= 1.0:
        return x
    return (1.0 / (2.0 - norm_x)) * (x / norm_x)

def volume_render(ray_origin, ray_dir, t_vals, density_fn, feature_fn):
    """Renders a feature vector by tracing a ray through the NeRF."""
    N = len(t_vals)
    if N < 2:
        return np.zeros(3)
    dt = t_vals[1:] - t_vals[:-1]
    points = ray_origin + t_vals[:-1, None] * ray_dir
    densities = np.array([density_fn(p) for p in points])
    features = np.array([feature_fn(p) for p in points])
    alphas = 1.0 - np.exp(-densities * dt)
    tau_dt = densities * dt
    # T_i = exp(-sum_{j<i} tau_j * dt_j)
    T = np.exp(-np.concatenate([[0.0], np.cumsum(tau_dt)[:-1]]))
    weights = alphas * T
    return np.sum(weights[:, None] * features, axis=0)

def nerf_casting(camera_origin, camera_direction, t_vals, nerf_density_fn, nerf_feature_fn, color_decoder_fn):
    """Renders a camera ray using NeRF-Casting."""
    N = len(t_vals)
    points = camera_origin + t_vals[:, None] * camera_direction
    densities = np.array([nerf_density_fn(p) for p in points])

    dt = t_vals[1:] - t_vals[:-1]
    alphas = 1.0 - np.exp(-densities[:-1] * dt)
    tau_dt = densities[:-1] * dt
    T = np.exp(-np.concatenate([[0.0], np.cumsum(tau_dt)[:-1]]))
    weights = alphas * T

    rendered_color = np.zeros(3)
    for i in range(N - 1):
        x = points[i]
        # Estimate normal from density gradient [G]
        eps = 1e-4
        grad = np.array([
            (nerf_density_fn(x + np.array([eps, 0, 0])) - nerf_density_fn(x - np.array([eps, 0, 0]))) / (2 * eps),
            (nerf_density_fn(x + np.array([0, eps, 0])) - nerf_density_fn(x - np.array([0, eps, 0]))) / (2 * eps),
            (nerf_density_fn(x + np.array([0, 0, eps])) - nerf_density_fn(x - np.array([0, 0, eps]))) / (2 * eps)
        ])
        normal = grad / (np.linalg.norm(grad) + 1e-8)

        # Reflection direction: camera_direction points from camera to scene (incident)
        r = camera_direction - 2 * np.dot(camera_direction, normal) * normal

        # Cast reflection ray and render feature vector
        ref_t_vals = np.linspace(0.0, 10.0, 64)
        feature = volume_render(x, r, ref_t_vals, nerf_density_fn, nerf_feature_fn)

        color = color_decoder_fn(feature)
        rendered_color += weights[i] * color

    return rendered_color
```

**Edge Cases and Pitfalls:**
*   **Normal Estimation:** Accurate surface normals are required for reflection direction; noisy density fields produce inaccurate normals [G].
*   **Reflection Ray Tracing:** Reflection rays must be properly bounded and sampled to avoid artifacts [G].
*   **Feature Field Definition:** The source mentions "feature vectors" but does not explicitly define the feature field, implying the NeRF outputs features or a proxy is used [S1].

## Operating characteristics
*   **Time Complexity:** Lower than inverse rendering methods that use hundreds to thousands of rays per point [S1]. Comparable to standard NeRF optimization time [S1].
*   **Memory Complexity:** Requires storing the NeRF geometry and a small color decoder MLP; no large environment map MLP is needed [S1].
*   **Strengths:** Synthesizes photorealistic specular appearance and reflections in real-world scenes with consistent reflections of nearby and distant content; efficient compared to Monte Carlo integration [S1].
*   **Limitations:** Relies on the accuracy of the NeRF geometry for reflection ray tracing; poor geometry yields incorrect reflections [S1].
*   **When to Use:** Scenes with shiny objects and specular reflections where view-dependent appearance is important [S1].
*   **When Not to Use:** Scenes without specular surfaces where standard NeRF is sufficient; scenes where geometry is highly uncertain [S1].

## Background
NeRF-Casting was introduced in the paper "NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections" [S1]. It addresses the limitations of prior NeRF methods that rely on large, computationally expensive neural networks to model outgoing radiance, which limits optimization and rendering speed [S1]. It contrasts with Ref-NeRF, which reparameterizes outgoing radiance as a function of reflected view direction and requires a large MLP to encode the entire environment [S1]. It also contrasts with inverse rendering methods that perform expensive Monte Carlo integration over the entire hemisphere of incoming lighting [S1].

## Sources
[S1] NeRF-Casting: Improved View-Dependent Appearance with Consistent Reflections, https://arxiv.org/abs/2405.14871v1, fetched 2026-10-26
