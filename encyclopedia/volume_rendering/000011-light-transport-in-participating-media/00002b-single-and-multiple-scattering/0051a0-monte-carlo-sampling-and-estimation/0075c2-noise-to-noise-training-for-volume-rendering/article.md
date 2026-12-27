# Noise-to-Noise Training for Volume Rendering

Also called: Appearance Estimator Training via Noise-to-Noise, Noise2Noise for Voxel Throughput

## Overview
This method trains a neural network to approximate the average voxel throughput function $\phi_{\mathcal{V}}(\omega_o, \omega_i)$ using noise-to-noise training [S1]. It builds on [Monte Carlo Sampling and Estimation](14519-monte-carlo-sampling-and-estimation.md) by learning a compact neural representation of the throughput integral rather than computing it via brute-force path tracing [S1].

## How it works
The method trains a neural network to predict the throughput $\phi_{\mathcal{V}}$ for a given voxel $\mathcal{V}$, incident direction $\omega_i$, and exitant direction $\omega_o$ [S1]. The training process generates noisy reference samples using an unbiased Monte Carlo estimator derived from path tracing within the voxel [S1].

### Inputs and Outputs
*   **Input:** Voxel geometry $\mathcal{V}$, medium properties (scattering distribution $f$, extinction), incident direction $\omega_i$, exitant direction $\omega_o$ [S1].
*   **Output:** Neural network parameters approximating $\phi_{\mathcal{V}}(\omega_o, \omega_i)$ [S1].
*   **Training Data:** Pairs of noisy estimates $(\hat{\phi}, \tilde{\phi})$ generated via the MC estimator described below [S1].

### Data Structures
The implementation requires:
1.  **Voxel Geometry Representation:** A representation allowing ray intersection tests within the voxel boundary $\partial\mathcal{V}$ [S1].
2.  **Neural Network:** Takes $\omega_i, \omega_o$ (and potentially voxel encoding) as input, outputs throughput value [S1].
3.  **Ray Tracing Engine:** Capable of tracing rays against voxel geometry and performing shadow tests [S1].

### Formulas
The target function is the average voxel throughput [S1]:
$$ \phi_{\mathcal{V}}(\omega_o, \omega_i) = \mathbb{E} \left[ \int_{\partial\mathcal{V}} T_{\mathcal{V}}(\mathbf{p}_o, \omega_o; \mathbf{p}_i, \omega_i) |\omega_i \cdot \mathbf{n}_i| dA(\mathbf{p}_i) \right] $$
where $T_{\mathcal{V}}$ is the transmittance/throughput from exit point $\mathbf{p}_o$ to incidence point $\mathbf{p}_i$ [S1]. The point of incidence $\mathbf{p}_i$ is determined by the null-scattering distribution $f(\omega_n, \mathbf{p}_i, \omega_i) = \delta(\omega_n - \omega_i)/|\mathbf{n}_i \cdot \omega_n|$ on the voxel boundary [S1].

The Monte Carlo estimator for training is [S1]:
$$ \phi_{\mathcal{V}}(\omega_o, \omega_i) = \mathbb{E} \left[ \sum_{n=1}^{\infty} \frac{\prod_{j=1}^n f(\omega_{j-1}, \mathbf{v}_j, \omega_j) |\omega_j \cdot \mathbf{n}_j|}{\prod_{j=1}^{n-1} p(\omega_j | \omega_{j-1}, \mathbf{v}_j)} V_{\mathcal{M}}(\mathbf{v}_n, \mathbf{p}_i) \right] $$
where $V_{\mathcal{M}}$ is visibility, $\mathbf{v}_j$ are path vertices, and $p$ are BSDF importance sampling densities [S1].

The training distribution for accepted exit points is [S1]:
$$ p_{\omega_o}^{\Phi}(\mathbf{p}_o) := \frac{p_{\omega_o}(\mathbf{p}_o)}{\int_{\partial\mathcal{V}} (1 - V_{\mathcal{M}}(\mathbf{p}_o, \mathcal{R}_{\partial\mathcal{V}}(\mathbf{p}_o, -\omega_o))) p_{\omega_o}(\mathbf{p}_o) dA(\mathbf{p}_o)} $$
where $p_{\omega_o}(\mathbf{p}_o) \propto |\omega_o \cdot \mathbf{n}_o|$ is the proposal distribution [S1].

### Parameters
*   **Learning Rate:** $\eta = 0.005$ for Adam optimizer [S1].
*   **Domain Extension:** Training domain extended by 0.5% of original voxel extent to fix boundary issues; inference queries original boundary [S1].
*   **Russian Roulette:** Applied for path tracing efficiency to bound infinite scatter events [S1].

### Steps
1.  **Sample Directions:** For each voxel, sample incident direction $\omega_i$ and exitant direction $\omega_o$ uniformly [S1].
2.  **Sample Exit Point:** Generate a point $\mathbf{p}_o$ on the projected voxel boundary along rays with direction $\omega_o$ using proposal distribution $p_{\omega_o}(\mathbf{p}_o) \propto |\omega_o \cdot \mathbf{n}_o|$ [S1].
3.  **Visibility Test:** Trace a ray against geometry within the voxel to test if $\mathbf{p}_o$ lies within the visible geometric area. Accept if visible, reject if occluded [S1].
4.  **Replace Outer Integral:** Replace the outer integral in the throughput equation with an MC estimation using the training distribution $p_{\omega_o}^{\Phi}(\mathbf{p}_o)$ to simplify the estimator [S1].
5.  **Estimate Nested Integrals:** Estimate remaining nested integrals by applying standard path tracing from the exitant direction and sampling inner directions of incidence with BSDF importance sampling densities $p(\omega_j | \omega_{j-1}, \mathbf{v}_j)$ [S1].
6.  **Transform Distributions:** Transform all directional distributions to the area measure, cancelling Jacobian determinants with respective parts of the geometry terms [S1].
7.  **Realize Estimator:** Realize the estimator by recursive ray tracing starting from sampled point $\mathbf{p}_o$ in direction $\omega_o$ [S1]. Accumulate throughput for light incident from $\omega_i$ if unshadowed [S1]. Importance sample new direction proportional to scattering distribution at hit point [S1]. Repeat until ray crosses voxel boundary [S1].
8.  **Shadow Testing:** Perform shadow testing by tracing an additional shadow ray from each encountered interaction within the voxel to the voxel boundary in direction $\omega_i$ to detect blockers [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def sample_uniform_direction():
    # Sample direction uniformly on the unit sphere [G]
    u = random.random()
    v = random.random()
    theta = 2.0 * math.pi * u
    phi = math.acos(2.0 * v - 1.0)
    return (math.sin(phi) * math.cos(theta), math.sin(phi) * math.sin(theta), math.cos(phi))

def sample_point_on_projected_boundary(voxel, direction):
    # Sample point uniformly on the 2D projection of the voxel perpendicular to direction [G]
    # Returns (point_3d, normal_3d) with density proportional to |direction . normal| [S1]
    u = random.random()
    v = random.random()
    # Map to projected bounding box of voxel
    p_proj = (u * voxel.width, v * voxel.height, 0.0)
    # Project back to 3D boundary along direction
    p_o = voxel.project_to_boundary(p_proj, direction)
    n_o = voxel.normal_at(p_o)
    return p_o, n_o

def trace_ray(voxel, origin, direction):
    # Standard ray-scene intersection against voxel geometry [G]
    hit = voxel.intersect(origin, direction)
    if hit is not None:
        return True, hit.point, hit.normal, hit.material
    return False, None, None, None

def trace_shadow_ray(voxel, origin, direction):
    # Standard shadow ray intersection [G]
    hit = voxel.intersect(origin, direction)
    return hit.point if hit is not None else None

def sample_bsdf_direction(material, incoming_dir, normal):
    # Sample outgoing direction proportional to scattering distribution [G]
    return material.sample_phase_function(incoming_dir, normal)

def compute_bsdf_pdf(material, incoming_dir, outgoing_dir, normal):
    # PDF of the BSDF sampling [G]
    return material.phase_function_pdf(incoming_dir, outgoing_dir, normal)

def generate_throughput_sample(voxel_geometry, omega_i, omega_o):
    # Step 1: Sample incident and exitant directions uniformly [S1]
    # (Assumed provided as inputs for the sample generator)

    # Step 2: Sample exit point p_o on projected voxel boundary
    p_o, n_o = sample_point_on_projected_boundary(voxel_geometry, omega_o)

    # Step 3: Visibility test via ray tracing against voxel geometry [S1]
    hit, hit_point, hit_normal, hit_material = trace_ray(voxel_geometry, p_o, omega_o)
    if not hit or hit_point != p_o:
        return None  # Rejected sample [S1]

    # Step 7: Realize estimator by recursive ray tracing from p_o in direction omega_o [S1]
    throughput = 0.0
    current_pos = p_o
    current_dir = omega_o
    throughput_weight = 1.0

    while True:
        # Trace ray from current position against voxel geometry [S1]
        hit, hit_point, hit_normal, hit_material = trace_ray(voxel_geometry, current_pos, current_dir)

        if not hit:
            # Ray crossed voxel boundary without hitting geometry [S1]
            # Step 8: Shadow testing from current position to boundary in direction omega_i [S1]
            shadow_hit = trace_shadow_ray(voxel_geometry, current_pos, omega_i)
            if shadow_hit is None:
                # Accumulate throughput for light incident from omega_i if unshadowed [S1]
                throughput += throughput_weight
            break

        # Step 8: Shadow testing from encountered interaction to boundary in direction omega_i [S1]
        shadow_hit = trace_shadow_ray(voxel_geometry, hit_point, omega_i)
        if shadow_hit is None:
            throughput += throughput_weight

        # Importance sample new direction proportional to scattering distribution at hit point [S1]
        new_dir = sample_bsdf_direction(hit_material, current_dir, hit_normal)
        pdf = compute_bsdf_pdf(hit_material, current_dir, new_dir, hit_normal)

        # Transform to area measure: cancel Jacobian with geometry term [S1]
        throughput_weight *= hit_material.phase_function(current_dir, new_dir) * abs(dot(new_dir, hit_normal)) / pdf

        # Russian Roulette to bound infinite scatter events [S1]
        if random.random() > 0.8:
            break
        throughput_weight /= 0.8

        current_pos = hit_point
        current_dir = new_dir

    return throughput
```

### Edge Cases and Pitfalls
*   **Boundary Issues:** The training domain is extended by 0.5% of the original voxel extent to fix boundary issues, but inference queries the original boundary [S1].
*   **Infinite Paths:** The sum in the estimator is theoretically infinite, but paths cross the voxel boundary after a finite number of interactions, reducing subsequent terms to zero [S1]. Russian Roulette is used to bound scatter events [S1].
*   **Rejection Sampling:** Points without ray intersections are rejected for appearance training, affecting the training distribution [S1].

## Subtopics

### Visibility Training
Trains a separate network for visibility within the voxel. Slower to converge due to higher number of encoding parameters [S1].

### Appearance Training
Trains the throughput function. Faster convergence than visibility training [S1].

## Operating characteristics
*   **Training Time:** Minutes for both visibility and appearance representations, compared to hours or days for previous work [S1].
*   **Performance:** Compresses light transport, reducing average path length compared to brute-force path tracing [S1].
*   **Strengths:** Efficient preprocessing, practical for real-world asset pipelines [S1].
*   **Limitations:** Requires training, which adds complexity to the pipeline [S1].

## Background
The method is based on noise-to-noise training [Lehtinen et al. 2018] applied to volume rendering [S1]. It was introduced in "Neural Prefiltering for Correlation-Aware Levels of Detail" [S1]. The approach moves preprocessing to neural representations, making it more practical for real-world asset pipelines compared to previous methods requiring hours to days of training [S1].

## Sources
[S1] Neural Prefiltering for Correlation-Aware Levels of Detail, https://zenodo.org/records/8420313, fetched 2026-10-26
