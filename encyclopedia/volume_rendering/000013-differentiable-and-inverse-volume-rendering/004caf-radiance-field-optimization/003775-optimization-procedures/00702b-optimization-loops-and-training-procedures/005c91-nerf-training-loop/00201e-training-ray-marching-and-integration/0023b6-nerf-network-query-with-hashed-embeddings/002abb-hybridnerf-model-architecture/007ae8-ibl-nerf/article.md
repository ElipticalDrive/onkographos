# IBL-NeRF
Also called: Image-Based Lighting Formulation of Neural Radiance Fields

## Overview
IBL-NeRF decomposes the neural radiance field of large-scale indoor scenes into physically interpretable intrinsic components (albedo, irradiance, roughness, surface normal, and prefiltered radiance) to enable scene editing and relighting [S1]. It replaces the computationally expensive Monte Carlo integration of global illumination used in prior works with a simple query from a precomputed neural image, allowing for efficient handling of spatially varying lighting and complex specular reflections [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of multi-view images with known camera poses [S1].
*   **Outputs:** A neural volume representation yielding volume density $\sigma$, albedo $a$, irradiance $I$, roughness $\gamma$, surface normal $\mathbf{n}$, and prefiltered radiance $L_{pref}$ for any 3D position and viewing direction [S1].

**Data Structures and Layout**
The method uses two Multi-Layer Perceptrons (MLPs) based on the vanilla NeRF architecture [S1]:
1.  **Position MLP:** Takes 3D position $x$ as input [S1]. Outputs volume density $\sigma(x)$, albedo $a(x)$, monochromatic irradiance $I(x)$, and roughness $\gamma(x)$ [S1].
2.  **Direction MLP:** Takes viewing direction $\omega$ as input [S1]. Outputs 4 parallel prefiltered radiance fields $L_{pref}^j(x, \omega)$ for $j \in \{0, 1, 2, 3\}$, corresponding to different roughness levels similar to texture mipmaps [S1].

**Rendering Pipeline**
For a camera ray originating at $c$ with direction $\omega_o$:

1.  **Ray Marching and Surface Estimation:**
    Sample points $x(t) = c - t\omega_o$ along the ray [S1]. Compute visibility using standard volume rendering accumulation [S1]. Estimate the surface termination depth $d$ as the expected distance:
    $$ d = \frac{\int_0^\infty t \sigma(x(t)) \exp(-\int_0^t \sigma(x(s)) ds) dt}{\int_0^\infty \sigma(x(t)) \exp(-\int_0^t \sigma(x(s)) ds) dt} $$
    [S1]
    The surface point is $x_{surf} = c - d\omega_o$ [S1].

2.  **Surface Normal Estimation:**
    Compute the surface normal $\mathbf{n}$ at $x_{surf}$ using the numerical gradient of the termination depth $d$ with respect to position:
    $$ \mathbf{n}(x_{surf}) = \frac{\nabla_x d(x, \omega)}{\|\nabla_x d(x, \omega)\|} $$
    [S1]

3.  **Intrinsic Component Evaluation:**
    Query the Position MLP at $x_{surf}$ to obtain $\sigma, a, I, \gamma$ [S1].
    Query the Direction MLP at the reflected direction $\omega_r$ (calculated from $\omega_o$ and $\mathbf{n}$) to obtain the prefiltered radiance fields $L_{pref}^j$ [S1].

4.  **Prefiltered Radiance Interpolation:**
    Interpolate the prefiltered radiance based on roughness $\gamma$ using trilinear interpolation across the 4 levels $j$:
    $$ L_{pref}(x, \omega_r, \gamma) = \sum_j w_j(\gamma) L_{pref}^j(x, \omega_r) $$
    where $w_j(\gamma)$ are weights determined by the roughness level [S1].

5.  **Radiance Computation:**
    Compute the outgoing radiance $L_o$ as the sum of diffuse and specular terms, approximating the rendering equation [S1]:
    $$ L_o(x_{surf}, \omega_o) = L_{o,diff} + L_{o,spec} $$
    $$ L_{o,diff} = \gamma \times (1 - F_\gamma(\omega_o, \mathbf{n}, \gamma)) \times a \times I $$
    $$ L_{o,spec} = L_{pref}(x_{surf}, \omega_r, \gamma) \times [F_0, 1]^T \text{LUT}(\omega_o \cdot \mathbf{n}, \gamma) $$
    Here, $F_\gamma$ is an approximated Fresnel term, $F_0$ is the Fresnel coefficient at normal incidence, and LUT is a 2D lookup texture precalculated for the specular term [S1]. The source approximates the metallic attenuation factor $(1-\text{metallic})$ from [Kar13] as roughness $\gamma$ [S1].

**Training Schedule**
Total training steps: 120,000. Ray samples per ray: 512 [S1].
1.  **Phase 1 (Steps 0–10k):** Optimize only $L_{pref}^0$ and $\sigma$ using loss $L_{pref}^0$ [S1].
2.  **Phase 2 (Steps 10k–100k):** Optimize for $L_{pref}$ and $L_{render}$ without priors [S1].
3.  **Phase 3 (Steps 100k–120k):** Freeze roughness $\gamma$ [S1]. Apply priors $L_{prior}$ and irradiance regularization $L_{I,reg}$ for the last 20k steps [S1]. The regularization weight $\lambda_{I,reg}$ is empirically set to 0.1 [S1].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_ray(c, omega_o, pos_mlp, dir_mlp, num_samples=512, max_depth=10.0, dt=0.02, epsilon=1e-6, background_color=(0.0, 0.0, 0.0)):
    # 1. Ray Marching
    t_values = [i * dt for i in range(num_samples)]
    x_samples = [(c[0] - t * omega_o[0], c[1] - t * omega_o[1], c[2] - t * omega_o[2]) for t in t_values]
    
    # Query Position MLP for scalar density
    sigma_samples = [pos_mlp(x).sigma for x in x_samples]
    
    # Compute visibility V(t) = exp(-integral_0^t sigma(s) ds)
    cum_sigma = 0.0
    visibilities = []
    for s in sigma_samples:
        visibilities.append(math.exp(-cum_sigma))
        cum_sigma += s * dt
        
    # Weights for expected depth: w(t) = V(t) * sigma(t) * dt
    weights = [v * s * dt for v, s in zip(visibilities, sigma_samples)]
    total_weight = sum(weights)
    
    # Handle degenerate case where no density is hit
    if total_weight < epsilon:
        return background_color
        
    # Expected depth d
    d = sum(t * w for t, w in zip(t_values, weights)) / total_weight
    
    # 2. Surface Point
    x_surf = (c[0] - d * omega_o[0], c[1] - d * omega_o[1], c[2] - d * omega_o[2])
    
    # 3. Surface Normal via numerical gradient of d
    delta = 1e-3
    eps_vec = [(delta, 0, 0), (0, delta, 0), (0, 0, delta)]
    grad_d = []
    for dx, dy, dz in eps_vec:
        x_pert = (x_surf[0] + dx, x_surf[1] + dy, x_surf[2] + dz)
        d_pert = compute_expected_depth(x_pert, omega_o, pos_mlp, num_samples, max_depth, dt, epsilon)
        grad_d.append((d_pert - d) / delta)
    n = normalize(grad_d)
    
    # 4. Intrinsic Components
    intrinsic = pos_mlp(x_surf)
    a = intrinsic.albedo
    I = intrinsic.irradiance
    gamma = intrinsic.roughness
    
    # 5. Prefiltered Radiance
    omega_r = reflect(omega_o, n)
    L_pref_levels = dir_mlp(x_surf, omega_r) # Returns list of 4 vectors [L0, L1, L2, L3]
    
    # Interpolate based on roughness gamma across 4 levels
    level_idx = gamma * 3.0
    j0 = int(level_idx)
    j1 = min(j0 + 1, 3)
    w = level_idx - j0
    L_pref = [L_pref_levels[j0][k] * (1.0 - w) + L_pref_levels[j1][k] * w for k in range(3)]
    
    # 6. Compute Radiance
    # Diffuse term: L_diff = gamma * (1 - F_gamma) * a * I
    F_gamma = schlick_fresnel(gamma, dot(omega_o, n)) # [G] Standard approximation
    L_diff = [gamma * (1.0 - F_gamma) * a[k] * I for k in range(3)]
    
    # Specular term: L_spec = L_pref * LUT(omega_o . n, gamma)
    lut_val = lookup_lut(dot(omega_o, n), gamma) # [G] Precalculated 2D texture lookup
    L_spec = [L_pref[k] * lut_val for k in range(3)]
    
    return [L_diff[k] + L_spec[k] for k in range(3)]

def compute_expected_depth(x, omega_o, pos_mlp, num_samples, max_depth, dt, epsilon):
    t_values = [i * dt for i in range(num_samples)]
    x_samples = [(x[0] - t * omega_o[0], x[1] - t * omega_o[1], x[2] - t * omega_o[2]) for t in t_values]
    sigma_samples = [pos_mlp(pt).sigma for pt in x_samples]
    cum_sigma = 0.0
    visibilities = []
    for s in sigma_samples:
        visibilities.append(math.exp(-cum_sigma))
        cum_sigma += s * dt
    weights = [v * s * dt for v, s in zip(visibilities, sigma_samples)]
    total_weight = sum(weights)
    if total_weight < epsilon:
        return max_depth
    return sum(t * w for t, w in zip(t_values, weights)) / total_weight

def normalize(v):
    mag = math.sqrt(sum(x*x for x in v))
    return [x / mag for x in v]

def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))

def reflect(incident, normal):
    d = dot(incident, normal)
    return [incident[i] - 2 * d * normal[i] for i in range(3)]

def schlick_fresnel(gamma, cos_theta):
    # [G] Standard Schlick approximation for roughness-dependent Fresnel
    return gamma + (1.0 - gamma) * math.pow(1.0 - cos_theta, 5)

def lookup_lut(dot_prod, gamma):
    # [G] Standard split-sum LUT lookup for specular term
    return max(0.0, dot_prod) * (1.0 + gamma)
```

## Subtopics

### Intrinsic Decomposition
IBL-NeRF decomposes the scene into albedo, irradiance, roughness, and normal [S1]. Unlike single-image decomposition, it leverages multi-view consistency [S1].

### Prefiltered Radiance Field
A neural image representation of the volumetric light field [S1]. It aggregates rays in predefined neighborhood sizes to replace Monte Carlo integration [S1].

### Scene Editing
The decomposed components allow for easy manipulation of materials and lighting in large-scale scenes [S1].

## Operating characteristics
*   **Time Complexity:** $O(N_s + N_r)$, where $N_s$ is the number of samples along a camera ray and $N_r$ is the number of reflected rays [S1].
*   **Performance:** IBL-NeRF is 3 times faster in training and 5 times faster in inference than the Monte Carlo baseline [S1].
*   **Strengths:** Handles large-scale indoor scenes with complex object layouts and spatially varying lighting [S1]. Provides physically interpretable components [S1]. Superior visual quality and multi-view consistency compared to prior works [S1].
*   **Limitations:** Fails to discover metallic surfaces that do not exhibit specular variation with respect to viewing direction in the training set (e.g., a fireplace with consistent color) [S1]. Has a limitation in expressing transparent objects or perfect-mirror reflection [S1].
*   **When to use:** Large-scale indoor scenes with complex lighting and materials where intrinsic decomposition and relighting are desired [S1].
*   **When not to use:** Scenes with transparent objects, perfect mirrors, or where training views lack specular variation for metallic surfaces [S1].

## Background
IBL-NeRF was proposed by Choi et al. and published in Eurographics 2023 [S1]. It addresses the limitations of previous intrinsic decomposition methods (like NeRFactor, NeRD, PhySG) which assumed a single low-dimensional environment light for the entire scene and relied on costly Monte Carlo integration [S1]. IBL-NeRF extends the original NeRF formulation to capture spatial variation of lighting within the scene volume, replacing MC integration with neural image queries [S1].

## Sources
[S1] IBL-NeRF: Image-Based Lighting Formulation of Neural Radiance Fields, https://doi.org/10.1111/cgf.14929, fetched 2026-10-27
