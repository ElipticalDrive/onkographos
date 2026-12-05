# UrbanIR

Also called: Urban Scene Inverse Rendering

## Overview
UrbanIR is a method for inverse rendering of large-scale urban scenes from a single monocular video under single illumination, inferring shape, albedo, visibility, and sun/sky illumination to enable relighting and night simulation [S1]. It differs from standard NeRFs by learning intrinsic attributes (albedo, normal) independent of lighting, solving the problem where standard NeRFs bake shading and shadows into observed color, making them non-relightable [S1]. Unlike methods requiring multiple lighting sources (NeRF-OSR) or LiDAR/multi-camera setups (FEGR, LightSim), UrbanIR uses only single illumination RGB video [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A multi-frame video of a scene under single illumination with known camera motion. Defined as $\{I_i, E_i, K_i\}$, where $I_i \in \mathbb{R}^{H \times W \times 3}$ is the RGB image, $E_i \in SE(3)$ is the camera pose, and $K_i$ is the camera intrinsic matrix [S1].
*   **Output:** A neural scene model encoding albedo, normal, semantics, and density, along with a lighting model (sun, ambient, sky), enabling rendering from novel viewpoints under novel lighting conditions [S1].

**Data Structures:**
The scene representation is built on Instant-NGP [S1], a spatial hash-based voxel NeRF representation, chosen for low memory consumption, high efficiency, and compatibility with expansive outdoor scenes [S1].
*   **Feature Hash Table:** A dense feature hash table represents the scene [S1].
*   **MLP Headers:** Individual MLP headers are used to decode each attribute (albedo $\mathbf{a}$, normal $\mathbf{n}$, semantics $\mathbf{s}$, density $\sigma$) given a queried feature at point $\mathbf{x}$ [S1].
*   **Scene Function:** The model learns an intrinsic scene attributes field $F_\theta(\mathbf{x}) = (\mathbf{a}, \mathbf{n}, \mathbf{s}, \sigma)$, independent of viewing angles and lighting conditions [S1].
*   **Lighting Model:** The lighting $\mathbf{L}$ is a 5-DoF sun model (sun color $\mathbf{L}_{sun}$, azimuth $\psi_{sun}$, zenith $\phi_{sun}$), a 3-DoF ambient light $\mathbf{L}_{amb}$, and a sky dome model inferring sky texture from viewing direction [S1].

**Numbered Steps:**
1.  **Ray Sampling:** For each camera ray $\mathbf{r}$, sample multiple points along the ray [S1].
2.  **Intrinsic Prediction:** Query the feature hash table at each sampled point $\mathbf{x}$ and pass the features through individual MLP headers to predict albedo $\mathbf{a}_i$, normal $\mathbf{n}_i$, semantics $\mathbf{s}_i$, and density $\sigma_i$ [S1].
3.  **Volume Rendering of Intrinsics:** Accumulate the predicted intrinsics along the ray using alpha-composition weights $w_i$ to produce the final intrinsic maps for the pixel [S1].
4.  **Visibility Estimation:** Compute an estimate $\hat{x}(\mathbf{r})$ of the 3D point being shaded by volume rendering depth (substituting $\hat{t} = \sum w_i t_i$) [S1]. Then, estimate the visibility $V(\hat{x}, \text{sun})$ by computing the transmittance along the ray segment between $\hat{x}$ and the light source using volume rendering [S1]. This avoids per-scene optimized MLP heads for visibility, which are impractical because the sun position changes during relighting while training data has only one sun position [S1].
5.  **Shading and Rendering:** Combine the intrinsic attributes, the estimated shadow visibility, and the lighting model $\mathbf{L}$ using a shading function to produce the final RGB color $\mathbf{C}$ [S1].

**Formulas:**
*   **Alpha-composition weight:**
    $$w_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right) \left(1 - \exp(-\sigma_i \delta_i)\right)$$
    where $\delta_i = t_i - t_{i-1}$ [S1].
*   **Volume Rendering of Intrinsics:**
    $$\mathbf{A}(\mathbf{r}) = \sum_{i=1}^{N} w_i \mathbf{a}_i, \quad \mathbf{N}(\mathbf{r}) = \sum_{i=1}^{N} w_i \mathbf{n}_i, \quad \mathbf{S}(\mathbf{r}) = \sum_{i=1}^{N} w_i \mathbf{s}_i$$
    where $\mathbf{A}$ is albedo, $\mathbf{N}$ is normal, and $\mathbf{S}$ is semantics [S1].
*   **Rendering Equation:**
    $$\mathbf{C} = \texttt{Shade}(\texttt{Intrinsic}(F_\theta, \mathbf{r}), \texttt{Shadow}(F_\theta, \mathbf{r}, \mathbf{L}), \mathbf{L})$$
    where $\mathbf{L}$ is the lighting model and $\mathbf{C}$ is the final RGB color [S1].

**Parameters:**
*   **Lighting Parameters:** Sun color $\mathbf{L}_{sun}$, sun azimuth $\psi_{sun}$, sun zenith $\phi_{sun}$, ambient light $\mathbf{L}_{amb}$ [S1].
*   **Loss Weights:** The optimization minimizes $\mathcal{L}_{\text{render}} + \lambda_1 \mathcal{L}_{\dots}$ (specific $\lambda$ values and additional loss terms are not given in the sources) [S1].

**Edge Cases and Pitfalls:**
*   **Visibility Modeling:** Modeling visibility with a per-scene optimized MLP head is impractical because the sun position changes during relighting, but training data only has one sun position [S1]. UrbanIR solves this by estimating visibility via transmittance to the light source [S1].
*   **Large-Scale Consistency:** Standard NeRFs bake shading, shadow, and specularity into observed color, making them non-relightable [S1]. UrbanIR prevents this by learning intrinsic attributes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def urbanir_render(ray_origin, ray_direction, t_near, t_far, hash_table, lighting, num_samples=128):
    """
    Renders a single ray using UrbanIR's inverse rendering pipeline.
    
    Args:
        ray_origin: 3D point, origin of the ray.
        ray_direction: 3D vector, direction of the ray.
        t_near, t_far: float, near and far clipping distances.
        hash_table: Data structure mapping 3D coordinates to feature vectors.
        lighting: Object containing sun_color, sun_direction, ambient_color, sky_model.
        num_samples: int, number of points sampled along the ray.
        
    Returns:
        color: 3D RGB color.
        albedo: 3D albedo.
        normal: 3D normal.
        semantics: Semantic vector.
        depth: Estimated depth.
    """
    # 1. Sample points along the ray
    t_vals = [t_near + i * (t_far - t_near) / (num_samples - 1) for i in range(num_samples)]
    points = [ray_origin + ray_direction * t for t in t_vals]

    # 2. Query features and predict intrinsics
    albedos = []
    normals = []
    semantics = []
    densities = []

    for point in points:
        features = hash_table.get(point)
        albedos.append(features.albedo)
        normals.append(features.normal)
        semantics.append(features.semantics)
        densities.append(features.density)

    # 3. Compute alpha-composition weights
    deltas = [t_vals[i+1] - t_vals[i] for i in range(num_samples - 1)]
    weights = []
    transmittance = 1.0
    for i in range(num_samples - 1):
        alpha = 1.0 - math.exp(-densities[i] * deltas[i])
        weights.append(transmittance * alpha)
        transmittance *= math.exp(-densities[i] * deltas[i])

    # 4. Volume render intrinsics
    albedo = sum(w * a for w, a in zip(weights, albedos[:-1]))
    normal = sum(w * n for w, n in zip(weights, normals[:-1]))
    semantics_val = sum(w * s for w, s in zip(weights, semantics[:-1]))

    # 5. Estimate depth for shadow visibility
    depth = sum(w * t for w, t in zip(weights, t_vals[:-1]))
    shaded_point = ray_origin + ray_direction * depth

    # 6. Estimate shadow visibility
    # Compute transmittance along ray segment between shaded_point and light source
    shadow_ray_origin = shaded_point
    shadow_ray_direction = lighting.sun_direction
    shadow_t_vals = [0.0, 1000.0]
    shadow_points = [shadow_ray_origin + shadow_ray_direction * t for t in shadow_t_vals]
    shadow_features = [hash_table.get(p) for p in shadow_points]
    shadow_transmittance = 1.0
    for i in range(len(shadow_t_vals) - 1):
        d = shadow_t_vals[i+1] - shadow_t_vals[i]
        alpha = 1.0 - math.exp(-shadow_features[i].density * d)
        shadow_transmittance *= (1.0 - alpha)
    shadow = shadow_transmittance

    # 7. Shade the intrinsic attributes with lighting
    color = shade(intrinsic=(albedo, normal, semantics_val), shadow=shadow, lighting=lighting)

    return color, albedo, normal, semantics_val, depth

def shade(intrinsic, shadow, lighting):
    """Simplified Lambertian shading with ambient and sky illumination [G]."""
    albedo, normal, semantics = intrinsic
    diffuse = shadow * lighting.sun_color * max(0.0, dot(normal, lighting.sun_direction))
    ambient = lighting.ambient_color * albedo
    sky = lighting.sky_model(normal)
    return diffuse + ambient + sky

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))
```

## Subtopics

### See-NeRF
Focuses on seeing through occlusions. [See-NeRF](18115-see-nerf.md)

### REF2-NeRF
Focuses on reflection-aware rendering. [REF2-NeRF](18124-ref2-nerf.md)

### Unsupervised Decomposition and Enhancement in NeRF
Focuses on unsupervised material decomposition. [Unsupervised Decomposition and Enhancement in NeRF](18127-unsupervised-decomposition-and-enhancement-in-nerf.md)

### SAMURAI
Focuses on semantic-aware urban scene reconstruction. [SAMURAI](18647-samurai.md)

## Operating characteristics
*   **Time and Memory Complexity:** Uses Instant-NGP's spatial hash-based voxel representation, which offers low memory consumption and high efficiency in training and rendering compared to dense grid-based NeRFs [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Designed for large-scale, unbounded outdoor scenes, leveraging the compactness of the hash grid [S1].
*   **Strengths:** Enables relighting and night simulation from a single video without LiDAR or multiple cameras; infers intrinsic properties (albedo, normal) independent of lighting [S1].
*   **Limitations:** Assumes single illumination during training; visibility estimation relies on a simplified sun model and transmittance calculation rather than explicit geometry [S1].
*   **When to use:** When relightable urban scene reconstruction is needed from monocular video without auxiliary sensors [S1].
*   **When not:** When multiple lighting conditions are present in the training data or when high-fidelity complex shadow casting from arbitrary light sources is required beyond the sun model [S1].

## Background
UrbanIR was introduced by Chih-Hao Lin, Bohan Liu, Yi-Ting Chen, Kuan-Sheng Chen, David Forsyth, Jia-Bin Huang, Anand Bhattad, and Shenlong Wang from the University of Illinois Urbana-Champaign and the University of Maryland, College Park [S1]. The paper "UrbanIR: Large-Scale Urban Scene Inverse Rendering from a Single Video" was published in 3DV 2025 (arXiv:2306.09349v4, 14 Jan 2025) [S1]. It addresses the limitation of existing relightable NeRF methods that focus on small bounded indoor environments or object-centric views, and methods like NeRF-OSR, FEGR, and LightSim that require multiple lighting sources or LiDAR/multi-camera setups [S1].

## Sources
[S1] UrbanIR: Large-Scale Urban Scene Inverse Rendering from a Single Video, https://doi.org/10.1109/3dv66043.2025.00052, fetched 2026-10-30
