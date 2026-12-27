# STensoRRF

Also called: StensorR, tensorial able relighting radiance field for single-tensor scene representation

## Overview
STensoRRF is a relighting solution for implicit scene reconstruction that represents a 3D scene using a single 4D tensor to enable high-quality novel view synthesis and relighting [S1, unofficial]. It distinguishes itself from standard NeRF variants by combining vector-matrix tensor decomposition for efficient storage with a direct BRDF estimation network, allowing for explicit control over surface reflectance and lighting without relying on complex geometric priors or multiple voxel meshes [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of multi-view images of a scene with unknown illumination; camera poses $(\mathbf{o}, \mathbf{d})$ [S1, unofficial].
*   **Outputs:** Rendered pixel colors for new viewpoints; relit images under new illumination conditions; surface normals and BRDF values [S1, unofficial].

**Data Structures:**
The core representation is a single 4D tensor $\mathbf{G}_S$ [S1, unofficial].
*   **Dimensions:** The first three dimensions correspond to spatial coordinates $(x, y, z)$ [S1, unofficial].
*   **Scene Vector Layout:** The fourth dimension represents the scene vector [S1, unofficial]. Index 0 stores volume density $\sigma$, and the remaining elements characterize appearance features $\mathbf{f}$ [S1, unofficial].
*   **Decomposition:** To manage memory and accelerate convergence, the 4D tensor is decomposed into several low-rank components using Vector-Matrix (VM) decomposition [S1, unofficial].

**Network Architecture:**
Distinct Multi-Layer Perceptrons (MLPs) decode the appearance features $\mathbf{f}$ retrieved from the tensor [S1, unofficial].
1.  **Color Network:** Decodes $\mathbf{f}$ to predict color $\mathbf{c}$ [S1, unofficial].
2.  **Normal Network:** Decodes $\mathbf{f}$ to predict surface normal $\mathbf{n}$ [S1, unofficial].
3.  **BRDF Decoder:** Decodes $\mathbf{f}$ to predict a "BRDF value" $\mathbf{b}$, which directly estimates the amount of light reflected from a specific point [S1, unofficial].

**Lighting Model:**
*   The incident light field (environment map) is simulated using Spherical Gaussians (SG) [S1, unofficial].
*   The environment map is fitted with **32** spherical Gaussians [S1, unofficial].
*   The reflected light integral is approximated by combining the BRDF value, normal, and the secondary reflected light field simulated by these SGs [S1, unofficial].

**Rendering and Optimization Steps:**
1.  **Ray Sampling:** For a given ray, sample points $\mathbf{x}_i$ along the viewing direction [S1, unofficial].
2.  **Feature Retrieval:** Query the decomposed 4D tensor at $\mathbf{x}_i$ to retrieve density $\sigma_i$ and appearance features $\mathbf{f}_i$ [S1, unofficial].
3.  **Decoding:** Compute color $\mathbf{c}_i$ from $\mathbf{f}_i$, and compute normal $\mathbf{n}_i$ and BRDF value $\mathbf{b}_i$ from $\mathbf{f}_i$ [S1, unofficial].
4.  **Volume Rendering:** Render pixel color $C(\mathbf{r})$ using volumetric rendering [S1, unofficial].
5.  **Optimization:** Optimize the 4D tensor iteratively by comparing rendered pixel colors with real image pixel values [S1, unofficial].
6.  **Surface Estimation & Relighting:** After a certain number of iterations, calculate surface points on the ray and decode their features to obtain $\mathbf{b}$ and $\mathbf{n}$ for relighting [S1, unofficial]. Calculate the reflected color using the BRDF value, normal, and the 32 SGs representing the new environment map [S1, unofficial].

**Formulas:**
$$ C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i $$
where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [G]. $\delta_i$ is the distance between samples [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from math import exp

def dot_product(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def reconstruct_from_vm(coords, vm_factors):
    # VM decomposition contracts the coordinate vector with factor matrices/vectors.
    # vm_factors: list of 3 tensors, shape (D, C) for each spatial dimension D.
    density = 1.0
    features = [0.0] * vm_factors[0].shape[1]
    for d in range(3):
        idx = int(coords[d] * vm_factors[d].shape[0]) % vm_factors[d].shape[0]
        row = vm_factors[d][idx]
        for k in range(len(features)):
            if d == 0:
                density = row[0]
                features[k] = row[k+1]
            else:
                density *= row[0]
                features[k] *= row[k+1]
    return density, features

def find_surface_index(transmittances, threshold=0.05):
    for i, t in enumerate(transmittances):
        if t < threshold:
            return i
    return None

def stensorrrf_pipeline(ray_origin, ray_direction, num_samples, delta, vm_factors, 
                        color_mlp, normal_mlp, brdf_mlp, sg_params):
    densities = []
    features_list = []
    for i in range(num_samples):
        x = ray_origin + ray_direction * (i * delta)
        density, features = reconstruct_from_vm(x, vm_factors)
        densities.append(density)
        features_list.append(features)

    colors = []
    normals = []
    brdfs = []
    for f in features_list:
        colors.append(color_mlp(f))
        normals.append(normal_mlp(f))
        brdfs.append(brdf_mlp(f))

    alphas = [1.0 - exp(-d * delta) for d in densities]
    transmittances = [1.0]
    for i in range(1, num_samples):
        transmittances.append(transmittances[-1] * (1.0 - alphas[i-1]))

    pixel_color = [0.0, 0.0, 0.0]
    for i in range(num_samples):
        for k in range(3):
            pixel_color[k] += transmittances[i] * alphas[i] * colors[i][k]

    i_surf = find_surface_index(transmittances, threshold=0.05)
    relit_color = None
    if i_surf is not None:
        n_surf = normals[i_surf]
        b_surf = brdfs[i_surf]
        relit_color = [0.0, 0.0, 0.0]
        for j in range(sg_params.num_sg):
            l = sg_params.directions[j]
            c_light = sg_params.colors[j]
            dot = max(0.0, dot_product(n_surf, l))
            for k in range(3):
                relit_color[k] += b_surf[k] * dot * c_light[k]
    return pixel_color, relit_color
```

**Parameters:**
*   **Spherical Gaussians:** 32 components are used to fit the environment map [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Surface Point Identification:** The method requires calculating surface points to decode BRDF and normals for relighting [S1, unofficial].
*   **BRDF Value Interpretation:** The "BRDF value" is estimated directly by a network rather than derived from a parametric BRDF model [S1, unofficial].

## Operating characteristics
*   **Convergence:** The method achieves a convergence rate 50% faster compared to existing relighting radiation field models [S1, unofficial].
*   **Speed:** Rendering and relighting speed is approximately 1.5× faster than previous state-of-the-art models [S1, unofficial].
*   **Memory:** Uses a single 4D tensor with VM decomposition, reducing memory overhead compared to methods using multiple voxel meshes or tensors [S1, unofficial].
*   **Strengths:** High-quality novel view synthesis; efficient relighting without complex geometric surface properties; fast convergence [S1, unofficial].
*   **Limitations:** Relies on an implicit BRDF estimation; requires fitting the environment map with Spherical Gaussians [S1, unofficial].

## Background
STensoRRF (Tensorial able Relighting Radiance Field for Single-Tensor Scene Representation) was proposed in a preprint published in January 2024 [S1, unofficial]. It addresses the limitations of previous radiance field methods that relied on multiple voxel meshes or tensors and complex geometric priors for relighting [S1, unofficial]. The method requires simple training data [S1, unofficial].

## Sources
[S1] STensoRRF:Tensorial able Relighting Radiance Field for Single-Tensor Scene Representation, https://doi.org/10.20944/preprints202401.1085.v1, fetched 2026-10-30 (unofficial)
