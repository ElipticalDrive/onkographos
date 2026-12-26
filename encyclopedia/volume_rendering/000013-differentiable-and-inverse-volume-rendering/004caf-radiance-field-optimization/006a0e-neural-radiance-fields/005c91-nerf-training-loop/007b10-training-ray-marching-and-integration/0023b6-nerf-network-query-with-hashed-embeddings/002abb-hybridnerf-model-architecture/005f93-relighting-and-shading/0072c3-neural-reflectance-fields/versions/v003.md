# Neural Reflectance Fields

Also called: NeRF with BRDF and Normals, NeRF with BRDFs, Relightable NeRF

## Overview
Neural Reflectance Fields [S1, S2, unofficial] is the first extension of Neural Radiance Fields (NeRF) to enable relighting by representing a scene as a field of volume density, surface normals, and bi-directional reflectance distribution functions (BRDFs) rather than just density and emitted radiance [S1, S2, unofficial]. Unlike standard NeRF, which models radiance as a direct function of position and view direction, this method models the physical interaction of light with volume particles, allowing the scene to be rendered under new lighting conditions [S1, S2, unofficial]. It differs from related methods like PhySG and NeRD, which assume full light source visibility and represent lighting and BRDFs as spherical Gaussian mixtures, by explicitly predicting per-location normals and BRDFs [S1, unofficial].

## How it works
**Inputs:** A set of images of the scene captured under a single point light source co-located with the camera [S1, unofficial].
**Outputs:** A neural field representing volume density $\sigma$, surface normals $\mathbf{n}$, and BRDF parameters at any 3D location $\mathbf{x}$ [S1, S2, unofficial].

**Data Structures:**
The method uses a Multi-Layer Perceptron (MLP) that takes a 3D position $\mathbf{x}$ and a view direction $\mathbf{d}$ as input [S1, unofficial]. The MLP outputs a vector containing:
1. Volume density $\sigma(\mathbf{x})$ [S1, unofficial].
2. Surface normal $\mathbf{n}(\mathbf{x}, \mathbf{d})$ [S1, unofficial].
3. BRDF parameters (e.g., albedo, roughness, metallic) $\theta(\mathbf{x}, \mathbf{d})$ [S1, unofficial].

**Steps:**
1. **Ray Sampling:** For each camera ray, sample points $\mathbf{x}_i$ along the ray [G].
2. **Network Query:** Evaluate the MLP at each $\mathbf{x}_i$ to obtain $\sigma_i$, $\mathbf{n}_i$, and $\theta_i$ [S1, unofficial].
3. **Lighting Assumption:** Assume the scene is illuminated by a single point light source located at the camera position [S1, unofficial]. This simplifies the incident lighting calculation by eliminating the need to evaluate visibility to external light sources [S1, unofficial].
4. **Radiance Computation:** Compute the outgoing radiance $L_o$ for each sample point [G]. Since the light is at the camera, the incoming light direction $\omega_i$ is the negative view direction $-\mathbf{d}$ [S1, unofficial]. The radiance is computed using the predicted BRDF $f_r$, normal $\mathbf{n}$, and the incident light intensity $L_{light}$ [G]:
$$ L_o(\mathbf{x}, \mathbf{d}) = f_r(\mathbf{x}, \mathbf{d}, -\mathbf{d}) \cdot \max(\mathbf{n} \cdot (-\mathbf{d}), 0) \cdot L_{light} $$
5. **Volume Rendering:** Integrate the computed radiance and density along the ray using standard volume rendering integration to produce the final pixel color [G].
6. **Training:** Optimize the MLP parameters by minimizing the difference between rendered images and ground truth images captured under the co-located point light [S1, unofficial].

**Parameters:**
* Number of samples per ray: Not given in the sources.
* MLP architecture: Not given in the sources.

**Edge Cases and Pitfalls:**
* **Visibility Calculation:** Evaluating visibility from each point along the camera ray to each light source is extremely computationally intensive for neural volumetric rendering models [S1, unofficial]. Neural Reflectance Fields sidesteps this by training only with images illuminated by a single point light co-located with the camera, so the MLP only needs to be evaluated along the camera ray [S1, unofficial].
* **Self-Occlusion:** The method does not explicitly handle self-occlusions for arbitrary lighting during inference if the training data lacks such variations, as it relies on the co-located light assumption [S1, unofficial].

## Operating characteristics
* **Time Complexity:** Rendering time is comparable to standard NeRF during training, as the MLP is evaluated along the camera ray [S1, unofficial]. Relighting under arbitrary lighting would require evaluating visibility to light sources, which is computationally intensive [S1, unofficial].
* **Memory Complexity:** Not given in the sources.
* **Strengths:** Enables relighting of scenes captured under a single light source; explicitly models material properties [S1, S2, unofficial].
* **Limitations:** Training is restricted to scenes illuminated by a single point light co-located with the camera; does not handle complex lighting or self-occlusions for arbitrary lights without additional assumptions [S1, unofficial].

## Background
Neural Reflectance Fields [S1, S2, unofficial] was proposed as the first extension of NeRF to enable relighting [S1, unofficial]. It represents a scene as a field of volume density, surface normals, and BRDFs [S1, S2, unofficial]. The method was introduced to address the limitations of standard NeRF, which cannot handle changes in illumination [S1, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Neural Rendering and Its Hardware Acceleration: A Review, https://doi.org/10.48550/arxiv.2402.00028, fetched 2026-10-26 (unofficial)
