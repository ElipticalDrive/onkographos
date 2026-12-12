# Online Indirect Illumination via Importance Sampling


## Overview
This method computes indirect illumination (inter-reflections) online using importance sampling to address the limitations of caching methods in dynamic lighting scenarios, such as scenes captured under directional lighting like a flashlight [S1]. It differs from static caching or pre-computed approaches by sampling rays near the reflective direction to capture indirect light in real-time, allowing for dynamic inter-reflection details that static methods miss [S1]. Unlike methods that learn indirect illumination specifically for training lighting conditions, this approach can be adapted for relighting under novel illumination by recalculating the indirect component [S2]. It builds on [Voxel Cone Tracing](4558-voxel-cone-tracing.md) by replacing offline radiance capture with online importance sampling.

## How it works
**Inputs:** Surface point $x$, surface normal $n$, view direction $w_o$, light source configuration (e.g., flashlight), and material properties (BRDF $f_r$, roughness) [S1].
**Outputs:** Indirect illumination component $f_{ir}(x)$ [S1].

**Data Structures:** The method operates on continuous surface geometry and radiance fields; no explicit volumetric or octree data structures are defined for this specific importance sampling step [G].

**Steps:**
1. Identify the secondary intersection point $x'$ where an indirect bounce ray, sampled near the reflective direction $w_r$, meets the surface [S1].
2. Compute the incoming radiance $L_{ind}(w_i; x)$ as the outgoing radiance from $x'$ [S1].
3. Evaluate radiance at $x'$ considering only intense lighting (e.g., flashlight) and explicitly excluding points occluded from the light source [S1].
4. Integrate the computed incoming radiances over the upper hemisphere around the surface normal $n$ at $x$ [S1].

**Formulas:**
The indirect illumination component $f_{ir}(x)$ is computed as [S1]:
$$ f_{ir}(x) = \gamma \cdot \sum L_{ind}(w_i; x) f_r(w_i, w_o; x) (w_i \cdot n) $$
Where:
*   $\gamma$ is a learnable scalar blending factor [S1].
*   $L_{ind}(w_i; x)$ is the incoming radiance from direction $w_i$ [S1].
*   $f_r(w_i, w_o; x)$ is the bidirectional reflectance distribution function (BRDF) [S1].
*   $n$ is the surface normal at $x$ [S1].
*   $w_i$ is the incoming light direction [S1].
*   $w_o$ is the view direction [S1].

For the **One-bounce Relighting** variant, the incoming radiance $L_i^{ind}(x, \omega_i)$ is computed as [S2]:
$$ L_i^{ind}(x, \omega_i) = L_o(x', -\omega_i) = \sum_{i=0}^K 2\pi f'(x', a', r', \omega_{ik}, -\omega_i) L_i^{dir}(x', \omega_{ik}) V(x', \omega_{ik}) $$
Where:
*   $K$ is the number of sampled directions [S2].
*   $f'$ is the interpolated BRDF of vertices on Gaussian $k$ [S2].
*   $L_i^{dir}(x', \omega_{ik})$ is the direct illumination from direction $\omega_{ik}$ [S2].
*   $V(x', \omega_{ik})$ is the visibility term [S2].

**Parameters:**
*   $\gamma$: Learnable scalar blending factor. It is deduced from common physical properties (distance, view direction, and roughness) rather than point coordinates or local geometry to avoid representation restrictions [S1].
*   $K$: Number of sampled directions used for Gaussian interpolation and radiance calculation [S2].

**Edge Cases and Pitfalls:**
*   **Concave Areas:** Relying on point position and local geometry for $\gamma$ restricts the representation of varying inter-reflections, particularly in concave areas [S1].
*   **Occlusion:** Radiance computation at $x'$ must correctly handle occlusion from the light source to avoid incorrect indirect illumination [S1].
*   **Dynamic Lighting:** Static caching methods hinder application in dynamically captured scenes; this method computes illumination online to handle dynamic lighting [S1].

## Subtopics

### One-bounce Relighting
A relighting technique that replaces the pre-computed indirect illumination with a one-bounce calculation using a new light source, allowing dynamic indirect lighting under novel illumination conditions [S2]. Unlike previous works where indirect illumination is learned specifically for training lighting conditions and cannot be used for relighting, this method recalculates indirect lighting for each new light source [S2]. It queries the Gaussian intersected with the ray at each direction (secondary Gaussian $k$) and computes incoming radiance as the outgoing radiance of the secondary Gaussian from the opposite direction [S2].

## Operating characteristics
*   **Time Complexity:** Online computation requires sampling rays near the reflective direction and integrating over the hemisphere; complexity scales with the number of samples and secondary intersection costs [S1].
*   **Memory Complexity:** Requires storing surface geometry, BRDF data, and Gaussian splatting data for the relighting variant [S2].
*   **Strengths:** Handles dynamic lighting and inter-reflections in real-time; mitigates sampling artifacts through importance sampling and learnable blending [S1].
*   **Limitations:** Relies on accurate secondary intersection detection; performance may degrade in complex concave geometries if $\gamma$ is not properly parameterized [S1].
*   **When to Use:** Scenes with dynamic lighting or where inter-reflection details are critical and cannot be pre-computed [S1].
*   **When Not to Use:** Not given in the sources.

## Background
This method was proposed to address the issues of missing indirect illumination details and high computational load in static illumination methods, particularly for scenes dynamically captured under directional lighting such as with a flashlight [S1]. It builds on the observation that specular surfaces exhibit more pronounced inter-reflections, with the main source of indirect illumination coming from the reflective direction [S1]. The approach was introduced in the context of Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization [S1]. The one-bounce relighting variant was introduced in Spatially-Varying Gaussian Splatting for Inverse Rendering to enable relighting under novel light environments [S2].

## Sources
[S1] PIR: Photometric Inverse Rendering with Shading Cues Modeling and Surface Reflectance Regularization, https://doi.org/10.1109/3dv66043.2025.00055, fetched 2026-10-26
[S2] SVG-IR: Spatially-Varying Gaussian Splatting for Inverse Rendering, https://doi.org/10.1109/cvpr52734.2025.01505, fetched 2026-10-29
