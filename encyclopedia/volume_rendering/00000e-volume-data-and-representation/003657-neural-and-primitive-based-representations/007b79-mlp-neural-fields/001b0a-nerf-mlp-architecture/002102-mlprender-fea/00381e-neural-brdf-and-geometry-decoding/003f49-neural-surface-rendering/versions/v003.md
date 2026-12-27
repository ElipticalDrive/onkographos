# Neural Surface Rendering
## Overview
Neural Surface Rendering approximates physics-based rendering (PBR) by feeding geometric attributes into a coordinate-based neural shader to predict pixel radiance [S1]. It differs from traditional PBR by learning complex view-dependent shading directly from multi-view observations rather than relying on predefined material parameters [S1]. It builds on [Neural BRDF and Geometry Decoding](8139-neural-brdf-and-geometry-decoding.md) by explicitly conditioning the appearance network on the intersection point, surface normal, and view direction [G].

## How it works
**Inputs:**
1. Calibrated RGB images $\{I_m\}_{m=1}^M$ of a 3D scene [S1].
2. Surface representation $S$, either an explicit triangle mesh $S = \{V, F\}$ or an implicit Signed Distance Field (SDF) $f: \mathbb{R}^3 \rightarrow \mathbb{R}$ [S1].

**Outputs:**
1. Reconstructed surface geometry $S$ [S1].
2. Neural shader parameters (MLP weights) mapping geometric attributes to color [S1].

**Data Structures:**
*   **Triangle Mesh:** Vertex positions $v \in \mathbb{R}^3$ and face indices $F$ [S1].
*   **Neural Shader:** Coordinate-based MLP $c_s$ [S1].
    *   Input: concatenated vector $[\mathbf{x}_S, \mathbf{n}_{\mathbf{x}_S}, \boldsymbol{\omega}]$ [S1].
    *   $\mathbf{x}_S \in \mathbb{R}^3$: Ray-surface intersection point [S1].
    *   $\mathbf{n}_{\mathbf{x}_S} \in \mathbb{R}^3$: Surface normal at $\mathbf{x}_S$ [S1].
    *   $\boldsymbol{\omega} \in \mathbb{R}^3$: View direction [S1].
    *   Output: $C_s \in \mathbb{R}^3$ (predicted RGB color) [S1].

**Steps:**
1. **Ray Casting:** For each pixel in each training image, cast a ray $\mathbf{r}$ from the camera center through the pixel center [S1].
2. **Surface Intersection:** Compute the intersection point $\mathbf{x}_S = \mathbf{r}(t_S)$ and normal $\mathbf{n}_{\mathbf{x}_S}$ [S1]. For explicit meshes, use standard ray-triangle intersection [G]. For implicit SDFs, obtain the intersection via a sphere tracing algorithm [S1].
3. **Neural Shading:** Evaluate the neural shader $c_s$ with the geometric attributes to predict the pixel color:
   $$ C_s(\mathbf{r}) = c_s(\mathbf{x}_S, \mathbf{n}_{\mathbf{x}_S}, \boldsymbol{\omega}) $$
   where $C_s(\mathbf{r})$ is the output color for ray $\mathbf{r}$ [S1].
4. **Loss Computation:** Compute the difference between the rendered color $C_s(\mathbf{r})$ and the observed pixel color in the input images [S1].
5. **Optimization:** Update the surface geometry (mesh vertices or SDF weights) and the neural shader parameters via differentiable rendering to match the observed images [S1].

**Formulas:**
The neural shader approximates the non-emissive rendering equation [S1]:
$$ L(\mathbf{x}_S, \boldsymbol{\omega}) = \int_{\Omega} L_i(\mathbf{x}_S, \mathbf{l}) B(\mathbf{l}, -\boldsymbol{\omega}) \langle \mathbf{l} \cdot \mathbf{n}_{\mathbf{x}_S} \rangle d\mathbf{l} $$
where:
*   $\Omega$ is the hemisphere centered at $\mathbf{x}_S$ and oriented around $\mathbf{n}_{\mathbf{x}_S}$ [S1].
*   $\mathbf{l} \in \mathbb{R}^3, \|\mathbf{l}\|=1$ is the incoming light direction [S1].
*   $L_i(\mathbf{x}_S, \mathbf{l})$ is the incoming radiance at $\mathbf{x}_S$ from direction $\mathbf{l}$ [S1].
*   $\langle \cdot \rangle$ computes the cosine of two input vectors [S1].
*   $B$ is the bidirectional reflectance distribution function (BRDF) [S1].

The neural shader $c_s$ learns to approximate the integral's result, implicitly capturing effective lighting and material properties [S1].

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Sphere Tracing:** When using SDFs, the sphere tracing algorithm must be robust to guarantee accurate intersection points $\mathbf{x}_S$ [S1].
*   **Normal Consistency:** The normal $\mathbf{n}_{\mathbf{x}_S}$ must be consistently derived (e.g., from SDF gradients or mesh face normals) to ensure correct shading [S1].

## Subtopics

### [Edge-aware surface rendering for neural SDFs](10248-edge-aware-surface-rendering-for-neural-sdfs.md)
Handles geometric discontinuities and silhouettes in neural SDFs by reparameterizing edge points for back-propagation, allowing topology changes.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Captures complex view-dependent effects and material properties without explicit BRDF parameterization [S1]. Integrates seamlessly with differentiable rendering frameworks for joint optimization of geometry and appearance [S1].
*   **Limitations:** Computationally expensive during rendering due to MLP evaluation per pixel [S1].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Neural Surface Rendering was introduced in the context of surface reconstruction from multi-view images within the Sur$^2$f framework [S1]. It leverages MLP-based neural shaders to approximate PBR, building upon prior neural implicit representations that model density as a transformed function of the implicit SDF [S1]. The method is used within differentiable rendering pipelines to jointly optimize scene geometry and appearance from calibrated RGB observations [S1].

## Sources
[S1] Sur$^2$f: A Hybrid Representation for High-Quality and Efficient Surface Reconstruction from Multi-view Images, https://doi.org/10.1007/978-3-031-73027-6_1, fetched 2026-10-26
