# Sur2f
## Overview
Sur$$^{2}$$f is a hybrid representation for multi-view surface reconstruction that learns two parallel streams: an implicit signed distance field (SDF) and an explicit surrogate surface mesh [S1]. It solves the problem of balancing the robustness of implicit volume rendering with the efficiency of explicit surface rendering by unifying them through a shared neural shader [S1]. Unlike pure implicit methods, it maintains an explicit mesh to guide sampling, and unlike pure explicit methods, it uses an implicit field to ensure topological consistency and synchronization [S1]. It builds on the image-order rendering and isosurface detection principles of [Isosurface and first-hit ray casting](20-isosurface-and-first-hit-ray-casting.md) [G].
## How it works
Sur$$^{2}$$f reconstructs a 3D surface from a set of multi-view images by optimizing a synchronized pair of representations: an implicit SDF and an explicit surrogate mesh [S1].

**Inputs and Outputs**
*   **Inputs:** A set of $M$ multi-view images $\{I_m\}_{m=1}^M$ with known camera poses [S1].
*   **Outputs:** An implicit SDF function $f(\boldsymbol{x}; \theta)$ and an explicit surrogate mesh $\hat{\mathcal{S}} = \{\hat{\mathcal{V}}, \hat{\mathcal{F}}\}$ [S1]. At inference, a final mesh $\mathcal{S}$ is extracted from $f$ using marching cubes [S1].

**Data Structures**
1.  **Implicit SDF ($f$):** A continuous function parameterized by a neural network with weights $\theta$ [S1]. It maps a 3D point $\boldsymbol{x} \in \mathbb{R}^3$ to a scalar value $f(\boldsymbol{x})$ [S1]. Convention: $f(\boldsymbol{x}) < 0$ inside the surface, $f(\boldsymbol{x}) > 0$ outside, and $f(\boldsymbol{x}) = 0$ on the surface [S1]. The zero-level set defines the target surface $\mathcal{S} = \{\boldsymbol{x} \in \mathbb{R}^3 \mid f(\boldsymbol{x}) = 0\}$ [S1].
2.  **Explicit Surrogate Mesh ($\hat{\mathcal{S}}$):** Defined by a set of vertices $\hat{\mathcal{V}}$ and a fixed connectivity topology $\hat{\mathcal{F}}$ (faces) [S1]. The vertices are deformable [S1].
3.  **Neural Shader:** A shared parameterized function that predicts color and other photometric properties given geometric inputs (normals, positions) [S1].

**Algorithm Steps**
1.  **Initialization:** Initialize the neural network parameters $\theta$ for the SDF $f$ and the initial vertex positions $\hat{\mathcal{V}}$ for the surrogate mesh $\hat{\mathcal{S}}$ [S1].
2.  **Synchronization (Deformation):** Drive the deformation of the surrogate mesh vertices $\hat{\mathcal{V}}$ using functions induced from the current implicit SDF $f$ [S1]. This ensures the explicit mesh stays synchronized with the implicit field [S1]. [G] Typically, this involves computing the gradient $\nabla f$ at vertex positions to define normals or displacing vertices along the normal direction by a small offset to maintain proximity to the zero-level set.
3.  **Surface-Guided Volume Sampling:** Use the synchronized surrogate mesh $\hat{\mathcal{S}}$ to guide the sampling of points along rays for the implicit stream [S1]. Rays are sampled densely near the surface defined by $\hat{\mathcal{S}}$ and sparsely elsewhere, improving sampling efficiency per ray compared to uniform sampling [S1].
4.  **Implicit Stream Rendering (Volume):** Perform SDF-induced volume rendering on the implicit field $f$ using the sampled points [S1]. Compute the accumulated color and opacity along each ray based on the SDF values [S1]. Render the result to generate a synthetic view [S1].
5.  **Explicit Stream Rendering (Surface):** Perform differentiable surface rendering on the explicit surrogate mesh $\hat{\mathcal{S}}$ [S1]. Rasterize or ray-march the mesh $\hat{\mathcal{S}}$ to generate a synthetic view [S1].
6.  **Shared Shading:** Apply the shared neural shader to both the volume-rendered output of the implicit stream and the surface-rendered output of the explicit stream [S1]. The shader takes geometric attributes (e.g., normals from $f$ or $\hat{\mathcal{S}}$, positions) and predicts the final pixel color [S1]. Sharing the shader parameters forces both representations to converge to the same underlying surface appearance and geometry [S1].
7.  **Loss Computation and Optimization:** Compute the loss between the rendered images and the observed multi-view images $\{I_m\}$ [S1]. Update $\theta$ (SDF weights) and $\hat{\mathcal{V}}$ (mesh vertices) via gradient descent [S1]. The loss supervises both streams simultaneously, with the shared shader ensuring consistency [S1].
8.  **Inference:** After convergence, extract the final mesh $\mathcal{S}$ from the learned SDF $f$ using marching cubes [S1]. Render $\mathcal{S}$ using the learned neural shader for photorealistic output [S1].

**Formulas**
*   **SDF Definition:** $f(\boldsymbol{x}; \theta)$ is the implicit function [S1].
*   **Surface:** $\mathcal{S} = \{\boldsymbol{x} \in \mathbb{R}^3 \mid f(\boldsymbol{x}) = 0\}$ [S1].
*   **Surrogate Mesh:** $\hat{\mathcal{S}} = \{\hat{\mathcal{V}}, \hat{\mathcal{F}}\}$ [S1].
*   **Distance:** $|f(\boldsymbol{x})|$ assigns the distance to the surface $\mathcal{S}$ [S1].

**Parameters**
*   Number of views $M$: Not given in the sources [S1].
*   Network architecture for $f$: Not given in the sources [S1].
*   Mesh topology $\hat{\mathcal{F}}$: Not given in the sources [S1].

**Edge Cases and Pitfalls**
*   **Synchronization Failure:** If the deformation of $\hat{\mathcal{S}}$ is not properly driven by $f$, the two streams may diverge, leading to inconsistent geometry [S1].
*   **Sampling Efficiency:** The benefit of surface-guided sampling relies on $\hat{\mathcal{S}}$ being a good approximation of the true surface; poor synchronization reduces this benefit [S1].
## Subtopics

### [Volumetric Surfaces](23524-volumetric-surfaces.md)
Volumetric Surfaces is a real-time view synthesis method that represents objects as semi-transparent multi-layer meshes rendered in a fixed order. It differs from Sur$$^{2}$$f by using fixed-order layer rendering rather than learning a synchronized implicit/explicit pair, and it focuses on view synthesis rather than reconstruction from multi-view images. Choose it when modeling fuzzy geometries efficiently without empty-space skipping or primitive sorting overhead.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Sur$$^{2}$$f outperforms existing reconstruction methods and surface representations, including hybrid ones, in terms of both recovery quality and recovery efficiency [S1].
*   **Scaling:** Surface-guided volume sampling greatly improves sampling efficiency per ray as the surrogate mesh converges [S1].
*   **Strengths:** Combines the merits of implicit fields (robustness, continuous definition) and explicit meshes (efficiency, compatibility with graphics pipelines) [S1]. The shared neural shader promotes convergence to the same surface [S1].
*   **Limitations:** Requires maintaining and synchronizing two representations, increasing implementation complexity compared to single-stream methods [S1].
*   **When to use:** Multi-view surface reconstruction where high-quality and efficient recovery are required [S1].
*   **When not to use:** Real-time view synthesis of fuzzy geometries where fixed-order layer rendering is sufficient (use Volumetric Surfaces instead) [S1].
## Background
Sur$$^{2}$$f was proposed as a new hybrid representation for surface reconstruction from multi-view images [S1]. It addresses the limitations of existing methods that rely solely on either implicit fields (using volume rendering) or explicit meshes (using surface rendering) [S1]. The method was introduced in the paper "Sur$$^{2}$$f: A Hybrid Representation for High-Quality and Efficient Surface Reconstruction from Multi-view Images" [S1].
## Sources
[S1] Sur$$^{2}$$f: A Hybrid Representation for High-Quality and Efficient Surface Reconstruction from Multi-view Images, https://doi.org/10.1007/978-3-031-73027-6_1, fetched 2026-10-26
