# Hybrid Volume-Mesh Representation

Also called: VMesh

## Overview
VMesh is a hybrid representation that depicts an object using a textured triangular mesh for primary geometry and an auxiliary sparse volume to capture subtle, thin structures that are difficult to represent with polygons alone [S1]. It solves the trade-off between the editing efficiency and compact storage of mesh-based assets and the high-fidelity detail representation of volumetric methods [S1]. Unlike methods that use a mesh only for guidance while relying on volume rendering for appearance, VMesh uses the mesh and volume to represent separate geometries, allowing the mesh to be directly rendered for efficient real-time synthesis [S1].

## How it works
VMesh is trained from multi-view images through a three-stage pipeline: a contiguous implicit stage, a mesh optimization stage, and a discretization stage [S1].

**Inputs and Outputs:**
* **Input:** A set of multi-view images of an object [S1].
* **Output:** A triangular mesh with texture maps (diffuse color, specular tint, metallic property) and a sparse volume (voxel grid) containing density and basis function weights [S1].

**Data Structures:**
1. **Implicit Fields (Training):**
    * Signed Distance Field (SDF) $f_{sdf}$: A neural network outputting a scalar distance value $d$ for any point $\mathbf{x}$ [S1].
    * Density Field $\sigma$: A neural network outputting volume density $\sigma$ for any point $\mathbf{x}$ [S1].
    * Color Network: Outputs diffuse color $\mathbf{c}_d$, specular tint $\mathbf{s}$, metallic property $m$, and basis weights $\mathbf{w}$ for any point $\mathbf{x}$ and viewing direction [S1].
2. **Explicit Storage (Rendering):**
    * **Mesh:** A triangular mesh with per-vertex attributes: diffuse color $\mathbf{c}_d$, specular tint $\mathbf{s}$, metallic property $m$, and basis weights $\mathbf{w}$ [S1].
    * **Sparse Volume:** A sparse voxel grid storing density $\sigma_{vol}$ and basis weights $\mathbf{w}_{vol}$ for active voxels [S1].
    * **Look-up Tables (LUTs):** Discretized basis specular colors $\{\mathbf{c}_{s1}, \dots, \mathbf{c}_{sN}\}$ and attenuation factors $A(\theta, m)$ [S1].

**Algorithm Steps:**

1. **Contiguous Stage (Implicit Optimization):**
    Initialize neural networks for $f_{sdf}$, $\sigma$, and color properties [G]. For each camera ray $\mathbf{x}(t) = \mathbf{o} + t\mathbf{d}$, sample points $t_i$ [G].
    * Compute SDF value $d_i = f_{sdf}(\mathbf{x}(t_i))$ [S1].
    * Compute volume density $\sigma_i = \sigma(\mathbf{x}(t_i))$ [S1].
    * Convert SDF to surface opacity $\alpha_{surf}$ using a scene-wise learnable parameter $s$:
        $$ \Phi_s(x) = (1 + e^{-sx})^{-1} $$
        $$ \alpha_i = \max\left(\frac{\Phi_s(d_i) - \Phi_s(d_{i+1})}{\Phi_s(d_i)}, 0\right) $$
        where $d_i$ and $d_{i+1}$ are signed distance values at consecutive sample points [S1].
    * Compute volume opacity $\alpha_{vol}$ from $\sigma_i$ using standard volume rendering discretization [S1].
    * Combine densities and opacities for the hybrid field:
        $$ \sigma_{hyb} = \sigma_{surf} + \sigma_{vol} $$
        $$ \alpha_{hyb} = 1 - (1 - \alpha_{surf})(1 - \alpha_{vol}) $$
        where $\alpha_{surf}$ is derived from $d$ via $\Phi_s$ and $\alpha_{vol}$ from $\sigma$ [S1].
    * Compute normals $\mathbf{n} = \nabla f_{sdf}(\mathbf{x})$ [S1].
    * Compute reflected ray direction $\omega_r = 2(\omega_o \cdot \mathbf{n}) - \omega_o$, where $\omega_o$ is the viewing direction [S1].
    * Predict color components: diffuse $\mathbf{c}_d$, specular tint $\mathbf{s}$, metallic $m$, and basis weights $\mathbf{w}$ [S1].
    * Compute specular color $\mathbf{c}_s(\omega_r)$ as a weighted sum of learned basis functions:
        $$ \mathbf{c}_s(\omega_r) = \sum_{i=1}^{N} w_i \mathbf{c}_{si} $$
        where $\{\mathbf{c}_{s1}, \dots, \mathbf{c}_{sN}\}$ are base specular colors and $\mathbf{w}$ are point-specific weights [S1].
    * Compute attenuation $A(\theta, m)$ based on incident angle $\theta$ and metallic property $m$ [S1].
    * Compute final color $\mathbf{c}$:
        $$ \mathbf{c} = \gamma (\mathbf{c}_d + \mathbf{s} \odot A(\theta, m)\mathbf{c}_s(\hat{\omega}_r)) $$
        where $\gamma$ is tone-mapping, $\odot$ is element-wise multiplication, and $\hat{\omega}_r$ is the normalized reflected direction [S1].
    * Render hybrid color $\hat{\mathbf{C}}_{hyb}$ and surface-only color $\hat{\mathbf{C}}_{surf}$ using volume rendering integration with $\alpha_{hyb}$ and $\alpha_{surf}$ respectively [S1].
    * Minimize losses:
        * Photometric loss on both hybrid and surface-only rendered colors to prioritize surface usage [S1].
        * Eikonal loss: $L_{eik} = \sum_i (\|\nabla f_{sdf}(\mathbf{x}(t_i))\| - 1)^2$ [S1].
        * Mask loss: $L_{mask} = BCE(\hat{M}, M)$, where $\hat{M} = \sum_i \omega_i$ is estimated opacity and $M$ is ground truth mask [S1].
        * Normal smoothness loss: $L_{norm} = 1 - \hat{\mathbf{n}} \cdot \mathbf{n}$, where $\hat{\mathbf{n}}$ is a predicted normal and $\mathbf{n}$ is the analytic normal [S1].
        * Sparsity loss on volume densities to encourage volume sparsity [S1].

2. **Mesh Optimization Stage:**
    Extract the isosurface of the optimized $f_{sdf}$ to generate a triangular mesh [S1]. Transfer the learned color properties ($\mathbf{c}_d, \mathbf{s}, m, \mathbf{w}$) from the implicit field to the mesh vertices via quality-preserving quantization steps [S1].

3. **Discretization Stage:**
    * Convert the implicit density field $\sigma$ into a sparse voxel grid [S1].
    * Discretize the basis specular colors $\{\mathbf{c}_{si}\}$ and attenuation function $A(\theta, m)$ into Look-up Tables (LUTs) for real-time rendering [S1].
    * The final representation consists of the textured mesh and the sparse volume, both obtained from the implicit signed distance-density field [S1].

**Rendering:**
To render a frame, raymarch through the sparse volume to compute volume contributions, and rasterize the mesh for surface contributions [G]. The total color is the sum of the mesh color and the volume color, weighted by their respective transmittances [G].

**Parameters:**
* $s$: A scene-wise learnable parameter in the Sigmoid function $\Phi_s$, controlling the uncertainty of the surface. $1/s=0$ is equivalent to surface rendering [S1].
* $N$: Number of basis functions for specular color [S1].
* $\lambda$: Sparsity regularization coefficient [S1].

**Edge Cases and Pitfalls:**
* **Precision:** The Sigmoid conversion from SDF to opacity requires careful tuning of $s$; incorrect values may lead to overly thick or thin surfaces [S1].
* **Boundaries:** Points outside the defined storage domain (mesh bounds or voxel grid) must be handled, typically by assuming zero density/color [G].
* **Degenerate Input:** Empty regions in the scene result in sparse volume storage; efficient sparse data structures are required to avoid memory bloat [S1].

## Operating characteristics
* **Time Complexity:** Real-time rendering. VMesh renders at 2K 60FPS on common consumer devices [S1].
* **Memory Complexity:** Compact storage. Occupies moderate disk space (<50MB) [S1].
* **Measured Performance:** Achieves comparable view synthesis quality to existing real-time NeRF variants on the NeRF-Synthetic dataset [S1].
* **Strengths:** Efficient rendering, compact storage, easy editing, ability to represent subtle geometric structures (thin structures) and view-dependent effects [S1].
* **Limitations:** Requires multi-view images for training; does not assume a strict physically-based rendering model, which may limit physical accuracy compared to PBR methods [S1].
* **When to use:** Real-time immersive applications, view synthesis on consumer devices, scenarios requiring editable assets [S1].
* **When not to use:** When single-view images are the only input available [S1].

## Background
VMesh was introduced by Guo et al. in 2023 [S1]. It draws inspiration from implicit neural surface reconstruction methods like NeuS, which convert signed distance values to volume densities [S1]. The method aims to combine the advantages of mesh-based assets (efficient rendering, compact storage, easy editing) with the representational power of volumetric methods for subtle structures [S1]. It is implemented with a WebGL2 renderer for real-time rendering in modern web browsers [S1].

## Sources
[S1] VMesh: Hybrid Volume-Mesh Representation for Efficient View Synthesis, https://core.ac.uk/download/560406650.pdf, fetched 2026-10-27
