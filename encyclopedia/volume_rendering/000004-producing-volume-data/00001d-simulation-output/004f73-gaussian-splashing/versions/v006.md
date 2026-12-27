# Gaussian Splashing

Also called: Gaussian Splatting underwater

## Overview
Gaussian Splashing (GSP) is a unified framework that combines 3D Gaussian Splatting (3DGS) with Position-Based Dynamics (PBD) to enable physically accurate simulation and rendering of interacting solids, deformable bodies, and fluids [S4][S5, unofficial]. Unlike vanilla 3DGS, which simplifies light field composition without well-defined appearance properties, GSP enriches Gaussian kernels with material parameters (diffusiveness, specularity, roughness, normals) to handle translucent and specular fluids [S1][S4]. It also extends 3DGS for underwater scenes by incorporating backscatter and attenuation effects directly into the rendering formula using learnable parameters [S2].

## How it works
GSP operates by treating each Gaussian kernel as a discrete physical particle with volume, allowing direct simulation within the rendering pipeline [S1][S3, unofficial]. The method integrates PBD for dynamics and physically based rendering (PBR) for appearance [S5, unofficial].

### Inputs and Outputs
*   **Inputs**: Initial 3DGS scene (positions, covariances, opacities, colors), camera poses, and optionally depth maps or segmentation masks for object selection [S4].
*   **Outputs**: Rendered images with dynamic fluid/solid interactions and physically accurate surface reflections [S4].

### Data Structures
Each Gaussian kernel $i$ is augmented with additional fields beyond standard 3DGS [G]:
1.  **Position** $\mathbf{p}_i$: 3D vector. [G]
2.  **Covariance** $\mathbf{\Sigma}_i$: 3x3 matrix (or quaternion/scale representation). [G]
3.  **Opacity** $\alpha_i$: Scalar. [G]
4.  **Color** $\mathbf{c}_i$: Vector (e.g., spherical harmonics coefficients). [G]
5.  **Normal** $\mathbf{n}_i$: 3D vector, aligned with the surface normal [S4][S5, unofficial].
6.  **Material Parameters**: Diffusiveness, specularity, roughness [S1].
7.  **PBD State**: Mass, velocity, and constraints for simulation [S4].

### Steps
1.  **Reconstruction and Disentanglement**: Reconstruct surfaces and disentangle objects for active simulation using a mesh-based simulation framework. Gaussians are attached to the meshes for texture rendering [S1][S3, unofficial].
2.  **Normal Alignment**: Apply the normal $\mathbf{n}_i$ to each Gaussian kernel to align it with the surface normal. This refines the PBD simulation and eliminates spiky noises arising from rotational deformation in solids [S4][S5, unofficial].
    *   For solid objects, an anisotropy loss is used during 3DGS training to cap the stretching ratio [S4].
    *   For fluid kernels near the surface, the normal is approximated based on surface tension [S4].
    *   For scattered fluid droplets, normal information is estimated using a depth volume rendered via the current camera pose [S4].
3.  **Simulation (PBD)**: Perform physical simulations using Position-Based Fluids (PBD) [S3, unofficial]. The framework handles two-way coupling dynamics between rigid objects, deformable bodies, and fluids [S4].
4.  **Rendering**: Render the scene using the enriched Gaussian kernels [S4].
    *   **Standard/Underwater Rendering**: For underwater scenes, the rendering equation incorporates backscatter and attenuation [S2]:
        $$ C_{uw} = \sum_{i=1}^M c_i \alpha_i T_i e^{-B_d z} + B_\infty (1 - e^{-B_b z}) $$
        where $T_i \triangleq \prod_{j=0}^{i-1} (1 - \alpha_j)$, $z$ is the scene depth, and $B_d, B_\infty, B_b$ are learnable parameters [S2].
    *   **Physically Based Rendering**: For general fluid/solid interactions, PBR is integrated to augment dynamic surface reflections [S4][S5, unofficial].
5.  **Scene Editing (Optional)**: Augment the system with an image-space segmentation module to select objects of interest. Exploit generative AI to fill missing pixels for physics-based scene editing [S4].

### Parameters
*   **$B_d$**: Direct attenuation parameter. Approximates the linear dependency of the wavelength-dependent attenuation coefficient $\beta_d(v_d)$ on depth $z$ ($B_d \cdot z \approx \beta_d(v_d) \cdot z$). Learnable [S2].
*   **$B_\infty$**: Backscatter color at infinity. Learnable [S2].
*   **$B_b$**: Backscatter attenuation parameter. Approximates the constant $\beta_b(v_b)$. Learnable, bounded in $[0, 5]$ [S2].
*   **Kernel Counts**: In the cited example, 334,815 solid Gaussian kernels and 280,000 fluid Gaussian kernels were used [S4].

### Edge Cases and Pitfalls
*   **Rotational Deformation**: Vanilla 3DGS suffers from spiky noises due to rotational deformation in solids. GSP mitigates this via normal alignment and anisotropy loss [S4].
*   **Fluid Appearance**: Vanilla 3DGS lacks well-defined appearance properties for translucent/specular fluids. GSP addresses this by enriching Gaussians with material parameters [S4].
*   **Normal Estimation**: Estimating normals for scattered fluid droplets requires depth volume rendering, which may be computationally expensive or noisy [S4].

## Operating characteristics
*   **Complexity**: Not given in the sources.
*   **Performance**: Not given in the sources.
*   **Strengths**: Unified framework for solids, deformable bodies, and fluids; physically accurate surface reflections; handles underwater attenuation [S4][S5, unofficial].
*   **Limitations**: Requires careful engineering to overcome vanilla 3DGS limitations; normal estimation for droplets can be complex [S4].
*   **When to use**: When realistic interaction between solids and fluids is required in novel views, or underwater scene rendering [S4].
*   **When not to use**: When simple light field composition without physical dynamics is sufficient [S4].

## Background
Gaussian Splashing was introduced as a unified framework combining 3DGS and PBD [S4]. It builds upon GaussianShader to enrich Gaussians with material parameters [S1][S3, unofficial]. The method was developed to enable realistic interactions between solid objects and fluids in novel views, handling deformable bodies, rigid objects, and fluids [S4]. It was presented at CVPR 2025 [S4].

## Subtopics

### Underwater 3DGS
Extends 3DGS for underwater scenes by incorporating backscatter and attenuation effects directly into the rendering formula using learnable parameters [S2]. Choose when rendering underwater scenes. [Gaussian Splatting underwater](17620-gaussian-splatting-underwater.md)

### GaussianShader
Enriches Gaussians with material parameters such as diffusiveness, specularity, roughness, and normals to handle specular and reflective objects [S1]. Choose when physically based rendering of surfaces is needed [S5, unofficial]. GaussianShader

### Position-Based Dynamics (PBD)
A physics simulation method that treats particles as discrete entities with volume, allowing direct simulation within the rendering pipeline [S1][S3, unofficial]. Choose when real-time physical simulation of fluids and solids is required [S3, unofficial]. [PBD](17622-pbd.md)

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] Gaussian splashing enables direct volumetric rendering underwater, https://doi.org/10.1038/s41598-026-56917-4, fetched 2026-10-27
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S4] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
[S5] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
