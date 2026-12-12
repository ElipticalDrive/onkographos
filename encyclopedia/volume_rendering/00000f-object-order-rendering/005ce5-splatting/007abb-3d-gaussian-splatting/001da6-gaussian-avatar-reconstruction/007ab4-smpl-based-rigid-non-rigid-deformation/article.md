# SMPL-based rigid/non-rigid deformation

## Overview
This method reconstructs animatable human avatars by anchoring 3D Gaussians to a parametric body model (SMPL) in a canonical rest pose and deforming them to target poses using Linear Blend Skinning (LBS) and residual non-rigid offsets [G]. It differs from sibling methods like [UV-based motion parameterization](11653-uv-based-motion-parameterization.md) by operating in 3D canonical space with explicit geometric priors rather than 2D texture space, and from [Skeleton Representation for Articulated NeRF](17005-skeleton-representation-for-articulated-nerf.md) by using Gaussian primitives for real-time differentiable rendering instead of volumetric ray marching [G].

## Shared principles
Builds on the differentiable rendering and loss formulation principles of [Learning and Training Methods](9068-learning-and-training-methods.md) [G].

**Parametric Anchoring:**
Gaussians are initialized on the surface of a parametric mesh (e.g., SMPL, FLAME) in a canonical rest pose [G]. Each Gaussian $i$ is associated with a specific triangle $t$ or vertex of the mesh [G].

**Deformation Pipeline:**
To animate the avatar, Gaussians are deformed from the canonical pose to a target pose $\theta$ and expression $\beta$ [G].
1.  **Rigid Deformation:** The canonical position $\mathbf{p}_i$ is transformed using Linear Blend Skinning (LBS):
    $$ \mathbf{p}_{rigid} = \sum_{j=1}^{N_{bones}} w_{i,j} \mathbf{T}_j(\theta) \mathbf{p}_i $$
    where $w_{i,j}$ are skinning weights and $\mathbf{T}_j(\theta)$ are bone transformation matrices [G].
2.  **Non-Rigid Deformation:** A residual offset $\Delta \mathbf{p}$ is predicted by a deformation network (e.g., MLP) conditioned on pose and/or canonical position [G]. The final position is:
    $$ \mathbf{p}'_i = \mathbf{p}_{rigid} + \Delta \mathbf{p} $$
    Some methods predict parameters directly via a feedforward network, implicitly handling deformation [G].
3.  **Covariance Update:** The covariance matrix $\Sigma_i$ is transformed using the Jacobian $J$ of the deformation map with respect to the canonical position:
    $$ \Sigma'_i = J \Sigma_i J^T + \sigma^2 I $$
    where $\sigma^2 I$ is a small regularization term to ensure positive definiteness [G]. The Jacobian $J$ includes contributions from both LBS and the non-rigid deformation network [G].

**Differentiable Rendering:**
The deformed Gaussians are rendered using differentiable 3D Gaussian Splatting [G]. Gradients are computed from the rendered image to the Gaussian parameters and network weights [G].

**Loss Function:**
Training minimizes a combination of photometric and perceptual losses [G]:
$$ \mathcal{L} = \mathcal{L}_{L1} + \lambda \mathcal{L}_{MS-SSIM} $$
where $\mathcal{L}_{L1}$ is the L1 loss between rendered and ground truth images, and $\mathcal{L}_{MS-SSIM}$ is the multi-scale structural similarity loss [G].

## Subtopics

### [UV-based motion parameterization](11653-uv-based-motion-parameterization.md)
UV-based motion parameterization models dynamic human motion by reparameterizing 3D space-time query points into a lower-dimensional 2D surface-time domain. It solves the high-dimensional motion field learning problem by exploiting the prior that human deformation occurs primarily at the surface level, distinguishing it from volumetric space-time parameterizations.

### [Full-body Avatar Modeling](11805-full-body-avatar-modeling.md)
Full-body Avatar Modeling anchors 3D Gaussians in a canonical space and deforms them via parametric body models (e.g., SMPL) or cage-based rigging to model dynamic human motions. It solves the problem of animating static Gaussian representations by transforming points from a canonical space to an observation (posed) space [G]. Unlike methods that rely on pose blend shapes or template vertex deformation, this approach employs a hybrid deformation strategy: linear blend skinning handles rigid skeletal transformations, while pose-conditioned deformation fields account for secondary non-rigid effects.

### [Skeleton Representation for Articulated NeRF](17005-skeleton-representation-for-articulated-nerf.md)
Skeleton Representation for Articulated NeRF encodes human shape and pose using a kinematic skeleton structure to model dynamic articulated motion within a Neural Radiance Field (NeRF). It solves the problem of generalizing radiance fields to novel poses by explicitly incorporating domain knowledge of body part connectivity and transformation. Unlike methods that rely on parametric surface models like SMPL for initialization, this representation is equivalent to SMPL’s kinematic structure but without the surface mesh, allowing it to be initialized with any skeleton pose estimator. It sets itself apart from sibling methods by using the skeleton to regularize deformation field learning and by transforming query locations relative to the skeleton before determining color and opacity[20672-neural-skinning-via-blend-weight-field.md].

### PortraitGen
A method focusing on editing efficiency and rendering quality for portraits [S1]. It embeds the 3D Gaussian field on the surface of SMPL-X [159] for spatial and temporal consistency, and utilizes a Neural Gaussian Texture mechanism to obtain a 3D Gaussian feature field for high-quality rendering [S1]. It employs an iterative dataset update strategy for portrait editing, incorporates expression similarity guidance, and uses a face-aware module to maintain facial structure and expression accuracy [S1].

### Skinning Weight Regularization via SMPL Proximity
Regularization applied to LBS weights $W$ to prevent artifacts with unseen poses by aligning predicted weights with those obtained from SMPL using an $\ell_2$ loss [S2]. For individual Gaussians $\mathbf{p}_i$, it retrieves their $k=6$ nearest vertices on the SMPL mesh [S2]. The distance-weighted average $\hat{\mathbf{W}}_i$ is calculated as $\hat{\mathbf{W}}_i = \sum_{j \in \mathcal{N}_i} \frac{\omega_j}{\omega} \mathbf{W}_j$, where $\omega_j = \exp\left(-\frac{\|\mathbf{p}_i - \mathbf{p}_j\| \|\mathbf{W}_i - \mathbf{W}_j\|}{2\sigma^2}\right)$ and $\omega = \sum_{j \in \mathcal{N}_i} \omega_j$, with $\mathcal{N}_i$ being the set of $k$ nearest neighbors [S2]. The implementation uses the efficient CUDA $k$-nn of the PyTorch3D library [S2]. Points around joint intersections can yield ambiguous $k$-nn results, leading to artifacts if SMPL weights are used directly without learning [S2].

### Rig3DGS
Employs a learnable deformation to provide stability and generalization to novel expressions, head poses, and viewing directions [S3, unofficial]. It achieves controllable portraits on portable devices [S3, unofficial].

### Spatial-temporal Texture Completion
A method to generate a texture-completed proxy in canonical human space to resolve severe artifacts caused by missing texture due to occlusion in free-viewpoint rendering [S4]. It uses non-rigid deformation to register an up-sampled SMPL model (41330 vertices) with captured human meshes [S4]. For each point on the proxy, it finds the nearest visible points across all views and frames, assigns an interpolation color, and generates a canonical human space with fused texture [S4]. It renders the texture-completed image for occluded human parts in novel views and blends it with neural rendering results [S4]. The SMPL model vertex count is 41330 [S4].

### Mesh-guided Simulation
Applies physics-based priors (soft-body, ARAP, SMPL) to the reconstructed mesh to produce a new guide mesh [S5, unofficial]. Mesh-adsorbed Gaussians are inherited (adsorbed to their corresponding facets) from the previous state [S5, unofficial]. It uses MPE-Net, RMD-Net, and RGD-Net to yield Final Deformed Gaussians from the new guide mesh and inherited Gaussians [S5, unofficial]. The Final Deformed Gaussians are rendered to generate the final image [S5, unofficial]. Offsets $\Delta v$ calculated by RMD-Net are applied directly to the vertices $v$ of the guide mesh to obtain the optimized deformed mesh [S5, unofficial].

### Pose transformation matrix derivation
Represents the human skeleton as joint locations and relative rotations to compute a transformation matrix that maps geometry from a canonical pose to a target pose [S6]. The transformation matrix is $G_k = A_k(J, \theta_t) A_k(J, \theta_c)^{-1}$ [S6]. $K$ is the number of body parts/joints, with a default value of 24 for the SMPL skeleton [S6]. $\theta$ is a vector of relative rotations $\theta \in \mathbb{R}^{3(K+1)\times 1} = [\omega_0^T, \dots, \omega_K^T]$ using axis-angle representation [S6]. $R(\omega_i)$ is a $3\times 3$ rotation matrix converted from axis-angle vector $\omega_i$ via the Rodrigues formula [S6]. $j_i$ is the 3D center coordinate of the $i$-th joint [S6]. $P(k)$ is the ordered set of parent joints of joint $k$ [S6].

### ICON
Infer SMPL parameters and simultaneously estimate front-view and back-view normal maps using the SMPL model [S7]. It infers the SDF for observable and unobservable points using the estimated normal maps [S7]. It iteratively improves the SMPL estimation, using the learned normal map to guide the refinement process [S7]. It uses SMPL as a geometric prior for human body shape and pose [S7].

### Mesh Pose Embedding Network
A network that extracts pose information from a coarse guide mesh to replace timestamp-based temporal cues, enabling simulation without temporal input [S5, unofficial]. Input preparation samples handle vertices $H$ and their normals $N$ using Poisson disk sampling [62] to uniformly sample points, then maps them to mesh vertices using $k$-nearest neighbors (KNN) [S5, unofficial]. The output is $E_M, E_V = \text{MPE}(H, N)$, where $E_M$ encodes mesh pose and $E_V$ encodes vertex-specific deformations [S5, unofficial].

## Background

## Sources
[S1] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S2] HUGS: Human Gaussian Splats, https://doi.org/10.1109/cvpr52733.2024.00055, fetched 2026-10-26
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S4] Neural Free-Viewpoint Performance Rendering under Complex Human-object Interactions, https://doi.org/10.1145/3474085.3475442, fetched 2026-10-29
[S5] Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting, https://doi.org/10.48550/arXiv.2406.01593, fetched 2026-10-30 (unofficial)
[S6] Animatable Neural Radiance Fields for Modeling Dynamic Human Bodies, https://doi.org/10.1109/iccv48922.2021.01405, fetched 2026-10-26
[S7] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
