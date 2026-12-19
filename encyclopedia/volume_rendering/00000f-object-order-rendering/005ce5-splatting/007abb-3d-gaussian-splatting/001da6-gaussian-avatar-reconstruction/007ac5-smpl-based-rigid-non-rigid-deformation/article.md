# SMPL-based rigid/non-rigid deformation
## Overview
This family of methods integrates the SMPL parametric human body model with 3D Gaussian Splatting to reconstruct animatable digital humans from video [G]. It solves the problem of generalizing 3D Gaussian representations to novel poses by anchoring Gaussians to a parametric mesh, thereby enforcing anatomical plausibility and enabling efficient pose-dependent deformation [G]. It is distinguished from sibling methods like [UV-based motion parameterization](11653-uv-based-motion-parameterization.md) by its explicit reliance on the SMPL skeleton and skinning weights for rigid transformation, and from [Full-body Avatar Modeling](11805-full-body-avatar-modeling.md) by its specific focus on the Gaussian-SMPL coupling mechanism rather than general neural radiance fields [G].
## Shared principles
The family shares a core mechanism where 3D Gaussians are initialized on a parametric mesh (SMPL or SMPL-X) in a canonical rest pose and deformed to target poses using rigid and non-rigid transformations [G].

**Parametric Anchoring:**
Gaussians are initialized on the surface of the parametric mesh in a canonical T-pose [G]. Each Gaussian $i$ is associated with a specific triangle $t$ or vertex of the mesh [G]. This association allows the Gaussians to inherit the mesh's topological structure [G].

**Deformation Pipeline:**
To animate the avatar, Gaussians are deformed from the canonical pose to a target pose $\theta$ and expression $\beta$ [G].
1. **Rigid Deformation:** The canonical position $\mathbf{p}_i$ is transformed using Linear Blend Skinning (LBS):
$$ \mathbf{p}_{rigid} = \sum_{j=1}^{N_{bones}} w_{i,j} \mathbf{T}_j(\theta) \mathbf{p}_i $$
where $w_{i,j}$ are skinning weights and $\mathbf{T}_j(\theta)$ are bone transformation matrices [G].
2. **Non-Rigid Deformation:** A residual offset $\Delta \mathbf{p}$ is predicted by a deformation network (e.g., MLP) conditioned on pose and/or canonical position [G]. The final position is:
$$ \mathbf{p}'_i = \mathbf{p}_{rigid} + \Delta \mathbf{p} $$
Some methods predict parameters directly via a feedforward network, implicitly handling deformation [G].
3. **Covariance Update:** The covariance matrix $\Sigma_i$ is transformed using the Jacobian $J$ of the deformation map with respect to the canonical position:
$$ \Sigma'_i = J \Sigma_i J^T + \sigma^2 I $$
where $\sigma^2 I$ is a small regularization term to ensure positive definiteness [G]. The Jacobian $J$ includes contributions from both LBS and the non-rigid deformation network [G].

**Differentiable Rendering:**
The deformed Gaussians are rendered using differentiable 3D Gaussian Splatting [G]. Gradients are computed from the rendered image to the Gaussian parameters and network weights [G].

**Loss Function:**
Training minimizes a combination of photometric and perceptual losses [G]:
$$ \mathcal{L} = \mathcal{L}_{L1} + \lambda \mathcal{L}_{MS-SSIM} $$
where $\mathcal{L}_{L1}$ is the L1 loss between rendered and ground truth images, and $\mathcal{L}_{MS-SSIM}$ is the multi-scale structural similarity loss [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def deform_gaussians(canonical_gaussians, smpl_bone_transforms, skinning_weights, deform_network, pose):
    """
    Deforms canonical 3D Gaussians to a target pose using rigid LBS and non-rigid residual.
    canonical_gaussians: list of dicts with 'p' (3,), 'sigma' (3,3), 'alpha', 'c'
    smpl_bone_transforms: list of 4x4 numpy arrays for each bone in pose
    skinning_weights: 2D array (N, N_bones)
    deform_network: callable f(p_can, pose) -> 3D vector
    pose: pose parameters theta
    """
    N = len(canonical_gaussians)
    N_bones = len(smpl_bone_transforms)
    deformed_gaussians = []

    for i in range(N):
        g = canonical_gaussians[i]
        p_can = np.array(g['p'])
        sigma_can = np.array(g['sigma'])

        # 1. Rigid Deformation (LBS)
        p_rigid = np.zeros(3)
        for j in range(N_bones):
            p_rigid += skinning_weights[i, j] * (smpl_bone_transforms[j] @ np.append(p_can, 1.0))[:3]

        # 2. Non-Rigid Deformation
        delta_p = deform_network(p_can, pose)
        p_deformed = p_rigid + delta_p

        # 3. Covariance Update via Jacobian
        eps = 1e-5
        J = np.zeros((3, 3))
        for k in range(3):
            p_plus = p_can.copy()
            p_plus[k] += eps
            p_rigid_plus = np.zeros(3)
            for j in range(N_bones):
                p_rigid_plus += skinning_weights[i, j] * (smpl_bone_transforms[j] @ np.append(p_plus, 1.0))[:3]
            delta_plus = deform_network(p_plus, pose)
            J[:, k] = (p_rigid_plus + delta_plus - p_deformed) / eps
        sigma_deformed = J @ sigma_can @ J.T + 1e-6 * np.eye(3)

        deformed_gaussians.append({
            'p': p_deformed,
            'sigma': sigma_deformed,
            'alpha': g['alpha'],
            'c': g['c']
        })
    return deformed_gaussians
```
## Subtopics

### [UV-based motion parameterization](11653-uv-based-motion-parameterization.md)
UV-based motion parameterization models dynamic human motion by reparameterizing 3D space-time query points into a lower-dimensional 2D surface-time domain [G]. It solves the high-dimensional motion field learning problem by exploiting the prior that human deformation occurs primarily at the surface level, distinguishing it from volumetric space-time parameterizations [G]. Choose this method when high-dimensional motion field learning is computationally prohibitive and surface-level priors are sufficient [G].

### [Full-body Avatar Modeling](11805-full-body-avatar-modeling.md)
Full-body Avatar Modeling anchors 3D Gaussians in a canonical space and deforms them via parametric body models (e.g., SMPL) or cage-based rigging to model dynamic human motions [G]. It solves the problem of animating static Gaussian representations by transforming points from a canonical space to an observation (posed) space [G]. Unlike methods that rely on pose blend shapes or template vertex deformation, this approach employs a hybrid deformation strategy: linear blend skinning handles rigid skeletal transformations, while pose-conditioned deformation fields account for secondary non-rigid effects [G]. Choose this method for animating static Gaussian representations across full-body poses [G].

### [Skinning Weight Regularization via SMPL Proximity](16244-skinning-weight-regularization-via-smpl-proximity.md)
This method applies regularization to Linear Blend Skinning (LBS) weights to prevent visual artifacts when rendering avatars in unseen poses [G]. It solves the problem of insufficient training data by aligning learned Gaussian skinning weights with anatomically plausible weights derived from the SMPL parametric model [G]. Unlike methods that use fixed SMPL weights directly, this approach allows for learnable deformation while constraining the weights to remain close to the SMPL prior, thereby balancing flexibility with structural correctness [G]. Choose this method when training data is insufficient for generalization to novel poses [G].

### [Skeleton Representation for Articulated NeRF](17005-skeleton-representation-for-articulated-nerf.md)
Skeleton Representation for Articulated NeRF encodes human shape and pose using a kinematic skeleton structure to model dynamic articulated motion within a Neural Radiance Field (NeRF) [G]. It solves the problem of generalizing radiance fields to novel poses by explicitly incorporating domain knowledge of body part connectivity and transformation [G]. Unlike methods that rely on parametric surface models like SMPL for initialization, this representation is equivalent to SMPL’s kinematic structure but without the surface mesh, allowing it to be initialized with any skeleton pose estimator [G]. It sets itself apart from sibling methods by using the skeleton to regularize deformation field learning and by transforming query locations relative to the skeleton before determining color and opacity [G]. Choose this method when initializing with arbitrary skeleton pose estimators [G].

### [SMPL-based deformation priors](24530-smpl-based-deformation-priors.md)
SMPL-based deformation priors integrate the SMPL parametric human body model with 3D Gaussian Splatting to reconstruct animatable digital humans from video [G]. This family solves the problem of generalizing 3D Gaussian representations to novel poses by anchoring Gaussians to a parametric mesh, thereby enforcing anatomical plausibility and enabling efficient pose-dependent deformation [G]. It is distinguished from sibling methods like [UV-based motion parameterization](11653-uv-based-motion-parameterization.md) by its explicit reliance on the SMPL skeleton and skinning weights for rigid transformation, and from [Full-body Avatar Modeling](11805-full-body-avatar-modeling.md) by its specific focus on the Gaussian-SMPL coupling mechanism rather than general neural radiance fields [G]. Choose this method for enforcing anatomical plausibility in pose-dependent deformation [G].

### PortraitGen
[S1] Focuses on editing efficiency and rendering quality for portraits. [S1] It embeds the 3D Gaussian field on the surface of SMPL-X for spatial and temporal consistency. [S1] It utilizes a Neural Gaussian Texture mechanism to get a 3D Gaussian feature field for high-quality rendering. [S1] It employs the iterative dataset update strategy for portrait editing. [S1] It incorporates expression similarity guidance. [S1] It uses a face-aware module to maintain facial structure and expression accuracy.

### Rig3DGS
[S2, unofficial] Employs a learnable deformation to provide stability and generalization to novel expressions, head poses, and viewing directions. [S2, unofficial] It achieves controllable portraits on portable devices.

### Spatial-temporal Texture Completion
[S3] Generates a texture-completed proxy in canonical human space to resolve severe artifacts caused by missing texture due to occlusion in free-viewpoint rendering. [S3] It uses non-rigid deformation to register an up-sampled SMPL model (41330 vertices) with the captured human meshes. [S3] For each point on the proxy, it finds the nearest visible points along with all views and all frames, then assigns an interpolation color to this point to generate a canonical human space with fused texture. [S3] It renders the texture-completed image for the occluded part of human in novel view and blends it with the neural rendering results.

### Mesh-guided Simulation
[S4, unofficial] Applies physics-based priors (soft-body, ARAP, SMPL) to the reconstructed mesh to produce a new guide mesh. [S4, unofficial] Mesh-adsorbed Gaussians are inherited (adsorbed to their corresponding facets) from the previous state. [S4, unofficial] MPE-Net, RMD-Net, and RGD-Net yield Final Deformed Gaussians from the new guide mesh and inherited Gaussians. [S4, unofficial] The Final Deformed Gaussians are rendered to generate the final image. [S4, unofficial] Offsets $\Delta v$ calculated by RMD-Net are applied directly to the vertices $v$ of the guide mesh to obtain the optimized deformed mesh.

### Pose transformation matrix derivation
[S5] Represents the human skeleton as joint locations and relative rotations to compute a transformation matrix that maps geometry from a canonical pose to a target pose. [S5] The transformation matrix is $G_k = A_k(J, \theta_t) A_k(J, \theta_c)^{-1}$. [S5] Parameters include $K=24$ body parts/joints, $\theta \in \mathbb{R}^{3(K+1)\times 1}$ as axis-angle relative rotations, $R(\omega_i)$ as the 3×3 rotation matrix via Rodrigues formula, $j_i$ as the 3D center coordinate of the $i$-th joint, and $P(k)$ as the ordered set of parent joints of joint $k$.

### ICON
[S6] Infers SMPL parameters and simultaneously estimates front-view and back-view normal maps using the SMPL model. [S6] It infers the SDF for observable and unobservable points using the estimated normal maps. [S6] It iteratively improves the SMPL estimation, using the learned normal map to guide the refinement process. [S6] It uses SMPL as a geometric prior for human body shape and pose.

### Mesh Pose Embedding Network
[S4, unofficial] Extracts pose information from a coarse guide mesh to replace timestamp-based temporal cues, enabling simulation without temporal input. [S4, unofficial] It samples handle vertices $H$ and their normals $N$ using Poisson disk sampling to uniformly sample points, then maps them to mesh vertices using k-nearest neighbors (KNN). [S4, unofficial] The output is $E_M, E_V = MPE(H, N)$, where $E_M$ encodes mesh pose and $E_V$ encodes vertex-specific deformations.

## Background
The integration of parametric human models like SMPL with neural rendering fields has evolved from early NeRF-based approaches to modern 3D Gaussian Splatting techniques. Early works attached latent codes to the SMPL model, while ICON used SMPL as a geometric prior to estimate normal maps and SDFs for improved shape reconstruction [S6]. The shift towards Gaussian Splatting has enabled real-time rendering and more efficient deformation handling, as seen in methods like Rig3DGS [S2, unofficial] and PortraitGen [S1]. The use of SMPL-based deformation priors ensures that the learned representations remain anatomically plausible, addressing the generalization issues common in purely data-driven approaches [G].

## Sources
[S1] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S3] Neural Free-Viewpoint Performance Rendering under Complex Human-object Interactions, https://doi.org/10.1145/3474085.3475442, fetched 2026-10-29
[S4] Reconstructing and Simulating Dynamic 3D Objects with Mesh-adsorbed Gaussian Splatting, https://doi.org/10.48550/arXiv.2406.01593, fetched 2026-10-30 (unofficial)
[S5] Animatable Neural Radiance Fields for Modeling Dynamic Human Bodies, https://doi.org/10.1109/iccv48922.2021.01405, fetched 2026-10-26
[S6] Human 3D Avatar Modeling with Implicit Neural Representation: A Brief Survey, https://doi.org/10.1109/icsps58776.2022.00148, fetched 2026-10-26
