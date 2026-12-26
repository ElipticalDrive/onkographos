# 3DGS-Avatar
## Overview
3DGS-Avatar reconstructs photorealistic, animatable full-body digital humans by combining 3D Gaussian Splatting with a parametric human model [S3, S4, unofficial]. It solves the problem of rendering pose-dependent cloth deformation and high-frequency geometric details that standard spherical harmonics (SH) struggle to capture, generalizing effectively to novel poses [S1][S4, unofficial]. It is distinguished from its siblings by using a per-Gaussian deformation MLP and mapping Gaussians to a 2D texture space via UV parameterization, whereas [Gaussian Avatar](1479-gaussian-avatar.md) uses pose features to predict Gaussian parameters and [Animatable Gaussians](6157-animatable-gaussians.md) uses explicit pose-conditioned offsets [S2, unofficial]. The driving rig is cited as SMPL-X in one source [S2, unofficial] and SMPL in another [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Multi-view video of a human subject; pre-fitted parametric mesh parameters (pose, shape) for each frame [S1][S4, unofficial].
*   **Outputs:** A set of 3D Gaussians with attributes allowing real-time rendering of novel poses [S1][S4, unofficial].

**Data Structures:**
*   **Gaussian Attributes:** Position $\mathbf{p}$, covariance $\mathbf{\Sigma}$ (or rotation $\mathbf{R}$ and scale $\mathbf{s}$), opacity $\alpha$, and color $\mathbf{c}$ [G].
*   **Deformation Model:** A shallow Multi-Layer Perceptron (MLP) $\mathcal{M}_{\text{def}}$ that maps canonical coordinates and pose parameters to deformation offsets [S3, S4, unofficial].
*   **Color Model:** A shallow MLP $\mathcal{M}_{\text{color}}$ replaces spherical harmonics to model view-dependent color [S1][S4, unofficial].
*   **UV Mapping:** Each Gaussian is associated with a UV coordinate $(u, v)$ on the parametric mesh, linking it to the 2D texture space [S1][S4, unofficial].

**Steps:**
1.  **Initialization:** Initialize Gaussians on the parametric mesh surface in a canonical pose [G]. Assign each Gaussian a UV coordinate $(u, v)$ corresponding to its position on the mesh [S1][S4, unofficial].
2.  **Deformation:** For a target pose $\theta$, compute the deformation for each Gaussian [G]. The canonical position $\mathbf{p}_c$ is transformed to the posed position $\mathbf{p}_p$ using the parametric rig and a learned deformation field [G]. The method combines rigid transformations from the skeleton with non-rigid deformations predicted by the deformation MLP $\mathcal{M}_{\text{def}}$ [S3, S4, unofficial].
    *   Formula: $\mathbf{p}_p = \mathcal{T}_{\text{rigid}}(\mathbf{p}_c, \theta) + \mathcal{M}_{\text{def}}(\mathbf{p}_c, \theta)$ [G].
3.  **Covariance Update:** Transform the covariance matrix using the Jacobian $J$ of the deformation map with respect to the canonical position: $\mathbf{\Sigma}_p = J \mathbf{\Sigma}_c J^\top + \sigma^2 I$ [G].
4.  **Color Prediction:** Instead of evaluating spherical harmonics, the color $\mathbf{c}$ is predicted by a shallow MLP $\mathcal{M}_{\text{color}}$ [S1][S4, unofficial].
    *   Formula: $\mathbf{c} = \mathcal{M}_{\text{color}}(\mathbf{v}, u, v)$ [G].
5.  **Rendering:** Project the deformed Gaussians to 2D and render using standard alpha-blending splatting [S1].
6.  **Regularization:** Apply geometry priors to regularize the deformation, ensuring the Gaussians stay close to the mesh surface and preventing artifacts in dynamic cloth [S1][S4, unofficial].

**Parameters:**
*   **MLP Depth:** Shallow (specific depth not given in the sources) [S1][S4, unofficial].
*   **Driving Rig:** SMPL or SMPL-X (sources disagree) [S2, unofficial][S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Novel Poses:** The method is designed to generalize to novel poses [S1][S4, unofficial].
*   **Cloth Details:** The shallow MLP and UV mapping are required to capture rich cloth details that standard SH cannot represent [S1][S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_gaussians(mesh, num_gaussians):
    gaussians = []
    for _ in range(num_gaussians):
        triangle = random.choice(mesh.triangles)
        bary = random_barycentric_coords()
        p_c = triangle.v0 * bary[0] + triangle.v1 * bary[1] + triangle.v2 * bary[2]
        uv = triangle.uv0 * bary[0] + triangle.uv1 * bary[1] + triangle.uv2 * bary[2]
        gaussians.append({'p_c': p_c, 'uv': uv, 'alpha': 1.0, 's': [1.0, 1.0, 1.0], 'Sigma': np.eye(3)})
    return gaussians

def deform_gaussians(gaussians, pose_theta, mlp_def, mesh_rig):
    posed_gaussians = []
    for g in gaussians:
        p_rigid = np.zeros(3)
        for j, bone in enumerate(mesh_rig.bones):
            w = g.get('weight_' + bone.name, 0.0)
            T_j = bone.transform_matrix(pose_theta)
            p_rigid += w * (T_j @ np.append(g['p_c'], 1.0)[:3])
        delta_p = mlp_def(g['p_c'], pose_theta)
        p_p = p_rigid + delta_p
        J = compute_deformation_jacobian(g['p_c'], pose_theta, mesh_rig, mlp_def)
        Sigma_p = J @ g['Sigma'] @ J.T + 1e-5 * np.eye(3)
        posed_gaussians.append({**g, 'p': p_p, 'Sigma': Sigma_p})
    return posed_gaussians

def predict_color(gaussians, view_dirs, mlp_color):
    for g in gaussians:
        v = normalize(view_dirs - g['p'])
        g['c'] = mlp_color(v, g['uv'])
    return gaussians

def render(gaussians, camera):
    screen_gaussians = []
    for g in gaussians:
        p_cam = camera.world_to_camera(g['p'])
        if p_cam[2] <= 0: continue
        K = camera.intrinsics
        p_screen = K @ np.append(p_cam, 1.0)[:2] / p_cam[2]
        J_proj = np.zeros((2, 3))
        J_proj[0, 0] = K[0, 0] / p_cam[2]
        J_proj[0, 2] = -K[0, 0] * p_cam[0] / (p_cam[2]**2)
        J_proj[1, 1] = K[1, 1] / p_cam[2]
        J_proj[1, 2] = -K[1, 1] * p_cam[1] / (p_cam[2]**2)
        Sigma_2d = J_proj @ g['Sigma'] @ J_proj.T
        radii = compute_bounding_box_radius(Sigma_2d)
        screen_gaussians.append({'p': p_screen, 'Sigma': Sigma_2d, 'alpha': g['alpha'], 'c': g['c'], 'radii': radii})
    image = np.zeros((camera.height, camera.width, 3))
    for g in sorted(screen_gaussians, key=lambda x: x['p'][2], reverse=True):
        draw_gaussian_splat(image, g['p'], g['Sigma'], g['alpha'], g['c'], g['radii'])
    return image
```

## Operating characteristics
*   **Time Complexity:** Real-time rendering is achieved (specific FPS not given for 3DGS-Avatar, but similar methods like GauHuman achieve 166 FPS) [S4, unofficial]. Training time is not explicitly given.
*   **Memory Complexity:** Depends on the number of Gaussians and the size of the MLPs [G]. The UV mapping adds minimal overhead.
*   **Strengths:** Photorealistic rendering of pose-dependent cloth deformation; generalizes to novel poses; captures rich details like clothing [S1][S4, unofficial].
*   **When to use:** When high-fidelity, animatable full-body avatars with detailed cloth are needed [G].
*   **When not to use:** When only head avatars are needed (use [Gaussian Avatar](1479-gaussian-avatar.md)) [S2, unofficial].

## Background
3DGS-Avatar was introduced to address the limitations of spherical harmonics in capturing high-frequency details like cloth folds in dynamic human avatars [S1][S4, unofficial]. It builds on 3D Gaussian Splatting and parametric human modeling, leveraging UV parameterization to map 3D Gaussians to 2D texture space for better appearance modeling [S1][S4, unofficial]. It is part of the broader family of Gaussian Avatar Reconstruction methods [S3, S4, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
