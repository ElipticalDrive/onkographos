# 3DGS-Avatar
## Overview
3DGS-Avatar reconstructs full-body avatars by combining 3D Gaussians with both non-rigid and rigid transformations of an underlying SMPL model [S3, unofficial]. It addresses the challenge of rendering photorealistic, pose-dependent cloth deformation that generalizes effectively to novel poses [S1][S4, unofficial]. Unlike sibling methods that rely on spherical harmonics or explicit pose-conditioned offsets, it projects Gaussian learning into a 2D texture space via mesh UV parameterization and employs a shallow MLP to model color, regularized by geometry priors [S1][S4, unofficial]. (One source lists the driving rig as SMPL-X [S2, unofficial], while another specifies SMPL [S3, unofficial].)
## How it works
**Inputs and Outputs:**
*   **Inputs:** Video sequences of a human subject and fitted mesh parameters (pose, shape) for each frame [G].
*   **Outputs:** A set of 3D Gaussians defined in canonical space, associated with mesh UV coordinates, capable of rendering novel views and poses [G].

**Data Structures:**
1.  **Canonical Gaussians:** Each Gaussian $i$ stores:
    *   Position $\mathbf{t}_i \in \mathbb{R}^3$ (canonical space) [G].
    *   Rotation $\mathbf{q}_i \in \mathbb{R}^4$ (canonical space) [G].
    *   Scale $\mathbf{s}_i \in \mathbb{R}^3$ (canonical space) [G].
    *   Opacity $\alpha_i \in \mathbb{R}$ [G].
    *   UV Coordinates $(u_i, v_i) \in [0,1]^2$ mapping to the mesh texture space [S1][S4, unofficial].
    *   Color MLP weights $\mathbf{w}_i$ for the shallow MLP [S1][S4, unofficial].
2.  **SMPL Model:** Provides the rigid skeleton and skinning weights [S3, unofficial].

**Method Steps:**
1.  **Initialization:** Initialize Gaussians on the mesh surface and assign UV coordinates $(u_i, v_i)$ based on the mesh parameterization [S1][S4, unofficial].
2.  **Deformation:** For a target pose $\theta$, compute the deformed position $\mathbf{t}'_i$ by combining rigid and non-rigid transformations of the SMPL model [S3, unofficial]:
    $$\mathbf{t}'_i = \mathbf{t}^{\text{rigid}}_i(\theta) + \mathbf{t}^{\text{non-rigid}}_i(\theta, u_i, v_i)$$
    The rotation $\mathbf{q}'_i$ is updated to align with the deformed geometry [G].
3.  **Color Prediction:** Replace spherical harmonics with a shallow MLP $f_{\text{color}}$ to predict view-dependent color $\mathbf{c}_i$ [S1][S4, unofficial]:
    $$\mathbf{c}_i = f_{\text{color}}(\mathbf{v}, u_i, v_i; \mathbf{w}_i)$$
    where $\mathbf{v}$ is the view direction [S1][S4, unofficial].
4.  **Regularization:** Apply geometry priors to the deformation loss to keep Gaussians close to the mesh surface and prevent dynamic cloth artifacts [S1][S4, unofficial].
5.  **Rendering:** Project the deformed Gaussians to 2D and composite them using standard differentiable splatting [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_deformation(canonical_pos, canonical_rot, uv_coords, pose_params, smpl_model):
    joints = smpl_model.compute_joints(pose_params)
    weights = smpl_model.compute_skinning_weights()
    deformed_pos = []
    deformed_rot = []
    for i in range(len(canonical_pos)):
        w = weights[i]
        rigid_pos = sum(w[j] * joints[j].transform(canonical_pos[i]) for j in range(len(joints)))
        # Non-rigid offset predicted by a per-Gaussian deformation MLP
        # Exact MLP architecture and weights are not specified in the sources
        offset = deformation_mlp(pose_params, uv_coords[i])
        deformed_pos.append(rigid_pos + offset)
        deformed_rot.append(quaternion_multiply(canonical_rot[i], compute_rotation_delta(joints, w)))
    return deformed_pos, deformed_rot

def deformation_mlp(pose, uv):
    # Sources do not specify the exact layer dimensions or activation functions
    return np.zeros(3)

def compute_rotation_delta(joints, weights):
    delta = np.zeros(4)
    for j, w in enumerate(weights):
        delta += w * joints[j].rotation_delta()
    return delta / (np.linalg.norm(delta) + 1e-8)

def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def project_to_screen(pos, rot, scales, camera):
    projected = []
    for i in range(len(pos)):
        cam_pos = camera.rotation.T @ (pos[i] - camera.position)
        cam_rot = camera.rotation @ rot[i]
        cov3d = compute_3d_covariance(cam_rot, scales[i])
        cov2d = compute_2d_covariance(cov3d, camera.intrinsics, cam_pos)
        projected.append({
            'xy': camera.intrinsics @ cam_pos[:2] / cam_pos[2],
            'depth': cam_pos[2],
            'opacity': 1.0,
            'cov_inv': np.linalg.inv(cov2d + 1e-3 * np.eye(2))
        })
    return projected

def compute_3d_covariance(rot, scale):
    S = np.diag(scale)
    R = rotation_matrix_from_quaternion(rot)
    return R @ S @ S.T @ R.T

def rotation_matrix_from_quaternion(q):
    w, x, y, z = q
    return np.array([
        [1-2*y*y-2*z*z, 2*x*y-2*w*z, 2*x*z+2*w*y],
        [2*x*y+2*w*z, 1-2*x*x-2*z*z, 2*y*z-2*w*x],
        [2*x*z-2*w*y, 2*y*z+2*w*x, 1-2*x*x-2*y*y]
    ])

def compute_2d_covariance(cov3d, intrinsics, cam_pos):
    T = np.array([
        [intrinsics[0,0]/cam_pos[2], intrinsics[0,1]/cam_pos[2], 0],
        [0, intrinsics[1,1]/cam_pos[2], intrinsics[1,2]/cam_pos[2]]
    ])
    return T @ cov3d[:2, :2] @ T.T

def predict_color(view_dir, uv_coords, mlp_weights):
    features = np.concatenate([view_dir, uv_coords])
    hidden = np.maximum(0, features @ mlp_weights[0] + mlp_weights[1])
    return np.clip(hidden @ mlp_weights[2] + mlp_weights[3], 0, 1)

def render_gaussians(deformed_pos, deformed_rot, scales, opacities, colors, camera):
    projected = project_to_screen(deformed_pos, deformed_rot, scales, camera)
    sorted_indices = np.argsort([p['depth'] for p in projected])[::-1]
    image = np.zeros((camera.height, camera.width, 3))
    for idx in sorted_indices:
        p = projected[idx]
        diff = p['xy'] - camera.center
        alpha = opacities[idx] * np.exp(-0.5 * diff @ p['cov_inv'] @ diff)
        image += alpha * colors[idx]
    return image
```

**Parameters:**
*   **MLP Depth/Width:** "Shallow" is specified, but exact layer counts are not given in the sources [S1][S4, unofficial].
*   **Regularization Weight:** Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Monocular Ambiguity:** Reconstructing dynamic cloth from monocular video can lead to artifacts; geometry priors are crucial to mitigate this [S1][S4, unofficial].
*   **Novel Pose Generalization:** The method generalizes effectively to novel poses [S1][S4, unofficial].

## Subtopics

### Gaussian Avatar
Uses SMPL model with pose features to predict Gaussian parameters via a feed-forward network [S3, unofficial].

### Animatable Gaussians
Uses SMPL-X with explicit pose-conditioned offsets [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:** Photorealistic rendering of pose-dependent cloth deformation; effective generalization to novel poses; real-time potential via UV parameterization [S1][S4, unofficial].
*   **Limitations:** Performance depends on the quality of the underlying SMPL fitting [G]; potential artifacts in dynamic cloth if geometry priors are insufficient [S1][S4, unofficial].
*   **When to use:** Full-body avatar reconstruction requiring high-fidelity cloth details and novel view synthesis [G].
*   **When not to use:** When head-only or hand-only avatars are sufficient (consider [Gaussian Avatar](1479-gaussian-avatar.md) or [GaussianHair](1479-gaussian-avatar.md)); when relighting is required (consider [Relightable Gaussian Codec Avatars](1479-gaussian-avatar.md)) [G].

## Background
3DGS-Avatar was introduced to address the limitations of standard 3D Gaussian Splatting in reconstructing rich details like clothing on humans [S1][S4, unofficial]. It builds on the SMPL model for driving rig and combines rigid and non-rigid transformations [S3, unofficial]. The method was cited in recent surveys on 3D Gaussian Splatting advances [S1][S4, unofficial] and in a comprehensive tutorial on the field [S3, unofficial]. It is part of the broader family of SMPL-based Gaussian Avatar methods [S2, S3, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
