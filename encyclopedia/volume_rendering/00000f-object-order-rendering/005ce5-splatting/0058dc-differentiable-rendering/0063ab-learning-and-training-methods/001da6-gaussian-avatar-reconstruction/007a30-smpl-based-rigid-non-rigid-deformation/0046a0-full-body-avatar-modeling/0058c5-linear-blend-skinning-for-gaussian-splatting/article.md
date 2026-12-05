# Linear Blend Skinning for Gaussian Splatting

Also called: Canonical LBS, Canonical to Observation Space Transformation, Forward Skinning, Linear Blend Skinning (LBS) for 3DGS Avatars

## Overview
Linear Blend Skinning (LBS) for Gaussian Splatting is a deformation technique applied to canonical 3D Gaussians to drive human avatars, using precomputed rigid joint transformations and learnable per-Gaussian skinning weights [S1]. It solves the problem of animating static Gaussian representations by transforming points from a canonical space to an observation (posed) space [S2]. Unlike NeRF-based inverse skinning which transforms observation space to canonical space, this forward approach applies fixed skinning weights to transform Gaussian positions and rotations directly [S2]. It avoids pose blend shapes and template vertex deformation, relying instead on an MLP for pose-dependent deformations if necessary [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Canonical 3D Gaussian attributes (position $\mu_c$, rotation $r_c$, scale $s$, color, opacity), joint transformation matrices $M_{j,t}$ (or $\theta_k$) derived from a parametric body model (e.g., SMPL) for the current pose/timestep $t$, and learnable per-Gaussian skinning weights $w$ [S1, S2].
*   **Outputs:** Posed 3D Gaussian attributes (position $\mu_o$, rotation $r_o$) in the observation space ready for rasterization [S2].

**Data Structures:**
*   **Skimming Weights ($w$):** A vector of size $J$ (total number of joints) for each Gaussian. Optimized via gradient descent [S1, S2].
*   **Joint Transformation Matrices ($M_{j,t}$ or $A(\theta_t)$):** Precomputed $4 \times 4$ matrices encoding the rigid deformation of each body joint $j$ for each training timestep $t$ [S1].

**Numbered Steps:**
1.  **Precompute Joint Transformations:** Calculate the rigid transformation matrices $M_{j,t}$ for each joint $j$ and timestep $t$ based on the pose parameters $\theta_t$ from the parametric mesh [S1, S2].
2.  **Optimize Skinning Weights:** Initialize and optimize the learnable per-Gaussian skinning weight vector $w$ via gradient descent [S1].
    *   Apply ReLU activation to each component $w_j$ to ensure non-negativity [S1].
    *   Normalize the vector such that $\sum_{j=1}^{J} w_j = 1$ to obtain a well-defined skinning weights vector [S1].
3.  **Transform Position:** Compute the observation space position $\mu_o$ by applying the weighted sum of joint transformations to the canonical position $\mu_c$:
    $$ \mu_o = \sum_{j=1}^{J} w_j M_{j,t} \mu_c $$
    [S2].
4.  **Transform Rotation:** Transform the canonical rotation $r_c$ to the observation space rotation $r_o$ using the blended rotation component $A_R(\theta_t)$ of the transformation matrices:
    $$ r_o = A_R(\theta_t) r_c, \quad \text{where } A_R(\theta_t) = \sum_{j=1}^{J} w_j R_j $$
    [S2].
5.  **Render:** Rasterize the transformed Gaussians [S2].

**Parameters:**
*   **Learning Rate for MLP and Skinning Weights ($w$):** $1 \times 10^{-4}$ [S1].
*   **Learning Rate for Latent Codes ($l$):** $2.5 \times 10^{-3}$ [S1].
*   **Skimming Weights ($W$):** Static attributes of the Gaussian, learned during training, not regressed per-frame [S2].
*   **Joint Transformation Matrices ($\theta_k$):** Pose parameters derived from the parametric human mesh [S2].

**Pitfalls and Edge Cases:**
*   **Negative Weights:** The optimization of $w$ can lead to negative values; ReLU activation is required to enforce non-negativity before normalization [S1].
*   **Pose Blend Shapes:** Pose blend shapes are explicitly not used because shape estimation and obtained blend shapes may be inaccurate; an MLP handles pose-dependent deformations instead [S1].
*   **Inverse vs Forward:** Unlike inverse skinning, this method does not require solving for canonical points from observation points, avoiding iterative root-finding [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_blend_skinning(canonical_pos, canonical_rot, joint_transforms, skinning_weights):
    """
    canonical_pos: list of N vectors (x, y, z)
    canonical_rot: list of N quaternions (w, x, y, z)
    joint_transforms: list of J 4x4 matrices (list of lists)
    skinning_weights: list of N lists of J floats (pre-processed: ReLU + normalized)
    """
    N = len(canonical_pos)
    J = len(joint_transforms)
    posed_pos = []
    posed_rot = []

    for i in range(N):
        w = skinning_weights[i]
        pos_c = canonical_pos[i]
        rot_c = canonical_rot[i]

        # Compute blended rotation matrix R_blend = sum(w_j * R_j)
        R_blend = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for j in range(J):
            R_j = [row[:3] for row in joint_transforms[j]] # Extract 3x3 rotation
            for r in range(3):
                for c in range(3):
                    R_blend[r][c] += w[j] * R_j[r][c]

        # Position: mu_o = sum(w_j * M_j * mu_c)
        pos_o = [0.0, 0.0, 0.0]
        for j in range(J):
            M_j = joint_transforms[j]
            # Homogeneous coordinate multiplication: M_j * [x, y, z, 1]^T
            x_h = [pos_c[0], pos_c[1], pos_c[2], 1.0]
            x_h_o = [0.0, 0.0, 0.0, 0.0]
            for r in range(4):
                for c in range(4):
                    x_h_o[r] += M_j[r][c] * x_h[c]
            pos_o[0] += w[j] * x_h_o[0]
            pos_o[1] += w[j] * x_h_o[1]
            pos_o[2] += w[j] * x_h_o[2]
        posed_pos.append(pos_o)

        # Rotation: r_o = R_blend * r_c (applied to quaternion)
        # Convert quaternion to rotation matrix, apply blend, convert back
        R_c = quaternion_to_matrix(rot_c)
        R_o = mat_mul(R_blend, R_c)
        posed_rot.append(matrix_to_quaternion(R_o))

    return posed_pos, posed_rot

def quaternion_to_matrix(q):
    w, x, y, z = q
    tr = w*w + x*x + y*y + z*z
    if tr < 1e-8:
        return [[1,0,0],[0,1,0],[0,0,1]]
    s = 2.0 / tr
    return [
        [1 - s*(y*y + z*z), s*(x*y - w*z), s*(x*z + w*y)],
        [s*(x*y + w*z), 1 - s*(x*x + z*z), s*(y*z - w*x)],
        [s*(x*z - w*y), s*(y*z + w*x), 1 - s*(x*x + y*y)]
    ]

def mat_mul(A, B):
    C = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                C[i][j] += A[i][k] * B[k][j]
    return C

def matrix_to_quaternion(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        S = (tr + 1.0) ** 0.5 * 2
        w = 0.25 * S
        x = (R[2][1] - R[1][2]) / S
        y = (R[0][2] - R[2][0]) / S
        z = (R[1][0] - R[0][1]) / S
    elif (R[0][0] > R[1][1]) and (R[0][0] > R[2][2]):
        S = (1.0 + R[0][0] - R[1][1] - R[2][2]) ** 0.5 * 2
        w = (R[2][1] - R[1][2]) / S
        x = 0.25 * S
        y = (R[0][1] + R[1][0]) / S
        z = (R[0][2] + R[2][0]) / S
    elif R[1][1] > R[2][2]:
        S = (1.0 + R[1][1] - R[0][0] - R[2][2]) ** 0.5 * 2
        w = (R[0][2] - R[2][0]) / S
        x = (R[0][1] + R[1][0]) / S
        y = 0.25 * S
        z = (R[1][2] + R[2][1]) / S
    else:
        S = (1.0 + R[2][2] - R[0][0] - R[1][1]) ** 0.5 * 2
        w = (R[1][0] - R[0][1]) / S
        x = (R[0][2] + R[2][0]) / S
        y = (R[1][2] + R[2][1]) / S
        z = 0.25 * S
    return [w, x, y, z]
```

## Subtopics

### [LBS Network Variants](19671-lbs-network-variants.md)
This family defines neural or deterministic methods for predicting Linear Blend Skinning (LBS) weights for 3D points in canonical space. Among its variants, the Learned Forward LBS achieves the highest quantitative performance (PSNR 31.6), outperforming Backward LBS (29.5) and Deterministic SMPL weights (30.5).

### INN-based View-to-Canonical Deformation
A method using an Invertible Neural Network (INN) to transform view space points to canonical space and learn skinning weights simultaneously, replacing iterative root-finding methods like Broyden's to speed up training [S3]. It transforms deformed space points $x_v$ to an initial canonical approximation $x_{init\_c}$ using the nearest joint's one-hot vector $w'$ and posed skeleton $B_i$: $x_{init\_c} = (\sum_{i=1}^{nb} w'_i \cdot B_i)^{-1} \cdot x_v$ [S3]. It predicts skinning weight $w_s$ at canonical space from predicted canonical points $x'_c$ using network $G_{x_c \to w}^W$: $w_s = G_{x_c \to w}^W(x'_c)$ [S3]. Finally, it calculates final canonical points $x_c$ using the predicted skinning weights $w_s$ and posed skeleton $B_i$: $x_c = (\sum_{i=1}^{nb} w_{s,i} \cdot B_i) \cdot x_v$ [S3]. Unlike TAVA [28] and SNARF [41] which use iterative Broyden’s method for root finding involving expensive matrix inversions, this method uses INN for direct bijective mapping, resulting in time-efficient training [S3].

## Operating characteristics
*   **Time Complexity:** Forward skinning is generally faster than inverse skinning methods that require iterative root-finding (e.g., Broyden's method) because it avoids matrix inversions and multiple iterations per point [S2, S3].
*   **Memory Complexity:** Requires storing learnable skinning weights $w$ for each Gaussian ($N \times J$ parameters) [S1, S2].
*   **Strengths:** Forward deformation avoids iterative root-finding required by inverse methods, improving computational efficiency [S2, S3]; explicitly excludes pose blend shapes to prevent inaccuracies from shape estimation [S1].
*   **Limitations:** Requires precomputation of joint transformations [S1]. Skinning weights are static per Gaussian, which may limit complex non-rigid deformations not captured by the skeleton [S2].
*   **When to Use:** When animating human avatars using 3D Gaussian Splatting with a parametric body model (SMPL) is required, and real-time performance is prioritized over complex non-skeletal deformations [S1, S2].

## Background
Linear Blend Skinning for Gaussian Splatting was introduced in the context of human avatar modeling, building on the principles of 3D Gaussian Splatting [S1, S2]. It was developed to address the limitations of NeRF-based inverse skinning by providing a forward deformation mechanism that is more efficient for rasterization-based rendering [S2]. The method follows SMPL-X conventions for joint transformations [S1]. It is used in real-time rendering of animatable avatars [S1].

## Sources
[S1] Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars, https://doi.org/10.1109/cvpr52733.2024.00081, fetched 2026-10-26
[S2] Relightable and Dynamic Gaussian Avatar Reconstruction from Monocular Video, https://doi.org/10.1145/3746027.3754851, fetched 2026-11-06
[S3] TFS-NeRF: Template-Free NeRF for Semantic 3D Reconstruction of Dynamic Scene, https://arxiv.org/abs/2409.17459v4, fetched 2026-10-26
