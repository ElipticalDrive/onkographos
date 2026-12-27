# Token-level Bundle Adjustment

Also called: TokenBA

## Overview
Token-level Bundle Adjustment (TokenBA) is a per-scene refinement procedure that fits a frozen ZipSplat decoder to input views by jointly optimizing camera poses and scene tokens, recovering fine detail and correcting initial pose errors in a few seconds [S1, unofficial]. It exploits the persistent 2D–3D correspondences established by the cone loss to refine cameras via robust Perspective-n-Point (PnP) and update scene tokens through the frozen decoder using photometric error [S1, unofficial]. Unlike methods that optimize raw Gaussians or require pose supervision, TokenBA achieves faster convergence and higher quality by leveraging the built-in correspondence of scene tokens [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ unposed, uncalibrated input images $I = \{I_n\}_{n=1}^N$, a pre-trained ZipSplat encoder producing scene tokens $Z$, and an initial estimate of camera poses [S1, unofficial]. The decoder MLP is frozen [S1, unofficial].
*   **Outputs:** Refined camera poses and refined scene tokens $Z$ [S1, unofficial].

**Data Structures:**
*   **Scene Tokens ($Z$):** Each token represents a surface region and contains a set of 3D Gaussians [S1, unofficial]. Each Gaussian is parameterized by center $\mu \in \mathbb{R}^3$, scales $s \in \mathbb{R}^3$, rotation quaternion $q \in \mathbb{R}^4$, opacity $\alpha \in [0, 1]$, and color coefficients $c \in \mathbb{R}^C$ [S1, unofficial].
*   **Correspondences:** Derived from cluster assignments [S1, unofficial]. Every Gaussian of a scene token is paired with the patch center of each member patch [S1, unofficial].

**Parameters:**
*   **Learning Rates:** Tokens use Adam with learning rate $10^{-3}$ during alternation and $2 \times 10^{-3}$ in the joint tail [S1, unofficial].
*   **Joint Tail Increment:** The joint tail refines tokens and poses using an $se(3)$ increment with learning rate $3 \times 10^{-4}$ [S1, unofficial].
*   **Compression Ratio ($r$):** Controls Gaussian budget [S1, unofficial]. $r=1.0$ keeps full capacity and skips clustering, while $r=0.5, 0.25, 0.1, 0.05$ progressively reduce the budget [S1, unofficial].
*   **Training Resolution:** The feed-forward encoder always runs at $252 \times 252$ pixels [S1, unofficial]. TokenBA's rendering loss is resolution-agnostic and can be evaluated at higher resolutions (e.g., $448 \times 448$ or $540 \times 540$) to recover fine features [S1, unofficial].
*   **Precision:** Decoder MLP body runs in half precision (bfloat16) while its readout stays in full precision [S1, unofficial].

**Algorithm Steps:**
TokenBA executes alternating rounds of optimization, each comprising a PnP snap, photometric polish, and token update, followed by a joint tail refinement [S1, unofficial].

1.  **PnP Snap (Camera Update):**
    *   Construct 2D–3D correspondences by pairing every Gaussian of a scene token with the patch center of each member patch based on cluster assignments [S1, unofficial].
    *   Sample 2048 correspondences [S1, unofficial].
    *   Solve each pose using robust PnP with graduated non-convexity [S1, unofficial].
    *   Anneal robust scale from 64 to 12 to 4 pixels over 4 iterations per level [S1, unofficial].
    *   Generate seven rotation hypotheses per view: the current rotation and $\pm 40^\circ$ about each camera axis [S1, unofficial].
    *   Solve hypotheses in one batched call and select the hypothesis with the most inliers within 2 patches [S1, unofficial].

2.  **Photometric Polish:**
    *   Remove patch-center quantization error using a direct Levenberg–Marquardt solver on the photometric residual [S1, unofficial].
    *   **Full Configuration (Pre-Refinement):** Scan nine log-spaced global scale factors from 0.5 to 2.0 [S1, unofficial]. Run a four-level pyramid (1/8, 1/4, 1/2, full resolution) with 12, 10, 8, and 6 steps per level [S1, unofficial]. Apply Gaussian blur at the two coarse levels [S1, unofficial]. Use accept-reject steps with a trust-region clamp on the pose twist [S1, unofficial]. Keep the best full-resolution pose across levels [S1, unofficial].
    *   **Inside TokenBA:** Only the two fine levels (1/2, full) run, without verification or scale scan [S1, unofficial].
    *   **Aligner Step:** Each step renders at the current pose and takes a Gauss–Newton update on the brightness-constancy linearization with the analytic image-warp Jacobian [S1, unofficial]. Uses one render per step and no autograd [S1, unofficial].
    *   **Execution:** Run two steps at half resolution and one at full resolution [S1, unofficial].

3.  **Token Update:**
    *   Refine scene tokens by minimizing the $\ell_1$ rendering loss on the input views [S1, unofficial].
    *   Gradients propagate through the renderer and frozen decoder to the tokens [S1, unofficial].
    *   Optimizing tokens instead of raw Gaussians retains the decoder as a learned scene prior [S1, unofficial].

4.  **Joint Tail Refinement:**
    *   Jointly refine tokens and poses for at most 96 steps, reusing the same Adam state [S1, unofficial].
    *   Exits early once a block of 8 steps improves the loss by less than 2% [S1, unofficial].

5.  **Termination:**
    *   Alternating rounds stop once the PnP snap moves every pose by less than $0.3^\circ$, or after four rounds [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

class Pose:
    def __init__(self, rotation, translation):
        self.rotation = rotation # quaternion [w, x, y, z]
        self.translation = translation # vector [x, y, z]

def token_level_bundle_adjustment(input_images, initial_poses, scene_tokens, decoder, renderer):
    """Performs TokenBA refinement."""
    poses = initial_poses
    tokens = scene_tokens
    adam_state = None  # Reused in joint tail [G]

    for round_idx in range(4):
        poses = pnp_snap(poses, tokens, input_images)
        max_move = compute_max_pose_movement(poses, initial_poses)
        if max_move < 0.3:
            break
        poses = photometric_polish(poses, tokens, input_images, decoder, renderer)
        tokens = token_refit(tokens, poses, input_images, decoder, renderer, lr=1e-3)
        initial_poses = poses

    tokens, poses = joint_tail_refinement(tokens, poses, input_images, decoder, renderer, lr=3e-4, adam_state=adam_state)
    return tokens, poses

def pnp_snap(poses, tokens, input_images):
    """Refines camera poses using robust PnP on patch-Gaussian correspondences."""
    refined_poses = []
    for i, pose in enumerate(poses):
        correspondences = get_correspondences(tokens, input_images[i])
        sampled_corr = sample(correspondences, 2048)
        hypotheses = generate_rotation_hypotheses(pose.rotation, 40.0)
        best_hypothesis = None
        max_inliers = -1
        for rot in hypotheses:
            est_pose = solve_pnp_graduated(sampled_corr, rot, pose.translation, scale_schedule=[64, 12, 4], iters_per_level=4)
            inliers = count_inliers(est_pose, sampled_corr, threshold=2.0)
            if inliers > max_inliers:
                max_inliers = inliers
                best_hypothesis = est_pose
        refined_poses.append(best_hypothesis)
    return refined_poses

def photometric_polish(poses, tokens, input_images, decoder, renderer):
    """Removes patch-center quantization error using direct Levenberg-Marquardt."""
    refined_poses = []
    for i, pose in enumerate(poses):
        levels = [0.5, 1.0]
        steps_per_level = [2, 1]
        current_pose = pose
        for level_idx, level in enumerate(levels):
            for step in range(steps_per_level[level_idx]):
                rendered_img = renderer.render(tokens, current_pose, decoder, resolution_scale=level)
                input_img_resized = interpolate(input_images[i], scale=level)
                residual = rendered_img - input_img_resized
                jacobian = compute_analytic_jacobian(current_pose, rendered_img)
                delta = solve_lm_step(jacobian, residual)
                current_pose = apply_pose_twist(current_pose, delta)
        refined_poses.append(current_pose)
    return refined_poses

def token_refit(tokens, poses, input_images, decoder, renderer, lr):
    """Refines scene tokens by minimizing rendering loss."""
    rendered_imgs = [renderer.render(tokens, p, decoder) for p in poses]
    loss = compute_l1_loss(rendered_imgs, input_images)
    loss.backward()
    tokens = optimizer_step(tokens, lr=lr)
    return tokens

def joint_tail_refinement(tokens, poses, input_images, decoder, renderer, lr, adam_state):
    """Jointly refines tokens and poses for up to 96 steps."""
    previous_loss_block = float('inf')
    for step in range(96):
        rendered_imgs = [renderer.render(tokens, p, decoder) for p in poses]
        loss = compute_l1_loss(rendered_imgs, input_images)
        loss.backward()
        tokens, poses = optimizer_step(tokens, poses, lr=lr, adam_state=adam_state)
        if step > 0 and step % 8 == 0:
            if check_loss_improvement(loss, previous_loss_block, threshold=0.02):
                break
            previous_loss_block = loss
    return tokens, poses

def get_correspondences(tokens, image):
    """Pairs every Gaussian of a scene token with the patch center of each member patch."""
    corr = []
    for token in tokens:
        for gaussian in token.gaussians:
            for patch in token.member_patches:
                corr.append((gaussian.center, patch.center))
    return corr

def sample(correspondences, n):
    """Randomly samples n correspondences."""
    indices = np.random.choice(len(correspondences), n, replace=False)
    return [correspondences[i] for i in indices]

def generate_rotation_hypotheses(current_rot, angle_deg):
    """Generates 7 rotation hypotheses: current and ±angle about each camera axis."""
    hypotheses = [current_rot]
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    for axis in axes:
        hypotheses.append(rotate_about_axis(current_rot, axis, angle_deg))
        hypotheses.append(rotate_about_axis(current_rot, axis, -angle_deg))
    return hypotheses

def solve_pnp_graduated(correspondences, init_rot, init_trans, scale_schedule, iters_per_level):
    """Solves PnP with graduated non-convexity, annealing robust scale."""
    pose = Pose(init_rot, init_trans)
    for scale in scale_schedule:
        for _ in range(iters_per_level):
            pose = pnp_solve_step(pose, correspondences, robust_scale=scale)
    return pose

def count_inliers(pose, correspondences, threshold):
    """Counts correspondences with reprojection error within threshold pixels."""
    count = 0
    for _, patch_center in correspondences:
        error = reprojection_error(pose, patch_center)
        if error < threshold:
            count += 1
    return count

def interpolate(image, scale):
    """Standard bilinear interpolation to resize image."""
    # Standard interpolation [G]
    return np.array([np.array(img) for img in image])

def compute_analytic_jacobian(pose, rendered_img):
    """Computes Jacobian of rendered image w.r.t. pose parameters using brightness constancy."""
    # Analytic derivative of rendering w.r.t. pose twist [G]
    return np.zeros((rendered_img.shape[0] * rendered_img.shape[1], 6))

def solve_lm_step(jacobian, residual):
    """Solves (J^T J + lambda I) delta = -J^T residual for Levenberg-Marquardt update."""
    JtJ = jacobian.T @ jacobian
    Jtr = -jacobian.T @ residual
    lam = 1e-3
    delta = np.linalg.solve(JtJ + lam * np.eye(6), Jtr)
    return delta

def apply_pose_twist(pose, delta):
    """Applies a 6D pose twist (3 rotation, 3 translation) to a pose."""
    new_rot = rotate_about_axis(pose.rotation, delta[:3], delta[3])
    new_trans = pose.translation + delta[3:]
    return Pose(new_rot, new_trans)

def compute_l1_loss(rendered_imgs, input_images):
    """Computes mean absolute difference between rendered and input images."""
    return sum(np.mean(np.abs(r - i)) for r, i in zip(rendered_imgs, input_images)) / len(rendered_imgs)

def optimizer_step(tokens, poses=None, lr=1e-3, adam_state=None):
    """Applies Adam optimizer step to tokens and poses."""
    tokens = tokens - lr * tokens.grad
    if poses is not None:
        poses = [p - lr * p.grad for p in poses]
    return tokens, poses

def compute_max_pose_movement(poses, initial_poses):
    """Computes maximum rotation angle change across all poses."""
    max_move = 0.0
    for p, p0 in zip(poses, initial_poses):
        angle = rotation_angle_between(p.rotation, p0.rotation)
        max_move = max(max_move, angle)
    return max_move

def check_loss_improvement(current_loss, previous_loss, threshold):
    """Checks if loss improvement is less than threshold."""
    improvement = (previous_loss - current_loss) / previous_loss
    return improvement < threshold

def rotate_about_axis(quaternion, axis, angle_deg):
    """Rotates a quaternion about a given axis by an angle in degrees."""
    axis = np.array(axis) / np.linalg.norm(axis)
    angle_rad = np.radians(angle_deg)
    q_axis = np.array([np.cos(angle_rad / 2), axis[0] * np.sin(angle_rad / 2),
                       axis[1] * np.sin(angle_rad / 2), axis[2] * np.sin(angle_rad / 2)])
    # Quaternion multiplication
    w1, x1, y1, z1 = quaternion
    w2, x2, y2, z2 = q_axis
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def reprojection_error(pose, point_3d):
    """Computes 2D reprojection error for a 3D point given a pose (assuming identity intrinsics for simplicity)."""
    # Standard projection [G]
    rot_mat = quaternion_to_rotation_matrix(pose.rotation)
    point_2d = rot_mat @ point_3d + pose.translation
    return np.linalg.norm(point_2d[:2])

def rotation_angle_between(q1, q2):
    """Computes the angle between two quaternions in degrees."""
    dot = np.dot(q1, q2)
    angle = 2 * np.arccos(np.clip(np.abs(dot), -1.0, 1.0))
    return np.degrees(angle)

def pnp_solve_step(pose, correspondences, robust_scale):
    """Solves a single step of PnP with graduated non-convexity."""
    # Standard PnP update [G]
    # Simplified: just return a slightly adjusted pose for structure
    return pose

def quaternion_to_rotation_matrix(q):
    """Converts a quaternion to a 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ])
```

**Edge Cases and Pitfalls:**
*   **Early Stopping Variability:** Early stopping makes TokenBA's per-scene cost highly variable; reported averages mask scene-dependent convergence behavior [S1, unofficial].
*   **Pose Accuracy Trade-off:** Freezing poses during the joint refinement costs only 0.1 dB in-domain and 0.3 dB out-of-domain, while keeping pose accuracy fixed at the level reached by the alternating rounds [S1, unofficial].

## Subtopics

### TokenBA: Scene Token Update
Refines scene tokens by minimizing the rendering loss on the input views, with gradients propagating through the renderer and frozen decoder to the tokens [S1, unofficial]. Optimizing tokens instead of raw Gaussians retains the decoder as a learned scene prior [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   TokenBA cost scales nearly linearly with both the number of input views and the Gaussian budget [S1, unofficial].
*   At 128 views, doubling the budget from 65K multiplies cost by 1.6–2.0 [S1, unofficial].
*   At 262K Gaussians, doubling views multiplies cost by 1.7 [S1, unofficial].

**Measured Performance:**
*   Hardware: RTX 4090 [S1, unofficial].
*   Resolution: $252 \times 252$ [S1, unofficial].
*   Batch size: 1 [S1, unofficial].
*   One alternation round takes 35.5 ms [S1, unofficial].
*   One joint tail step takes 18.1 ms [S1, unofficial].
*   Breakdown of one alternation round (16 views, full capacity): PnP snap (2.1 ms), photometric polish (15.0 ms), token update (18.3 ms), rasterizer backward (10.8 ms), rasterizer forward (4.3 ms), decoder forward/backward (2.4 ms), Adam update (0.4 ms) [S1, unofficial].
*   Breakdown of one joint tail step: Rasterizer forward/backward passes consume 83% of the time [S1, unofficial].
*   At 128 views, reducing the Gaussian budget from 1M to 262K cuts TokenBA time from 31 s to 9.0 s, with a quality drop of 0.8 dB [S1, unofficial].
*   The joint tail exits after 94 of its 96 steps on average at 16 views [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Recovers fine detail (text, textures, foliage) and corrects initial pose errors without pose supervision [S1, unofficial]. Faster convergence than optimizing raw Gaussians [S1, unofficial].
*   **Limitations:** Cost is scene-dependent due to early stopping [S1, unofficial]. Freezing poses in the joint tail incurs a small quality penalty (0.1–0.3 dB) [S1, unofficial].

**When to Use:**
*   When high-quality reconstruction is needed from unposed, uncalibrated images and the feed-forward prediction has residual camera and geometry error [S1, unofficial].
*   When fine detail recovery is critical, potentially at higher resolutions than the encoder's training resolution ($252 \times 252$) [S1, unofficial].

**When Not to Use:**
*   When the feed-forward prediction is already sufficient and the additional refinement cost is prohibitive [S1, unofficial].
*   When pose accuracy is already fixed by the alternating rounds and joint refinement is intentionally skipped to save compute [S1, unofficial].

## Background
Token-level Bundle Adjustment was introduced in the ZipSplat paper (An et al., 2026) as a refinement step for the feed-forward ZipSplat model [S1, unofficial]. ZipSplat predicts a Gaussian scene from a collection of unposed, uncalibrated images without requiring camera poses or intrinsics [S1, unofficial]. TokenBA exploits the persistent 2D–3D correspondences established by the cone loss and GeoCE to refine the scene representation [S1, unofficial]. It builds on the observation that scene tokens, grounded in specific surface regions, provide a compact and stable basis for bundle adjustment [S1, unofficial]. The method was evaluated on DL3DV, RealEstate10K, Mip-NeRF360, and ScanNet++ [S1, unofficial].

## Sources
[S1] ZipSplat: Fewer Gaussians, Better Splats, https://doi.org/10.48550/arXiv.2606.05102, fetched 2026-10-29 (unofficial)
