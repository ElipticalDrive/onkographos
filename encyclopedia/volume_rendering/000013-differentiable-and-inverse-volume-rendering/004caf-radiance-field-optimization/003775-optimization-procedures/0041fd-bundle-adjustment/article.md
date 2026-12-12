# Bundle Adjustment

Also called: Bundle Adjustment and Pose Optimization, Pose Optimization via Differentiable Rendering

## Overview
Bundle Adjustment (BA) is an optimization strategy that iteratively refines camera poses (quaternion and translation) for a given view by minimizing the pixel-wise loss between the rendered image and the ground truth image using gradient descent [S1, unofficial]. It solves the problem of inaccurate initial camera estimates, which cause standard radiance-field training to converge to local minima or produce artifacts [G]. Unlike [Joint Optimization of NeRF and Camera Parameters](7492-joint-optimization-of-nerf-and-camera-parameters.md), which initializes poses randomly and converges them simultaneously with scene representation, standard BA typically refines known poses from Structure-from-Motion (SfM) systems [S1, S4, unofficial]. It builds on [Optimization Procedures](7150-optimization-procedures.md) by providing the specific gradient-based mechanism for pose refinement [S1, unofficial].

## How it works
**Inputs:**
- `view`: Camera view parameters (intrinsic and extrinsic) from the dataset [S1, unofficial].
- `gaussians`: The 3D Gaussian Splatting model (or radiance field) parameters [S1, unofficial].
- `pipeline`: Rendering pipeline configuration [S1, unofficial].
- `background`: Background color tensor (e.g., `[1, 1, 1]` for white, `[0, 0, 0]` for black) [S1, unofficial].
- `gt`: Ground truth image tensor for the view [S1, unofficial].
- `num_iter`: Number of optimization iterations [S1, unofficial].

**Outputs:**
- Refined camera pose (quaternion and translation) that minimizes the rendering loss [S1, unofficial].

**Data Structures:**
- `camera_pose`: A tensor containing the concatenated quaternion (first 4 elements) and translation (last 3 elements) [S1, unofficial].
- `pose_optimizer`: An Adam optimizer instance configured with specific learning rates for translation and quaternion components [S1, unofficial].
- `scheduler`: A CosineAnnealingLR scheduler instance [S1, unofficial].

**Parameters:**
- `lr_trans`: Learning rate for translation. Typical value: 0.003 [S1, unofficial].
- `lr_quat`: Learning rate for quaternion. Typical value: 0.001 [S1, unofficial].
- `betas`: Adam optimizer betas. Typical value: `(0.9, 0.999)` [S1, unofficial].
- `weight_decay`: Adam weight decay. Typical value: $10^{-4}$ [S1, unofficial].
- `eta_min`: Minimum learning rate for the scheduler. Typical value: 0.0001 [S1, unofficial].
- `black_hole_threshold`: Threshold to mask out zero-valued pixels. Typical value: 0.0 [S1, unofficial].

**Steps:**
1. **Initialization:** Extract the initial camera pose from the view's `world_view_transform`. Split this into a quaternion $q$ (first 4 elements) and translation $T$ (last 3 elements). Set `requires_grad=True` for both $q$ and $T$ to enable gradient tracking [S1, unofficial].
2. **Optimizer Setup:** Create an Adam optimizer with two parameter groups: one for $T$ with `lr=0.003` and one for $q$ with `lr=0.001`. Set `betas=(0.9, 0.999)` and `weight_decay=1e-4` [S1, unofficial].
3. **Scheduler Setup:** Create a CosineAnnealingLR scheduler with `T_max=num_iter` and `eta_min=0.0001` [S1, unofficial].
4. **Iteration Loop:** For each iteration $i$ in `range(num_iter)`:
    a. Concatenate $q$ and $T$ into a single `camera_pose` tensor [S1, unofficial].
    b. Call the rendering function `render(view, gaussians, pipeline, background, camera_pose=camera_pose)` to generate the predicted image [S1, unofficial].
    c. Compute a mask for valid pixels: `mask = (rendering > black_hole_threshold).float()` [S1, unofficial].
    d. Compute the loss using L1 loss between the rendered image and the ground truth image, applying the mask: `loss = l1_loss_mask(rendering, gt, mask)` [S1, unofficial].
    e. Perform backpropagation: `loss.backward()` [S1, unofficial].
    f. Step the optimizer: `pose_optimizer.step()` [S1, unofficial].
    g. Zero gradients: `pose_optimizer.zero_grad(set_to_none=True)` [S1, unofficial].
    h. If $i=0$, store the `initial_loss` [S1, unofficial].
    i. If `loss` is less than the `current_min_loss`, update `current_min_loss` and save the current `candidate_q` and `candidate_T` [S1, unofficial].
    j. Step the scheduler: `scheduler.step()` [S1, unofficial].
5. **Finalization:** After the loop, assign the best `candidate_q` and `candidate_T` back to the camera tensor components. Concatenate the optimal pose and render the final image [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render(view, gaussians, pipeline, background, camera_pose):
    # Simulates differentiable volume rendering with the given camera pose
    return projected_image_tensor

def l1_loss_mask(rendering, gt, mask):
    # Computes masked L1 loss between rendering and ground truth
    return sum(abs((rendering - gt) * mask)) / sum(mask)

def bundle_adjustment_pose_optimization(view, gaussians, pipeline, background, gt, num_iter):
    # 1. Initialization
    initial_pose = view.world_view_transform
    q = initial_pose[:4].clone().requires_grad_(True)
    T = initial_pose[4:].clone().requires_grad_(True)

    # 2. Optimizer Setup
    pose_optimizer = Adam([
        {'params': [T], 'lr': 0.003},
        {'params': [q], 'lr': 0.001}
    ], betas=(0.9, 0.999), weight_decay=1e-4)

    # 3. Scheduler Setup
    scheduler = CosineAnnealingLR(pose_optimizer, T_max=num_iter, eta_min=0.0001)

    current_min_loss = float('inf')
    candidate_q = q.detach().clone()
    candidate_T = T.detach().clone()

    # 4. Iteration Loop
    for i in range(num_iter):
        camera_pose = q + T  # Concatenate q and T into camera_pose tensor
        rendering = render(view, gaussians, pipeline, background, camera_pose=camera_pose)
        mask = (rendering > 0.0).float()
        loss = l1_loss_mask(rendering, gt, mask)
        loss.backward()
        pose_optimizer.step()
        pose_optimizer.zero_grad(set_to_none=True)
        if i == 0:
            initial_loss = loss
        if loss < current_min_loss:
            current_min_loss = loss
            candidate_q = q.detach().clone()
            candidate_T = T.detach().clone()
        scheduler.step()

    # 5. Finalization
    view.camera_tensor_q[:] = candidate_q
    view.camera_tensor_T[:] = candidate_T
    optimal_pose = candidate_q + candidate_T
    final_rendering = render(view, gaussians, pipeline, background, camera_pose=optimal_pose)
    return candidate_q, candidate_T
```

**Edge Cases and Pitfalls:**
- **Precision:** The split learning rates (0.003 for translation, 0.001 for quaternion) are critical; using a single learning rate may lead to unstable convergence [S1, unofficial].
- **Boundaries:** The mask `black_hole_threshold` (typically 0.0) prevents gradients from flowing through invalid/zero-valued pixels, which can occur at image boundaries or in transparent regions [S1, unofficial].
- **Degenerate Input:** If the initial pose is severely incorrect, the gradient descent may converge to a local minimum that does not represent the true camera position [G].

## Subtopics

### [Best Viewpoint Selection via Opacity Entropy](1121-best-viewpoint-selection-via-opacity-entropy.md)
Best Viewpoint Selection via Opacity Entropy optimizes camera parameters in differentiable volume rendering to maximize the information content of the rendered view. It solves the problem of selecting representative viewpoints for 3D datasets by treating viewpoint selection as an optimization problem where the objective function is the entropy of the rendered image's opacity channel. Unlike [Best Viewpoint Selection via Visibility Entropy](1367-best-viewpoint-selection-via-visibility-entropy.md), which models the probabilistic visibility of data elements, this method directly optimizes the statistical distribution of opacity values in the 2D projection plane. It builds on [Bundle Adjustment](8540-bundle-adjustment.md) by using gradient-based optimization to refine camera poses.

### [Radiometric Self-Calibration](1820-radiometric-self-calibration.md)
Radiometric Self-Calibration compensates for sensory differences between cameras and photometric errors during radiance-field reconstruction by optimizing per-camera gain, bias, and background parameters. It ensures that identical radiance values are converted to consistent pixel values across different sensors, correcting for intensity mismatches and color channel discrepancies. The method optimizes exposure and sensor bias during reconstruction to correct photometric errors.

### [Joint Optimization of NeRF and Camera Parameters](7492-joint-optimization-of-nerf-and-camera-parameters.md)
This method jointly optimizes a Neural Radiance Field (NeRF) model and camera parameters (poses and focal length) for forward-facing images, eliminating the need for pre-computed camera poses via Structure-from-Motion (SfM) systems like COLMAP. It simplifies classical two-stage Novel View Synthesis (NVS) pipelines by treating camera extrinsics and intrinsics as learnable parameters alongside the neural network weights. Unlike [Bundle Adjustment](8540-bundle-adjustment.md), which typically refines known poses, this approach initializes poses randomly or with coarse estimates and converges them simultaneously with the scene representation.

### [CT-NeRF](8541-ct-nerf.md)
CT-NeRF is an incremental reconstruction optimization pipeline that jointly optimizes camera poses and a neural radiance field (NeRF) from sequential RGB images without prior pose or depth input. It is specifically designed to handle complex trajectories involving large rotations where existing methods fail. Unlike its siblings, CT-NeRF escapes local minima by constructing a pose graph with edges between neighboring camera poses (enforcing inter-pose consistency) and by using reprojection loss derived from dense pixel-level correspondences, rather than relying solely on photometric loss.

### [Levenberg-Marquardt Sparse Variant](8578-levenberg-marquardt-sparse-variant.md)
The Levenberg-Marquardt Sparse Variant is a non-linear least-squares optimization technique used to minimize reprojection error between observed and predicted image points, jointly optimizing 3D structure and camera parameters (pose and calibration). It sets itself apart from dense bundle adjustment by exploiting the sparsity of the Jacobian matrix to avoid inverting a $3n \times 3n$ matrix, instead solving a system involving a $7m \times 7m$ matrix, which is more efficient when the number of features significantly exceeds the number of images ($n \gg m$).

### [Neighbor-Replacement Strategy](8651-neighbor-replacement-strategy.md)
The Neighbor-Replacement Strategy is a post-processing step applied within cascaded Bundle Adjustment (BA) modules to correct poorly estimated camera poses. It identifies inferior views based on rendered image quality and replaces their poses with those of the most similar neighboring cameras. Unlike standard BA which refines poses iteratively, this strategy explicitly swaps poses to eliminate the detrimental impact of inaccurate initial estimates on scene representation. It is distinct from sibling methods like [Best Viewpoint Selection via Opacity Entropy](1121-best-viewpoint-selection-via-opacity-entropy.md) by focusing on pose correction via replacement rather than viewpoint selection, and differs from [BARF (Bundle-Adjusting Neural Radiance Fields)](6872-barf-bundle-adjusting-neural-radiance-fields.md) by using a discrete replacement mechanism rather than continuous joint optimization of poses and fields.

### [Levenberg-Marquardt Pose Optimization](11301-levenberg-marquardt-pose-optimization.md)
Levenberg-Marquardt Pose Optimization is an iterative procedure that minimizes the squared error between reference image features and rendered image features by using a numerically estimated Jacobian. It sets itself apart from its siblings by relying on finite-difference Jacobian approximation via pose perturbation rather than analytical derivatives or derivative-free search.

### [Token-level Bundle Adjustment](17341-token-level-bundle-adjustment.md)
Token-level Bundle Adjustment (TokenBA) is a per-scene refinement procedure that fits a frozen ZipSplat decoder to input views by jointly optimizing camera poses and scene tokens, recovering fine detail and correcting initial pose errors. It exploits the persistent 2D–3D correspondences established by the cone loss to refine cameras via robust Perspective-n-Point (PnP) and update scene tokens through the frozen decoder using photometric error. Unlike methods that optimize raw Gaussians or require pose supervision, TokenBA leverages the built-in correspondence of scene tokens.

### [Neural Bundle Adjustment with Dual-Filter Matching](18927-neural-bundle-adjustment-with-dual-filter-matching.md)
Neural Bundle Adjustment with Dual-Filter Matching is a refinement technique that improves 3D point cloud geometry and camera parameters (intrinsics and extrinsics) by integrating neural network-based geometry estimation with traditional bundle adjustment optimization. It solves the problem of inaccurate epipolar geometric constraints and sparse point clouds in sparse-view inputs, which standard neural methods cannot guarantee. Unlike its sibling [Joint Optimization of NeRF and Camera Parameters](7492-joint-optimization-of-nerf-and-camera-parameters.md) which optimizes radiance fields, this method explicitly refines the underlying 3D point structure and camera poses using 2D matching points filtered by confidence scores from DUSt3R and ROMA.

### [Gradient-SDF Bundle Adjustment](19833-gradient-sdf-bundle-adjustment.md)
Gradient-SDF Bundle Adjustment is a method for jointly optimizing camera poses and implicit geometry by minimizing a photometric cost function directly on a voxel-based Gradient-SDF representation, avoiding conversion to explicit point clouds or meshes. Unlike explicit dense bundle adjustment methods such as [BAD SLAM](8541-bad-slam.md) which rely on surfel clouds, this approach maintains the implicit nature of signed distance fields while storing per-voxel gradients, enabling fully implicit optimization and sharper texture reconstruction.

### [Neural Radiance Field Integration](21922-neural-radiance-field-integration.md)
Neural Radiance Field Integration refers to the family of optimization procedures that simultaneously refine inaccurate camera poses and optimize the parameters of a Neural Radiance Field (NeRF) [G]. It solves the problem of reconstruction failure when initial camera poses are erroneous, which causes standard NeRF training to converge to local minima or produce artifacts [G]. It differs from standard NeRF optimization by treating camera parameters as learnable variables alongside the neural network weights, and from pure pose estimation methods by leveraging the geometric consistency of the learned 3D representation [G].

### Welding Window Bundle Adjustment
A Bundle Adjustment step performed on a 'welding window' of keyframes from both clusters involved in a loop closure to re-optimize poses together [S2]. It initializes the set $S_t$ with the keyframes of each cluster, expands from $S_t$ to select $N/2$ keyframes on each side of the loop closure, and takes the union of these expanded keyframe sets to define the welding window [S2]. It runs efficient local BA over this window to optimize poses and landmarks, fixing $n_f=4$ keyframes in the older set (fixed cluster) to constrain landmark motion [S2]. It fixes the older cluster because it is expected to be well-optimized, stable, and connected to more of the trajectory, while the other is the free cluster [S2].

### Local Bundle Adjustment
Joint optimization of poses and 3D Gaussians for a selected subset of keyframes, optimized for GPU efficiency using fixed landmark sets and sparse Jacobians [S2]. It bootstraps by exhaustively matching the first 8 well-connected keyframes and rectifying outliers using Lambda Twist (GPU minimal P3P solver for RANSAC) [S2]. It initializes poses, focal length, and landmarks using Depth Anything 3 [S2]. It selects $N=20$ keyframes using Greedy Graph Traversal and $K=10000$ landmarks via multinomial sampling based on observation count, from landmarks observed by at least 2 of the selected keyframes [S2]. It fixes $n_f=4$ keyframes from the $N$ selected keyframes (randomly chosen) to be used in the loss but not optimized [S2]. It allows each landmark to be observed by a fixed subset of keyframes in the local window, selected based on covisibility, to enable efficient GPU kernels for residual and Jacobian computation [S2].

### Iterative Geometric Refinement
A global Bundle Adjustment initialized from coarse mobile tracker poses to jointly refine poses and sparse 3D points using a robust reprojection objective [S3, unofficial]. It is a refinement loop embedded in Bundle Adjustment (BA) to purify the sparse scaffold for Multi-View Stereo (MVS) and Gaussian initialization [S3, unofficial]. It performs Scale-Aware Gauge Fixing by removing 7-DoF ambiguity (3 rotation, 3 translation, 1 scale) by fixing the first keyframe's 6-DoF pose and the first-to-second baseline length to the metric value supplied by the mobile tracker [S3, unofficial]. It performs Iterative Geometric Refinement: after each global update, it re-triangulates features with updated poses, drops points with high reprojection error or insufficient triangulation angle, and discards behind-camera observations [S3, unofficial].

### Information-Gated Frame Subsampling
A two-stage filtering process to select sharp, geometrically useful frames from handheld captures for Bundle Adjustment, suppressing redundant viewpoints and motion blur [S3, unofficial]. It uses a Sharpness Heuristic: for frames admitted by the displacement gate, it rejects blurred ones via gradient energy $S$ on a sparse luma grid $\Omega$ with stride $\Delta$: $S = \frac{1}{|\Omega|} \sum_{(x,y) \in \Omega} (|I(x + \Delta, y) - I(x, y)| + |I(x, y + \Delta) - I(x, y)|)$ [S3, unofficial]. It uses Candidate Windowing: within each 0.25-s window, it retains the sharpest of up to 8 eligible frames [S3, unofficial].

### GPU-Native Schur Complement
A method to solve the BA normal equation $H \Delta = b$ by partitioning $\Delta$ into pose ($t$) and point ($p$) blocks, reducing the system to a smaller camera-only system solvable on GPU [S3, unofficial]. It computes $H_{pp}^{-1}$ fully in parallel on the GPU, since $H_{pp}$ is block-diagonal with independent 3x3 blocks [S3, unofficial]. It recovers point update $\Delta_p$ by back-substitution from $\Delta_t$ [S3, unofficial]. The reduced camera system equation is: $(\mathbf{H}_{tt} - \mathbf{H}_{tp} \mathbf{H}_{pp}^{-1} \mathbf{H}_{pt}) \Delta_t = \mathbf{b}_t - \mathbf{H}_{tp} \mathbf{H}_{pp}^{-1} \mathbf{b}_p$ [S3, unofficial].

### COLMAP Pose Fixing for Dynamic Scenes
A modification to the COLMAP structure-from-motion pipeline to maintain a consistent global coordinate system across multiple timesteps by fixing camera poses computed from a static background scene during the reconstruction of dynamic foreground scenes [S4, unofficial]. It runs COLMAP on the static background scene images to compute initial camera poses [S4, unofficial]. For each subsequent timestep, it adds the new camera images to the existing COLMAP scene using the `--Mapper.fix_existing_images` option [S4, unofficial]. It modifies the COLMAP source code to prevent the modification of base camera poses during the bundle adjustment step when `fix_existing_images` is active [S4, unofficial]. It modifies the COLMAP source code to skip the scene normalization step when `fix_existing_images` is active [S4, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Standard gradient-based BA (Adam) scales linearly with the number of iterations and the number of pixels in the rendered image [S1, unofficial].
- GPU-Native Schur Complement reduces the complexity of solving the normal equations by exploiting the block-diagonal structure of the point-point Hessian, allowing parallel computation on GPU and reducing the system size to camera-only [S3, unofficial].
- Local BA with fixed landmark sets and sparse Jacobians achieves a 5x speedup against existing CPU and GPU optimizers for $N=20$ keyframes [S2].

**Measured Performance:**
- Local BA with $N=20$ keyframes and $K=10000$ landmarks is efficient enough for immediate reconstruction of unordered input [S2].

**Strengths and Limitations:**
- **Strengths:** Corrects initial pose errors [S1, unofficial], improves photometric consistency [S1, unofficial], and enables reconstruction from unordered or noisy input [S2][S3, unofficial].
- **Limitations:** Can converge to local minima if initial poses are poor [G]. Requires careful tuning of learning rates and schedulers [S1, unofficial].

**When to Use:**
- Use when initial camera poses from SfM are inaccurate or when optimizing for specific viewpoints [S1, S3, unofficial].
- Use when dealing with unordered input or loop closures [S2].

**When Not to Use:**
- Use when computational resources are extremely limited and high precision is not required [G].
- Use when poses are already known with high accuracy and no refinement is needed [G].

## Background
In the context of differentiable volume rendering and 3D Gaussian Splatting, BA has been adapted to optimize camera parameters alongside or after the scene representation is learned. The method described in [S1, unofficial] is part of the InstantSplat pipeline, which focuses on immediate reconstruction of unordered input. The welding window approach [S2] is used in the context of SLAM and loop closure. The GPU-Native Schur Complement [S3, unofficial] is used in PocketGS for on-device training. The COLMAP modification [S4, unofficial] is used for dynamic scene reconstruction.

## Sources
[S1] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S2] Immediate 3D Gaussian Splat Reconstruction of Unordered Input with Global Consistency, https://doi.org/10.1145/3799902.3811167, fetched 2026-10-26
[S3] PocketGS: High-Fidelity On-Device Training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2601.17354, fetched 2026-10-26 (unofficial)
[S4] Slow Motion "Bullet Time" with NeRFs, https://labs.laan.com/blogs/slow-motion-bullet-time-with-nerf-neural-radiance-fields, fetched 2026-10-29 (unofficial)
