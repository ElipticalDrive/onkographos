# Gradient-SDF Bundle Adjustment

Also called: Gradient-SDF pose optimization, Implicit photometric bundle adjustment, Photometric Bundle Adjustment on Gradient-SDF

## Overview
Gradient-SDF Bundle Adjustment is a method for jointly optimizing camera poses and implicit geometry by minimizing a photometric cost function directly on a voxel-based Gradient-SDF representation, avoiding conversion to explicit point clouds or meshes [S1]. Unlike explicit dense bundle adjustment methods such as [BAD SLAM](8541-bad-slam.md) which rely on surfel clouds, this approach maintains the implicit nature of signed distance fields while storing per-voxel gradients, enabling fully implicit optimization and sharper texture reconstruction [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of $K$ keyframe images, their initial camera poses from a depth-based tracker, and an initial Gradient-SDF volume [S1].
*   **Outputs:** Optimized camera poses and an updated Gradient-SDF volume [S1].

**Data Structures**
The core data structure is a sparse voxel grid (e.g., hash map) where each active voxel $j$ stores:
1.  $d_j$: The signed distance value.
2.  $\mathbf{g}_j$: The gradient vector $\nabla d_j$, which approximates the surface normal direction [S1].
While dense volumes require $2.68 \times 10^8$ variables, the BA experiments use a hash map with approximately $2 \times 10^6$ active voxels [S1].

**Parameters**
*   **Number of keyframes ($K$):** 30 [S1].
*   **Keyframe ratio:** 10% (e.g., 30 out of 300 frames) [S1].
*   **Regularizer weight ($\lambda$):** $0.01 \, \text{cm}^{-2}$ [S1].
*   **Initial Geometry Source:** Depth-based tracker [S1].

**Algorithm Steps**
1.  **Initialization:** Obtain initial camera poses and a coarse Gradient-SDF volume using a depth-based tracker [S1].
2.  **Cost Formulation:** Define the photometric bundle adjustment cost $E$ (Eq. 17 in the source), which measures photometric consistency between input images and the implicit Gradient-SDF representation [S1]. The exact mathematical formula for Eq. 17 is not provided in the sources [G].
3.  **Optimization Strategy Selection:**
    *   *Full BA:* Optimize both camera poses and SDF voxel values simultaneously [S1].
    *   *Pose-Only BA:* Optimize only camera poses, keeping the SDF geometry fixed [S1].
    *   *Decoupled Optimization:* Optimize poses decoupled from global geometry updates to achieve linear complexity in $K$ while yielding nearly identical pose improvements [S1].
4.  **Minimization:** Minimize $E$ iteratively using a gradient-based solver [S1].
5.  **Iteration:** Repeat minimization until convergence or a fixed iteration count [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gradient_sdf_bundle_adjustment(keyframes, initial_poses, initial_sdf_volume, num_iterations=10, decoupled=False, pose_only=False):
    poses = [p.copy() for p in initial_poses]
    sdf_vol = initial_sdf_volume.copy()
    lambda_reg = 0.01  # Regularizer weight in cm^-2 [S1]
    
    for i in range(num_iterations):
        total_cost = 0.0
        pose_jacobian_rows = []
        sdf_jacobian_rows = []
        
        for frame_idx, (image, pose) in enumerate(zip(keyframes, poses)):
            # [G] Ray march through the Gradient-SDF volume using the current pose.
            # Sample points along rays, evaluate SDF value d and gradient g.
            # Render expected color based on integration of density/alpha derived from d and g.
            expected_color = render_gradient_sdf_ray(pose, sdf_vol)
            
            # Photometric error and cost
            error = image - expected_color
            frame_cost = sum(error**2)
            total_cost += frame_cost
            
            # [G] Compute Jacobian rows of cost w.r.t pose and SDF voxel values via backpropagation.
            # Standard differentiable rendering backprop is assumed.
            p_jac = compute_pose_jacobian(error, pose, sdf_vol)
            s_jac = compute_sdf_jacobian(error, pose, sdf_vol)
            
            pose_jacobian_rows.append(p_jac)
            sdf_jacobian_rows.append(s_jac)
            
        # Add regularizer term [G]
        reg_cost = lambda_reg * sum(sdf_vol.values())
        total_cost += reg_cost
        
        # Solve linear system for updates [G]
        # Standard Levenberg-Marquardt or Gauss-Newton step: delta = (J^T J + lambda I)^-1 J^T r
        pose_delta = solve_linear_system(pose_jacobian_rows, total_cost)
        sdf_delta = solve_linear_system(sdf_jacobian_rows, total_cost)
        
        if decoupled and pose_only:
            poses = update_poses(poses, pose_delta)
        elif decoupled:
            poses = update_poses(poses, pose_delta)
            sdf_vol = update_sdf(sdf_vol, sdf_delta)
        else:
            combined_delta = combine_gradients(pose_delta, sdf_delta)
            poses = update_poses(poses, combined_delta[:num_pose_params])
            sdf_vol = update_sdf(sdf_vol, combined_delta[num_pose_params:])
            
    return poses, sdf_vol
```

**Edge Cases and Pitfalls**
*   **Precision:** The method relies on Taylor interpolation for sparse storage schemes, which is noted as superior to tri-linear interpolation for hash maps [S1].
*   **Memory:** While sparse hash maps reduce memory significantly ($2 \times 10^6$ voxels vs $2.68 \times 10^8$ for dense), the storage of gradients per voxel adds overhead compared to standard SDFs [S1].
*   **Decoupling:** Decoupled optimization is recommended for linear complexity in keyframes, but users must ensure that the decoupling assumption holds for their specific scene dynamics [S1].

## Subtopics

### Levenberg-Marquardt Pose Optimization
Uses the Levenberg-Marquardt solver for iterative pose updates; chosen when robust convergence is needed for non-linear photometric costs [11301-levenberg-marquardt-pose-optimization.md].

### Joint Optimization of NeRF and Camera Parameters
Optimizes neural radiance field weights alongside camera poses; chosen when high-fidelity novel view synthesis is prioritized over explicit geometric tracking [7492-joint-optimization-of-nerf-and-camera-parameters.md].

### BAD SLAM
Explicit dense bundle adjustment using surfel clouds; chosen when explicit mesh/point cloud outputs are required or when comparing against implicit baselines [8541-bad-slam.md].

## Operating characteristics
*   **Time Complexity:** Pose-only decoupled optimization scales linearly with the number of keyframes $K$ [S1].
*   **Runtime:** BA cost minimization takes 20–30 ms per iteration and pose on a single-threaded CPU [S1]. Total pose estimation takes 30–40 ms per frame, compared to 100–120 ms for the baseline hash map direct SDF tracker [S1].
*   **Memory:** Sparse hash map storage uses approximately $2 \times 10^6$ voxels for typical indoor scenes, significantly less than dense volumes ($2.68 \times 10^8$ variables) [S1].
*   **Performance:** On TUM RGB-D sequences with 30 keyframes, Gradient-SDF pose-only coupled optimization achieves RMSE pose errors of 1.0, 1.0, 1.1, 1.0, and 0.6 cm for fr1/xyz, fr1/teddy, fr2/xyz, fr2/rpy, and fr3/household, respectively [S1]. Full BA coupled yields 1.2, 4.6, 2.5, 2.5, 0.6 cm; full BA decoupled yields 1.1, 4.3, 2.4, 2.4, 0.7 cm; pose-only decoupled yields 1.0, 4.3, 2.4, 2.4, 0.6 cm [S1]. BAD SLAM reference errors are 1.8, 3.7, 1.3, 0.9, 1.5 cm [S1].
*   **Strengths:** Produces sharper textures than explicit methods; fully implicit optimization; fast runtime potential on GPU; avoids point cloud/mesh conversion [S1].
*   **Limitations:** Memory overhead for per-voxel gradients; requires accurate initial geometry from a depth tracker [S1].

## Background
The Gradient-SDF representation was introduced as a semi-implicit surface representation combining standard SDF voxels with surfel-like surface normals by storing gradients per voxel [S1]. It enables direct SDF tracking from depth images and photometric bundle adjustment without explicit geometry transformation [S1]. The method was presented for 3D reconstruction, demonstrating sharper textures than explicit dense bundle adjustment approaches like BAD SLAM while maintaining comparable pose accuracy [S1].

## Sources
[S1] Gradient-SDF: A Semi-Implicit Surface Representation for 3D Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00618, fetched 2026-10-26
