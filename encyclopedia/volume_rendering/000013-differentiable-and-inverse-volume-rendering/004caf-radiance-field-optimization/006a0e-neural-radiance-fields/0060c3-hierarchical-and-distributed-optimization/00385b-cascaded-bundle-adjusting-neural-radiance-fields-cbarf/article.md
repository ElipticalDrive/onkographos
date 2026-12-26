# Cascaded Bundle-Adjusting Neural Radiance Fields (CBARF)

Also called: Cascaded BA, Compact BA, Compact BA Module

## Overview
CBARF is a 3D reconstruction framework that simultaneously optimizes camera poses and scene representation from input images with imperfect or partially unknown camera poses [S1]. It solves the problem where single-stage Bundle Adjustment (BA) fails or over-fits when initial pose deviations are large, by using a coarse-to-fine multi-stage approach [S1]. Unlike [BARF](10947-barf.md), which uses a single MLP and may learn incorrect scene representations under large pose errors, CBARF cascades multiple "Compact BA" modules to progressively refine poses, avoiding sub-optimal solutions [S1].

## How it works
**Inputs:** A set of $M$ input images $\{I_1, \dots, I_M\}$ and their corresponding initial camera poses $\{P_1, \dots, P_M\}$, which may contain significant errors [S1].
**Outputs:** Refined camera poses $\{\hat{P}_1, \dots, \hat{P}_M\}$ and a high-quality 3D scene representation (density voxel grid) [S1].

**Data Structures:**
1. **Camera Poses:** A list of $M$ poses. Each pose $P_m$ is a $4 \times 4$ transformation matrix or a tuple $(R_m, t_m)$ where $R_m \in SO(3)$ and $t_m \in \mathbb{R}^3$ [G].
2. **Scene Representation:** A compact BA module (based on BARF with reduced iterations) is used during the coarse and recursive stages for pose optimization [S1]. A density voxel grid is used in the final stage for high-quality reconstruction [S1].
3. **Rendered Images:** $\hat{I}_m$ generated from current poses $P_m$ and the scene representation [G].

**Parameters:**
* **Number of Cascades ($K$):** Adaptive, determined by a loop detection technique in the recursive stage [S1].
* **Iterations per Compact BA ($N_{iter}$):** Reduced compared to standard BARF to prevent over-fitting and reduce computational cost [S1].
* **Learning Rate ($\eta$):** Adjusted to match the training stage (coarse vs. fine) [S1].
* **Neighbor Replacement Criterion:** A novel criterion to identify poorly estimated poses based on the quality of rendered images [S1].

**Algorithm Steps:**
The framework consists of three phases: Coarse, Recursive, and Fine [S1].

1. **Initialization:** Initialize the scene representation and camera poses $P^{(0)} = \{P_1, \dots, P_M\}$ from input [S1].
2. **Coarse Stage:** Perform a limited number of iterations of the Compact BA module on the initial poses to provide a rough correction [S1].
3. **Recursive Stage (Cascaded BA):**
   * Let $k$ be the current cascade index, starting at $k=1$.
   * **Loop Detection:** Use a loop detection technique to assess optimization effectiveness and determine the number of compact BA modules [S1]. The number of cascades is adaptive to avoid insufficient or excessive optimization rounds [S1].
   * **Compact BA Module:** Optimize camera poses $P^{(k-1)}$ using the Compact BA module for $N_{iter}$ iterations [S1]. The module is based on BARF but uses reduced training iterations and adjusted learning rates [S1]. The preceding pose estimation results serve as the initialization for the subsequent module [S1]. Let the result be $P'_{k}$.
   * **Neighbor-Replacement Strategy:** Identify inaccurate poses in $P'_{k}$ using a novel criterion based on rendered image quality [S1]. Select views with inferior rendered images [S1]. Apply non-maxima suppression to enhance identification [S1]. For each identified inaccurate pose $P'_m$, replace it with the pose from the nearest neighboring viewpoint found across all views [S1]. Let the updated poses be $P^{(k)}$.
   * Increment $k$. Repeat Recursive Stage.
4. **Fine Stage:** Perform a final check on the optimized poses $P^{(K)}$ to remove any remaining incorrect poses [S1]. Input the refined poses into a density voxel grid for high-quality scene reconstruction [S1].

**Compact BA Module Details:**
* The module updates camera poses by jointly optimizing the scene representation and poses [G].
* It uses automatic differentiation to compute gradients of the rendering loss with respect to camera poses [G].
* The number of iterations is limited to avoid over-fitting and reduce computational cost [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def CBARF(images, initial_poses, scene_model, N_iter, lr_recursive, threshold):
    poses = initial_poses
    k = 1
    # Coarse Stage: limited iterations for rough correction
    poses = compact_ba(poses, scene_model, iterations=1, lr=lr_recursive)
    # Recursive Stage: adaptive cascades
    while loop_detection(poses, scene_model, images):
        poses = compact_ba(poses, scene_model, iterations=N_iter, lr=lr_recursive)
        poses = neighbor_replacement(poses, images, scene_model, threshold)
        k += 1
    # Fine Stage: final validation and voxel grid reconstruction
    poses = final_check(poses)
    final_scene = reconstruct_density_voxel_grid(poses, images)
    return poses, final_scene

def compact_ba(poses, scene_model, iterations, lr):
    # Compact BA module based on BARF with reduced iterations and adjusted learning rates [S1]
    for _ in range(iterations):
        rendered_images = render(poses, scene_model)
        loss = compute_photometric_loss(rendered_images, images)
        gradients = compute_gradients(loss, poses)
        poses = update_poses(poses, gradients, lr)
    return poses

def neighbor_replacement(poses, images, scene_model, threshold):
    rendered_images = render(poses, scene_model)
    poor_indices = identify_poor_views(rendered_images, images, threshold)
    poor_indices = non_maxima_suppression(poor_indices)
    for idx in poor_indices:
        neighbor_idx = find_nearest_neighbor(idx, poses)
        poses[idx] = poses[neighbor_idx]
    return poses

def loop_detection(poses, scene_model, images):
    # Determines if further optimization is beneficial using a loop detection technique [S1]
    # Returns True if cascades should continue, False otherwise
    # Not given in the sources.
    return True

def final_check(poses):
    # Checks optimized poses to remove any remaining incorrect poses [S1]
    return poses

def reconstruct_density_voxel_grid(poses, images):
    # Inputs refined poses into a density voxel grid for high-quality reconstruction [S1]
    # Not given in the sources.
    return None

# Standard helper definitions
def render(poses, scene_model):
    # Evaluates volume rendering equation for each ray defined by poses and scene_model [G]
    return rendered_images

def compute_photometric_loss(rendered, target):
    # Computes mean squared error between rendered and target images [G]
    return sum((r - t) ** 2 for r, t in zip(rendered, target)) / len(rendered)

def compute_gradients(loss, poses):
    # Computes gradients of loss with respect to poses via automatic differentiation [G]
    # Not given in the sources.
    return gradients

def update_poses(poses, gradients, lr):
    # Applies gradient descent step to poses [G]
    return [p - lr * g for p, g in zip(poses, gradients)]

def identify_poor_views(rendered, target, threshold):
    # Identifies indices where rendering loss exceeds a quality threshold [G]
    losses = [sum((r - t) ** 2 for r, t in zip(r_i, t_i)) for r_i, t_i in zip(rendered, target)]
    return [i for i, l in enumerate(losses) if l > threshold]

def non_maxima_suppression(indices):
    # Removes duplicate or clustered indices based on spatial proximity [G]
    return sorted(set(indices))

def find_nearest_neighbor(idx, poses):
    # Finds the index of the pose with the closest camera center to idx [G]
    centers = get_camera_centers(poses)
    dists = [norm(c - centers[idx]) for c in centers]
    dists[idx] = float('inf')
    return min(range(len(dists)), key=lambda i: dists[i])

def get_camera_centers(poses):
    # Extracts translation components from pose matrices [G]
    return [p[:3, 3] for p in poses]

def norm(v):
    return sum(x**2 for x in v)**0.5
```

## Operating characteristics
* **Time Complexity:** Not given in the sources. The method reduces more camera pose noise than single-stage BA within the same total training time [S1].
* **Memory Complexity:** Not given in the sources. A compact BA module (based on BARF with reduced iterations) is used during the coarse and recursive stages for pose optimization [S1]. A density voxel grid is used in the final stage for high-quality reconstruction [S1].
* **Performance:** CBARF reduces more camera pose noise than single-stage BA within the same training time [S1]. Single-stage BA quickly falls into a sub-optimal solution, while cascaded BA exhibits fluctuations at cascaded nodes resulting in a better final result [S1].
* **Strengths:** Handles large initial pose deviations better than BARF; adaptive number of cascades prevents over-optimization; neighbor-replacement strategy further refines poses [S1].
* **Limitations:** Relies on the quality of initial poses, as the initialization has a significant impact on BA performance [S1].

## Background
CBARF was proposed to address the limitations of existing volumetric neural rendering techniques like NeRF and BARF when camera poses are imperfect [S1]. It builds on the concept of multi-stage optimization used in other tasks [S1]. The method was introduced in the paper "CBARF: Cascaded Bundle-Adjusting Neural Radiance Fields From Imperfect Camera Poses" [S1].

## Sources
[S1] CBARF: Cascaded Bundle-Adjusting Neural Radiance Fields From Imperfect Camera Poses, https://doi.org/10.1109/tmm.2024.3388929, fetched 2026-10-26
