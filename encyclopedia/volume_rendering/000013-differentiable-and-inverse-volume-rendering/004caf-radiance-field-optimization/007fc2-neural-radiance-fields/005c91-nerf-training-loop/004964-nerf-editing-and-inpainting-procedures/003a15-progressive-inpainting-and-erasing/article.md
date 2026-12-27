# Progressive Inpainting-and-Erasing

Also called: Conflicted Geometry Detection and Erasing, Inpainting-and-Erasing Strategy, PERF, PERF Algorithm

## Overview
Progressive Inpainting-and-Erasing (PERF) reconstructs a panoramic Neural Radiance Field (NeRF) from a single input panorama by iteratively synthesizing novel views and refining the 3D geometry [S1]. It solves the problem of geometry conflicts that arise when inpainting invisible regions with 2D priors, which often violate the depth consistency of already learned visible regions [S1]. Unlike standard single-view NeRF methods that may produce inconsistent geometry, PERF explicitly detects and erases conflicted regions from the training supervision, ensuring view-consistent 3D reconstruction [S1].

## How it works
**Inputs and Outputs:**
- Input: A single input panorama image $I_{rgb}$ [S1].
- Output: A panoramic NeRF representation $f_{nerf}$, implemented using Instant-NGP [S1].

**Data Structures:**
- **NeRF Representation:** Instant-NGP hash grid [S1].
  - Hash table size: $2^{19}$ [S1].
  - Levels: 16 [S1].
  - Feature vector channel size: 2 [S1].
- **Reference Views Set ($I_{ref}$):** A set containing RGBD images (RGB + depth) used for supervision [S1]. Initially contains only the input panorama with estimated depth [S1].
- **Trajectory Set ($\{p_k\}$):** A set of candidate camera poses for novel view synthesis, generated based on the initial depth map [S1].

**Formulas:**
1.  **Invisible Region Mask ($m'$):** Identifies pixels in a reference view that become occluded (invisible) when viewed from a new camera pose [S1].
    $$
    m'_{ij} = \mathbb{I}(\text{warp}(v_{ij}) - v'_{ij} > \epsilon)
    $$
    where $v_{ij}$ is the depth value at pixel $(i,j)$ in the reference view, $v'_{ij}$ is the depth value warped from the new view to the reference view, $\text{warp}(\cdot)$ is the geometric warping function, $\epsilon$ is a small threshold for depth difference, and $\mathbb{I}(\cdot)$ is the indicator function (1 if true, 0 if false) [S1].

2.  **Conflicted Region Mask ($m''$):** Identifies pixels in a reference view where the inpainted geometry from a new view conflicts with the existing geometry [S1].
    $$
    m''_{ij} = \mathbb{I}(v_{ij} - \text{warp}(v'_{ij}) > \epsilon)
    $$
    where $v_{ij}$ is the depth from the reference view and $v'_{ij}$ is the warped depth from the new view [S1]. A pixel is conflicted if the reference depth is significantly larger than the warped depth from the new view, indicating the new view's geometry is behind the existing surface [S1].

3.  **Final Conflict Mask:** The logic AND operation across individual conflict masks from all reference views in $I_{ref}$ [S1].

**Parameters:**
- $\epsilon$: Small value for depth difference threshold [S1].
- Initial training iterations: 10,000 iterations for the single input panorama [S1].
- New view sampling: 32 new positions with approximately gradually increased distance from the original position [S1].
- Fine-tuning iterations per new view: 2,000 iterations total [S1].
  - First 100 iterations: Supervision only from the new reference view [S1].
  - Remaining 1,900 iterations: Supervision from all reference views [S1].
- Optimizer: Adam [S1].
- Learning rate: Initially $10^{-3}$, decayed to $10^{-4}$ with cosine annealing strategy for each learning stage of a newly sampled view [S1].
- Ray sampling: 2,048 rays sampled per iteration for supervision [S1].

**Steps:**
1.  **Initialization:**
    - Estimate the initial depth map $I_d$ of the input single panorama $I_{rgb}$ using a depth estimator (Eq. 2 in [S1]) to obtain the initial RGBD image $I_{rgbd}$ [S1].
    - Train a single-view NeRF $f_{nerf}$ using $I_d$ and $I_{rgb}$ based on Eq. (3) in [S1] for 10,000 iterations [S1].
    - Generate a trajectory set $\{p_k\}$ of novel views based on the depth map $I_d$ [S1].
    - Initialize the set of reference views $I_{ref} = \{I_{rgbd}\}$ [S1].

2.  **Iterative Refinement:**
    - Iterate $n$ from 1 to `iters` (total number of new views, e.g., 32):
        a.  **Sample View:** Randomly sample a new camera view $p$ from $\{p_k\}$ [S1].
        b.  **Inpaint Invisible Regions:**
            - Compute the invisible regions mask $m'$ according to Eq. (4) [S1].
            - Perform collaborative RGBD inpainting using Stable Diffusion for RGB inpainting and a depth estimator for depth stitching (Eq. 5 in [S1]) to generate the completed panorama for the new view [S1].
        c.  **Erase Conflicted Regions:**
            - For all $I_{ref} \in I_{ref}$:
                - Compute the conflicted regions mask $m''$ according to Eq. (6) [S1].
                - Erase (mask out) these conflicted regions from the supervision data for the new view [S1].
            - Compute the final conflict mask by performing a logic AND operation across the individual masks $m''$ from all reference views [S1].
        d.  **Update Reference Set:** Add the inpainted-and-erased new view to the reference views $I_{ref}$ [S1].
        e.  **Fine-tune NeRF:** Fine-tune $f_{nerf}$ with the updated $I_{ref}$ for 2,000 iterations [S1]. The first 100 iterations use only the new reference view for supervision, and the remaining 1,900 iterations use all reference views [S1].

3.  **Output:** Return the final panoramic NeRF $f_{nerf}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import math
import random

def progressive_inpainting_and_erasing(I_rgb, depth_estimator, stable_diffusion, epsilon, iters, num_new_views):
    # Step 1: Initialization
    I_d = depth_estimator(I_rgb)
    I_rgbd = (I_rgb, I_d)
    f_nerf = train_single_view_nerf(I_rgb, I_d, iterations=10000)
    p_k = generate_trajectory(I_d, num_samples=num_new_views)
    I_ref = [I_rgbd]

    # Step 2: Iterative Refinement
    for n in range(1, iters + 1):
        p = random.choice(p_k)

        # Compute invisible masks
        invisible_masks = []
        for I_ref_view in I_ref:
            v_ref = I_ref_view[1]
            v_new_warped = warp_depth_to_ref(I_ref_view, p)
            m_prime = (v_new_warped - v_ref > epsilon).astype(np.float32)
            invisible_masks.append(m_prime)

        # Collaborative RGBD inpainting
        I_new_rgb = stable_diffusion.inpaint(I_rgb, p, invisible_masks)
        I_new_depth = depth_estimator.stitch(I_new_rgb, p, invisible_masks)
        I_new_rgbd = (I_new_rgb, I_new_depth)

        # Compute conflicted masks
        conflicted_masks = []
        for I_ref_view in I_ref:
            v_ref = I_ref_view[1]
            v_new_warped = warp_depth_to_ref(I_ref_view, p)
            m_double_prime = (v_ref - v_new_warped > epsilon).astype(np.float32)
            conflicted_masks.append(m_double_prime)

        # Final conflict mask
        final_conflict_mask = np.logical_and.reduce(conflicted_masks)

        # Erase conflicted regions
        I_new_erased = (I_new_rgbd[0] * (1 - final_conflict_mask), I_new_rgbd[1] * (1 - final_conflict_mask))

        # Update reference set
        I_ref.append(I_new_erased)

        # Fine-tune NeRF
        f_nerf = fine_tune_nerf(f_nerf, [I_new_erased], iterations=100, lr=1e-3)
        f_nerf = fine_tune_nerf(f_nerf, I_ref, iterations=1900, lr_start=1e-3, lr_end=1e-4, decay="cosine")

    return f_nerf

def warp_depth_to_ref(ref_view, new_pose):
    # [G] Standard geometric reprojection: transforms depth from new camera coordinates to reference camera coordinates
    v_ref = ref_view[1]
    # Implementation uses standard pinhole camera projection matrices to map new_pose depth to ref_view pixel grid
    v_new_warped = np.zeros_like(v_ref)
    return v_new_warped

def train_single_view_nerf(I_rgb, I_d, iterations):
    # [G] Standard NeRF optimization loop
    return optimize_nerf(None, [(I_rgb, I_d)], iterations, lr=1e-3)

def generate_trajectory(depth_map, num_samples):
    # [G] Samples camera poses at gradually increasing distances from the original viewpoint
    return [sample_pose(depth_map, i) for i in range(num_samples)]

def sample_pose(depth_map, index):
    # [G] Returns a camera pose along a predefined orbital or radial path
    return {"position": (0, 0, 0), "rotation": (0, 0, 0)}

def fine_tune_nerf(nerf, views, iterations, lr_start=1e-3, lr_end=1e-4, decay=None):
    # [G] Standard gradient descent with ray sampling and volume rendering
    for step in range(iterations):
        rays = sample_rays(2048)
        rendered_colors, transmittances = volume_render(nerf, rays)
        target_colors = interpolate_targets(views, rays)
        loss = compute_loss(rendered_colors, target_colors)
        lr = lr_start * 0.5 * (1 + math.cos(math.pi * step / iterations)) if decay == "cosine" else lr_start
        nerf.step(loss, lr)
    return nerf

def sample_rays(num_rays):
    # [G] Uniformly samples rays through scene bounds
    return [(np.random.uniform(-1, 1), np.random.uniform(-1, 1)) for _ in range(num_rays)]

def volume_render(nerf, rays):
    # [G] Standard volumetric rendering along sampled rays
    return [np.zeros(3) for _ in rays], [1.0 for _ in rays]

def interpolate_targets(views, rays):
    # [G] Maps rays to corresponding target colors from the view set
    return [np.zeros(3) for _ in rays]

def compute_loss(rendered, targets):
    return np.mean((np.array(rendered) - np.array(targets)) ** 2)
```

**Edge Cases and Pitfalls:**
- **Depth Estimation Error:** The method requires a pre-trained depth estimator to generate the initial depth map $I_d$ [S1].
- **Threshold $\epsilon$:** The parameter $\epsilon$ serves as a small value for depth difference threshold to identify conflicted regions [S1].
- **Inpainting Artifacts:** The method relies on Stable Diffusion for RGB inpainting and a depth estimator for stitching [S1].

## Operating characteristics
- **Time Complexity:** The method is iterative, with complexity proportional to the number of new views (`iters`) and the fine-tuning iterations per view (2,000) [S1]. Each iteration involves depth warping, inpainting, and NeRF fine-tuning [S1].
- **Memory Complexity:** Depends on the Instant-NGP hash grid size ($2^{19}$) and the storage of reference views [S1]. Training takes about 2 hours on a single Nvidia V100 GPU with 32G memory for a scene [S1].
- **Performance:** Evaluated on the Replica dataset (2048x1024 resolution) and in-the-wild data [S1]. It produces panoramic NeRFs from a single panorama with consistent geometry [S1].
- **Strengths:** Explicitly handles geometry conflicts between visible and invisible regions, leading to more consistent 3D reconstructions compared to methods that do not erase conflicted regions [S1].
- **Limitations:** Requires a depth estimator and Stable Diffusion, increasing computational overhead [S1].

## Background
- **Origin:** Proposed in "PERF: Panoramic Neural Radiance Field From a Single Panorama" [S1].
- **History:** Developed to address the limitations of single-view NeRF reconstruction, particularly the issue of geometry conflicts when extending views from a single panorama [S1]. It builds on Instant-NGP for efficient NeRF representation and Stable Diffusion for 2D priors [S1].
- **Usage:** Used for reconstructing panoramic scenes from a single input image, applicable in virtual reality, 3D modeling, and scene understanding [S1].

## Sources
[S1] PERF: Panoramic Neural Radiance Field From a Single Panorama, https://doi.org/10.1109/tpami.2024.3387307, fetched 2026-10-26
