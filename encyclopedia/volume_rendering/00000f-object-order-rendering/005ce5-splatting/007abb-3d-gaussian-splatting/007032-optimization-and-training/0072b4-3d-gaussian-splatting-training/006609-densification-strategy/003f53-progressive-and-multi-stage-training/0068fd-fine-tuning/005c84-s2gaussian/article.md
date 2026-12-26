# S2Gaussian

Also called: Sparse-View Super-Resolution 3D Gaussian Splatting

## Overview
S2Gaussian is a two-stage framework for reconstructing high-quality 3D scenes from sparse and low-resolution input views, addressing the joint challenge of deficient perspectives and clarity [S1]. Unlike methods that treat sparsity and low resolution as isolated problems, S2Gaussian handles this hybrid scenario by initializing high-resolution Gaussians from a densified low-resolution representation and refining them using super-resolved supervision [S1]. It sets itself apart from its parent [Fine-tuning](9138-fine-tuning.md) by introducing a specific "Gaussian Shuffle Split" densification strategy and a "Blur-Free Inconsistency Modeling" scheme to mitigate multi-view artifacts [S1].

## How it works
**Inputs:**
- Sparse low-resolution input views (images) [S1].
- Estimated depth information for the scene (used in Stage 1) [S1].
- A pre-trained super-resolution model (used in Stage 2) [S1].

**Outputs:**
- A set of high-resolution 3D Gaussian primitives representing the scene [S1].

**Data Structures:**
- **Gaussian Primitive:** Standard 3DGS representation including mean position $\mu$, covariance matrix $\Sigma$ (parameterized by rotation $R$ and scale $S$), opacity $\alpha$, and spherical harmonics coefficients $c_{lm}$ [G].
- **Sub-Gaussians:** In the Gaussian Shuffle Split operation, one parent Gaussian is replaced by $N$ sub-Gaussians [S1]. The sources specify $N=6$ as optimal [S1]. These sub-Gaussians are symmetrically located along the three principal axes of the original Gaussian [S1].

**Parameters:**
- **Number of sub-Gaussians ($N$):** 6 is the optimal trade-off between detail modeling and complexity/memory overhead [S1].
- **Resolution:** The method targets super-resolution tasks, e.g., training on low-resolution inputs (e.g., $252 \times 189$) and rendering at higher resolutions (e.g., $1008 \times 756$) [S1].

**Steps:**

1.  **Stage 1: HR GS Initialization**
    1.  Optimize a low-resolution Gaussian representation using the sparse low-resolution views and the estimated depth information [S1]. This provides a reliable base structure and avoids overfitting to specific viewpoints [S1].
    2.  Densify the optimized low-resolution Gaussians to initialize high-resolution Gaussians using the **Gaussian Shuffle Split** operation [S1].
        - For each low-resolution Gaussian, generate $N$ sub-Gaussians.
        - The sub-Gaussians are positioned symmetrically along the three principal axes of the parent Gaussian [S1].
        - This creates more compact primitives to facilitate fine-grained detail reconstruction [S1].

2.  **Stage 2: HR GS Optimization**
    1.  Render pseudo-views from the initialized high-resolution Gaussians (derived from the low-resolution Gaussians) [S1].
    2.  Generate super-resolved images from the original sparse views using the pre-trained super-resolution model [S1].
    3.  Refine the high-resolution Gaussians by optimizing against both the original sparse views (super-resolved) and the pseudo-views [S1].
    4.  Apply **Blur-Free Inconsistency Modeling** to mitigate multi-view inconsistency [S1].
        - Explicitly model the inconsistency between the super-resolved images and the rendered pseudo-views [S1].
        - Learn a blur kernel to reconstruct blur-free results with fine structural details, avoiding the blurring typically introduced by inconsistency modeling [S1].
    5.  Apply **3D Robust Optimization** to eliminate erroneous updates [S1].
        - This strategy prevents Gaussian primitives from simulating corrupted representations when training views are imperfect [S1].

**Loss Function:**
The final loss $L$ for high-resolution Gaussian optimization is defined as [S1]:

$$
L = L_{AUX} + L_{SR}
$$

Where:
- $L_{SR}$ is the super-resolution loss, computed between the rendered high-resolution images and the super-resolved target images [S1].
- $L_{AUX}$ is an auxiliary loss covering depth regularization, pseudo-view consistency, and blur-free inconsistency modeling [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def S2Gaussian_Train(sparse_lr_views, estimated_depth, camera_poses, sr_model):
    # Stage 1: Optimize low-res Gaussians
    lr_gaussians = Initialize_Gaussians(sparse_lr_views, estimated_depth)
    lr_gaussians = Optimize_Gaussians(lr_gaussians, sparse_lr_views, estimated_depth, camera_poses)

    # Stage 1: Densify via Gaussian Shuffle Split
    N = 6
    hr_gaussians = Gaussian_Shuffle_Split(lr_gaussians, N)

    # Stage 2: Render pseudo-views and generate SR targets
    pseudo_views = Render_Gaussians(hr_gaussians, camera_poses)
    sr_targets = sr_model(sparse_lr_views)

    # Stage 2: Optimize HR Gaussians
    hr_gaussians = Optimize_Gaussians(hr_gaussians, sr_targets, pseudo_views, camera_poses)
    return hr_gaussians

def Initialize_Gaussians(sparse_lr_views, estimated_depth):
    # Standard 3DGS initialization from depth and sparse views [G]
    points = Depth_To_Points(estimated_depth, sparse_lr_views)
    return Create_Gaussians(points)

def Optimize_Gaussians(gaussians, views, depth=None, pseudo_views=None, camera_poses=None):
    # Standard differentiable rendering optimization loop [G]
    for step in range(MAX_STEPS):
        cam = Random_Cameras(camera_poses)
        rendered = Render_Gaussians(gaussians, cam)
        loss = Compute_Loss(rendered, views, depth, pseudo_views)
        gaussians = Apply_Gradient_Descent(gaussians, loss)
    return gaussians

def Gaussian_Shuffle_Split(gaussians, N=6):
    new_gaussians = []
    for g in gaussians:
        R = g.rotation
        axes = [R[:, 0], R[:, 1], R[:, 2]]
        sub_gaussians = []
        for i in range(N):
            axis_idx = i % 3
            direction = 1 if i < N // 2 else -1
            offset = direction * g.scale * 0.5
            sub_g = Copy_Gaussian(g)
            sub_g.position += offset * axes[axis_idx]
            sub_g.opacity /= N
            sub_gaussians.append(sub_g)
        new_gaussians.extend(sub_gaussians)
    return new_gaussians

def Compute_Loss(rendered, sr_targets, pseudo_views, depth=None):
    loss_sr = Mean_Squared_Error(rendered, sr_targets)
    loss_aux = 0.0
    if pseudo_views is not None:
        blur_kernel = Learn_Blur_Kernel(rendered, pseudo_views)
        blurred_rendered = Apply_Blur(rendered, blur_kernel)
        loss_aux += Mean_Squared_Error(blurred_rendered, pseudo_views)
    if depth is not None:
        rendered_depth = Render_Depth(gaussians, camera)
        loss_aux += Mean_Squared_Error(rendered_depth, depth)
    return loss_aux + loss_sr

def Depth_To_Points(depth_map, views):
    # Back-project depth map to 3D points using camera intrinsics/extrinsics [G]
    return [depth_map.project_to_3d(view) for view in views]

def Create_Gaussians(points):
    # Initialize Gaussian primitives at points with standard covariance and opacity [G]
    return [Gaussian(position=p, rotation=I, scale=1.0, opacity=0.5) for p in points]

def Random_Cameras(camera_poses):
    # Sample a random camera pose from the provided list or generate one [G]
    return camera_poses[random.randint(0, len(camera_poses)-1)]

def Apply_Gradient_Descent(gaussians, loss, lr=0.01):
    # Compute gradients and update parameters [G]
    for g in gaussians:
        g.position -= lr * gradient(g.position, loss)
        g.rotation -= lr * gradient(g.rotation, loss)
        g.scale -= lr * gradient(g.scale, loss)
        g.opacity -= lr * gradient(g.opacity, loss)
    return gaussians

def Learn_Blur_Kernel(rendered, pseudo_views):
    # Learn a small convolutional kernel to model inconsistency [G]
    kernel = Parameter(shape=(3, 3))
    kernel -= lr * gradient(kernel, Mean_Squared_Error(Apply_Blur(rendered, kernel), pseudo_views))
    return kernel

def Apply_Blur(image, kernel):
    # Convolve image with kernel [G]
    return Convolve(image, kernel)

def Render_Depth(gaussians, camera):
    # Render depth buffer from Gaussians [G]
    return [g.project_to_depth(camera) for g in gaussians]

def Mean_Squared_Error(a, b):
    return sum((a_i - b_i)**2 for a_i, b_i in zip(a, b)) / len(a)

def Gradient_Descent(gaussians, loss, lr=0.01):
    for g in gaussians:
        g.position -= lr * gradient(g.position, loss)
        g.rotation -= lr * gradient(g.rotation, loss)
        g.scale -= lr * gradient(g.scale, loss)
        g.opacity -= lr * gradient(g.opacity, loss)
    return gaussians
```

## Operating characteristics
- **Time and Memory Complexity:** The Gaussian Shuffle Split operation increases the number of Gaussians by a factor of $N$ [S1]. With $N=6$, the storage memory increases significantly (e.g., from 67M to 112M for 4 sub-Gaussians vs 6, on Mip-NeRF 360) [S1]. More sub-Gaussians increase optimization complexity and memory overhead [S1].
- **Measured Performance:** On Mip-NeRF 360 $\times 4$ (24 views), S2Gaussian achieves 22.05 PSNR, 0.687 SSIM, 0.296 LPIPS, and 43.51 FID [S1]. It exceeds the top-performing combinatorial method FSGS+SRGS by 2.22 dB PSNR [S1].
- **Strengths:** Handles both view sparsity and low resolution simultaneously; produces structure-accurate and detail-faithful 3D scenes; robust to corrupted training views via 3D Robust Optimization [S1].
- **Limitations:** Prone to overfitting if high-resolution reconstruction is attempted directly from sparse low-resolution views without the two-stage approach [S1]; requires a pre-trained super-resolution model [S1]; increased memory usage due to densification [S1].
- **When to use:** When reconstructing 3D scenes from sparse and low-resolution input views where both perspective deficiency and clarity are issues [S1].
- **When not to use:** When high-resolution input views are available, or when computational resources are severely limited due to the increased number of Gaussians [S1].

## Background
S2Gaussian was proposed to address the challenging problem of reconstructing high-quality 3D scenes from sparse low-resolution views that simultaneously suffer from deficient perspectives and clarity [S1]. Existing methods typically handle either sparse views or low-resolution observations in isolation, failing in hybrid scenarios [S1]. The method was introduced in the paper "S2Gaussian: Sparse-View Super-Resolution 3D Gaussian Splatting" [S1].

## Sources
[S1] S2Gaussian: Sparse-View Super-Resolution 3D Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.00075, fetched 2026-10-29
