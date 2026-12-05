# Free-View Training (FVT)
## Overview
Free-View Training (FVT) is a training strategy for generalizable 3D Gaussian Splatting that adds geometrical constraints on Gaussian localization to disentangle model performance from the specific number of input views [S1, S2]. It enables robust novel view synthesis across broader view ranges regardless of input view count by supervising image renderings in broader view interpolations [S1, S2]. Unlike standard per-scene 3DGS optimization, FVT trains on long sequences to generalize across varying view densities [S2].
## How it works
**Inputs and Outputs:**
- **Input:** A long sequence of images with known camera poses. During each training step, a subset of $T$ context views $\tilde{\omega}_g$ is randomly sampled from the sequence [S1].
- **Output:** A trained feed-forward model that predicts 3D Gaussian primitives (position, covariance, opacity, spherical harmonics) and renders novel views from the sampled inputs [S1, S2].

**Data Structures:**
- **Gaussian Primitives:** Standard 3DGS representation: mean position $\mu$, covariance (or quaternion/scale), opacity $\alpha$, and color coefficients [S1].
- **Context Views:** The sampled subset $\tilde{\omega}_g$ used for feature extraction and aggregation [S1, S2].

**Parameters:**
- $T$: Number of context views sampled per training step. Typical value: $T \in [2, 8]$ [S1].

**Steps:**
1. **Context View Sampling:** Randomly sample $T$ views from the training sequence to form the context set $\tilde{\omega}_g$ [S1].
2. **Feature Extraction & Aggregation:** Extract features from the $T$ context views and aggregate them to predict initial Gaussian triplets (position, scale, rotation) and latent features [S2].
3. **Novel View Rendering:** Render images from interpolated viewpoints between the context views using the predicted Gaussians [S1].
4. **Supervision:** Compute reconstruction loss between the rendered novel views and their ground truth images. Supervision is applied on full-resolution renderings even if lower-resolution maps are used for unprojection [S1].
5. **Optimization:** Update the network parameters (for feature extraction/aggregation) and Gaussian attributes to minimize the loss [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def free_view_training_step(sequence_images, sequence_poses, T=4):
    # Step 1: Randomly sample T context views
    indices = random.sample(range(len(sequence_images)), T)
    context_images = [sequence_images[i] for i in indices]
    context_poses = [sequence_poses[i] for i in indices]
    
    # Step 2: Feature extraction & aggregation to predict Gaussians
    # [G] Standard feed-forward network encodes views, aggregates multi-view features, and decodes Gaussian parameters
    gaussians = feature_network(context_images, context_poses)
    
    # Step 3: Define interpolated novel viewpoints
    novel_poses = interpolate_camera_poses(context_poses)
    
    # Step 4: Render novel views using standard 3DGS rasterization
    rendered_images = rasterize_gaussians(gaussians, novel_poses)
    
    # Step 5: Compute reconstruction loss against ground truth
    gt_images = [sequence_images[i] for i in range(len(sequence_images)) if i not in indices][:len(novel_poses)]
    loss = mean_l1_loss(rendered_images, gt_images)
    
    return loss

def feature_network(images, poses):
    # [G] Standard neural network forward pass for feature extraction and Gaussian parameter prediction
    return {"means": [], "covariances": [], "opacities": [], "colors": []}

def interpolate_camera_poses(poses):
    # [G] Linear interpolation between consecutive camera positions
    interpolated = []
    for i in range(len(poses) - 1):
        mid = [(poses[i].pos[j] + poses[i+1].pos[j]) / 2 for j in range(3)]
        interpolated.append(type('Pose', (), {'pos': mid})())
    return interpolated

def rasterize_gaussians(gaussians, poses):
    # [G] Standard 3DGS differentiable rasterization
    return [None] * len(poses)

def mean_l1_loss(rendered, ground_truth):
    # [G] Standard L1 reconstruction loss
    return sum(abs(r - g) for r, g in zip(rendered, ground_truth)) / len(rendered)
```

**Edge Cases and Pitfalls:**
- **Redundancy:** Overlapping views can lead to redundant Gaussians. Pixel-wise Triplet Fusion is used to eliminate this redundancy [S2].
- **Resolution:** Supervision is applied on full-resolution renderings even if lower-resolution maps are used for unprojection, to encourage high-resolution details [S1].
- **Sequence Length:** Training on long sequences is feasible due to efficient feature extraction and aggregation, but requires sufficient memory to store intermediate features [S1, S2].
## Operating characteristics
- **Time Complexity:** Training on long sequences is feasible due to efficient feature extraction and aggregation [S1]. Complexity scales with the number of sampled views $T$ and sequence length [S2].
- **Memory Complexity:** Requires storing features for $T$ views and the predicted Gaussians. Redundancy reduction helps manage memory [S2].
- **Performance:** FVT significantly contributes to depth estimation and adapting to longer input sequences [S1]. It achieves state-of-the-art novel view synthesis performance in color and depth accuracy across different numbers of input views [S2].
- **Strengths:** Disentangles performance from input view count; robust to varying view densities; efficient inference [S2].
- **Limitations:** Not given in the sources.
## Background
Free-View Training was introduced in the context of generalizable 3D Gaussian Splatting, specifically in the FreeSplat and FreeSplat++ papers [S1, S2]. It addresses the limitation of standard 3DGS, which is not designed for generalization across different scenes and view configurations [S2]. The method was developed to enable feed-forward large scene reconstruction without depth priors, leveraging multi-view feature aggregation [S2].
## Sources
[S1] FreeSplat++: Generalizable 3D Gaussian Splatting for Efficient Indoor Scene Reconstruction., https://doi.org/10.1109/tpami.2026.3665771, fetched 2026-10-26
[S2] FreeSplat: Generalizable 3D Gaussian Splatting Towards Free-View Synthesis of Indoor Scenes, https://doi.org/10.48550/arXiv.2405.17958, fetched 2026-10-29
