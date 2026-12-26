# Instance-NeRF

Also called: Instance Neural Radiance Field

## Overview
Instance-NeRF is a learning-based 3D instance segmentation pipeline that extends a pre-trained Neural Radiance Field (NeRF) with an additional instance field [S1]. It takes a pre-trained NeRF as input and learns to detect all objects within the underlying 3D scene, producing a bounding box, a continuous 3D mask, and a class label for each detected 3D object [S1]. Unlike Semantic-NeRF, which relies on 2D semantic mask priors that are generally consistent across views, Instance-NeRF addresses the challenge of multi-view inconsistent 2D instance masks (where the same object may receive different instance IDs in different views) without relying on 3D bounding volume priors [S1]. It achieves this by using a 3D proposal-based mask prediction network (NeRF-RCNN) to generate coarse 3D masks, projecting them to 2D to match and refine multi-view 2D segmentation maps, and then supervising the continuous instance field with these consistent 2D masks [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model $F_{\Theta_\sigma, \Theta_c}$ parameterized by density net $\Theta_\sigma$ and color branch $\Theta_c$, trained on posed RGB images [S1].
*   **Output:** A continuous instance field $G_{\Theta_\sigma, \Theta_i}$ that produces a view-independent instance label vector at any 3D position [S1]. The final pipeline outputs a continuous 3D mask (or continuous 3D segmentation) for each detected object [S1].

**Data Structures and Layout:**
The model is parameterized by three components [S1]:
1.  **Density Net ($\Theta_\sigma$):** Part of the pre-trained NeRF, outputs volume density $\sigma$ [S1].
2.  **Color Branch ($\Theta_c$):** Part of the pre-trained NeRF, outputs RGB radiance $\mathbf{c}$ [S1].
3.  **Instance Branch ($\Theta_i$):** The new component, outputs an instance label vector $\mathbf{i}$ [S1].

The instance label vector $\mathbf{i}$ is an $L$-dimensional vector, where $L$ is the number of labels including the background [S1]. The first dimension represents the background [S1].

**Formulas:**
The pre-trained NeRF is formulated as [S1]:
$$
F_{\Theta_\sigma, \Theta_c}(\mathbf{x}, \mathbf{d}) = (\sigma, \mathbf{c})
$$
where $\mathbf{x}$ is a 3D position and $\mathbf{d}$ is a viewing direction [S1].

The Instance Field is formulated as [S1]:
$$
G_{\Theta_\sigma, \Theta_i}(\mathbf{x}) = \mathbf{i}
$$
where $\mathbf{i}$ is the instance label vector [S1].

For a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$, $K$ quadrature points $\{t_k\}_{k=1}^K$ are selected within the traceable volume [S1]. The numerical quadrature to accumulate expected color $\hat{C}(\mathbf{r})$, expected depth $\hat{D}(\mathbf{r})$, and expected instance logits $\hat{I}(\mathbf{r})$ are given by [S1]:

$$
\hat{C}(\mathbf{r}) = \sum_{k=1}^{K} \hat{T}(t_k) \alpha(\sigma(t_k)\delta_k) \mathbf{c}(t_k)
$$

$$
\hat{D}(\mathbf{r}) = \sum_{k=1}^{K} \hat{T}(t_k) \alpha(\sigma(t_k)\delta_k) t_k
$$

$$
\hat{I}(\mathbf{r}) = \sum_{k=1}^{K} \hat{T}(t_k) \alpha(\sigma(t_k)\delta_k) \mathbf{i}(t_k)
$$

where $\hat{T}(t_k)$ is the transmittance, $\alpha$ is the opacity, $\sigma$ is density, $\delta_k$ is the distance between samples, $\mathbf{c}$ is radiance, and $\mathbf{i}$ is the instance label vector at point $t_k$ [S1].

**Steps:**
1.  **Pre-training:** Train a standard NeRF on posed RGB images to obtain the pre-trained model $F_{\Theta_\sigma, \Theta_c}$ [S1].
2.  **3D Proposal Generation (NeRF-RCNN):** Use a NeRF-RCNN network, extended from NeRF-RPN, which takes the extracted radiance and density field of the pre-trained NeRF as input [S1]. The NeRF-RCNN component outputs 3D bounding boxes, class labels, and discrete 3D masks for each detected object in the NeRF [S1].
3.  **2D Segmentation Generation:** Use existing panoptic segmentation models (e.g., Mask2Former) to generate 2D panoptic segmentation maps of images rendered from the NeRF [S1]. These 2D masks are generally multi-view inconsistent [S1].
4.  **Mask Matching and Refinement:** Project the discrete 3D masks from the NeRF-RCNN back to 2D from the same camera poses [S1]. Use Mask2Former and CascadePSP to match the same instance in 2D segmentation from different views and refine the resultant masks [S1]. This produces multi-view consistent 2D segmentation maps [S1].
5.  **Instance Field Training:** Train the instance field component $G_{\Theta_\sigma, \Theta_i}$ using the multi-view consistent 2D segmentation maps as supervision [S1]. This produces a continuous 3D segmentation using the instance field representation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def train_instance_field(pretrained_nerf, instance_field, camera_poses, refined_2d_masks, K):
    # pretrained_nerf: F_theta_sigma, theta_c outputs (sigma, c) [S1]
    # instance_field: G_theta_sigma, theta_i outputs i (L-dimensional vector) [S1]
    # refined_2d_masks: multi-view consistent 2D segmentation maps [S1]
    # K: number of quadrature points per ray [S1]

    for epoch in range(100): # Not given in sources
        total_loss = 0.0
        for pose, mask in zip(camera_poses, refined_2d_masks):
            # 1. Generate rays from camera pose [S1]
            # Not given in sources: standard pinhole camera projection from 4x4 pose matrix to compute ray origins and normalized directions for each pixel
            rays_o, rays_d = generate_rays_from_pose(pose)

            # 2. Sample K points along each ray using hierarchical stratified sampling [S1]
            # Not given in sources: standard NeRF hierarchical stratified sampling to produce K depth values per ray
            t_samples = hierarchical_stratified_sampling(rays_o, rays_d, K)

            # 3. Query networks at sample points [S1]
            sigma, color = pretrained_nerf(t_samples, rays_d)
            instance_logits = instance_field(t_samples)

            # 4. Compute opacity and transmittance [S1]
            # delta_k is distance between consecutive samples
            delta = [t_samples[i+1] - t_samples[i] for i in range(len(t_samples)-1)]
            delta.append(1e10) # Pad for last sample boundary
            alpha = [1.0 - math.exp(-sigma[i] * delta[i]) for i in range(len(t_samples))]
            # T_k = product_{j=1}^{k-1} (1 - alpha_j)
            T = [1.0]
            for i in range(len(alpha)-1):
                T.append(T[-1] * (1.0 - alpha[i]))

            # 5. Render expected color, depth, and instance logits [S1]
            weights = [T[i] * alpha[i] for i in range(len(t_samples))]
            rendered_color = [sum(weights[i] * color[i][j] for i in range(len(t_samples))) for j in range(3)]
            rendered_depth = sum(weights[i] * t_samples[i] for i in range(len(t_samples)))
            rendered_instance_logits = [sum(weights[i] * instance_logits[i][j] for i in range(len(t_samples))) for j in range(len(instance_logits[0]))]

            # 6. Compute loss against refined multi-view consistent 2D masks [S1]
            # Not given in sources: standard one-hot encoding and broadcasting to match rendered shape
            target_logits = map_mask_to_logits(mask, len(instance_logits[0]))
            # Not given in sources: standard log-sum-exp cross-entropy computation
            loss = cross_entropy(rendered_instance_logits, target_logits)
            total_loss += loss

        # 7. Update instance field parameters [S1]
        # Not given in sources: standard gradient descent step
        instance_field.backward(total_loss)
        instance_field.step()

    return instance_field

def generate_rays_from_pose(pose):
    # Not given in sources: standard pinhole camera projection from 4x4 pose matrix to compute ray origins and normalized directions for each pixel
    pass

def hierarchical_stratified_sampling(rays_o, rays_d, K):
    # Not given in sources: standard NeRF hierarchical stratified sampling to produce K depth values per ray
    pass

def map_mask_to_logits(mask, num_classes):
    # Not given in sources: standard one-hot encoding and broadcasting to match rendered shape
    pass

def cross_entropy(pred, target):
    # Not given in sources: standard log-sum-exp cross-entropy computation
    pass
```

**Parameters:**
*   $K$: Number of quadrature points per ray. Not given in the sources.
*   $L$: Number of instance labels including background. Not given in the sources.
*   Hierarchical stratified sampling: Used for rendering RGB color, depth, and instance label [S1].

**Edge Cases and Pitfalls:**
*   Multi-view inconsistency: 2D instance masks from different views may assign different IDs to the same object. Instance-NeRF addresses this via the 2D mask matching procedure [S1].
*   Overlapping bounding volumes: Unlike Panoptic NeRF, Instance-NeRF does not rely on 3D bounding volumes as priors, avoiding ambiguity when objects of the same class have overlapping bounding volumes [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** One of the first learning-based approaches to generate 3D instance segmentation in NeRF without using ground-truth segmentation as input [S1]. Can produce satisfactory 3D object masks on complex scenes during test time [S1]. Does not rely on 3D priors to address multi-view inconsistency [S1].
*   **Limitations:** Not given in the sources.
*   **When to use:** When 3D instance segmentation is required for a scene represented by a NeRF, especially in complex scenes with multiple objects where multi-view consistency is challenging [S1].
*   **When not to use:** When ground-truth 3D segmentation is available and a simpler supervised approach might suffice, or when computational resources are extremely limited [G].

## Background
Instance-NeRF was introduced by Yichen Liu, Benran Hu, Junkai Huang, Yu-Wing Tai, and Chi-Keung Tang from The Hong Kong University of Science and Technology, Carnegie Mellon University, and Dartmouth College [S1]. It was presented at ICCV 2023 [S1]. The work is one of the first significant attempts to perform 3D instance segmentation in NeRF without using ground-truth segmentation as input [S1]. It extends NeRF-RPN [S1] and addresses limitations identified in Semantic-NeRF and Panoptic NeRF [S1].

## Sources
[S1] Instance Neural Radiance Field, https://doi.org/10.1109/ICCV51070.2023.00079, fetched 2026-10-29
