# Hierarchical Semantic Guidance

## Overview
Hierarchical Semantic Guidance (HSG) is a regularization method for neural radiance field optimization that enforces semantic consistency between rendered novel views and ground-truth reference images using a coarse-to-fine sampling strategy [S1, unofficial]. It addresses the limitation of standard CLIP-based semantic priors, which fail to provide effective supervision when rendered images are blurry or low-frequency during early training stages [S1, unofficial]. By aligning the semantic content of rendered images with original images of the same effective scale, HSG stabilizes training and improves detail recovery in sparse-view scenarios [S1, unofficial].

## How it works
HSG augments the standard radiance field loss with a semantic consistency term derived from CLIP features [S1, unofficial]. Unlike global image-level comparisons, HSG computes similarity on a grid of pixels sampled with a stride that decreases over training iterations, transitioning from coarse global structure to fine local details [S1, unofficial].

**Inputs and Outputs**
*   **Inputs:**
    *   Radiance field parameters $\Theta$ (coarse and fine models) [G].
    *   A randomly selected known camera pose from the training set [S1, unofficial].
    *   Ground-truth image $\hat{C}_i$ corresponding to the selected pose [S1, unofficial].
    *   Hyperparameters: $s_{max}$ (max stride), $N_{hsg}$ (iterations for full sampling), current iteration $i$ [S1, unofficial].
*   **Outputs:**
    *   Gradient updates for $\Theta$ based on the semantic loss $\mathcal{L}_{sem}$ [G].

**Data Structures**
*   **Rendered Image $\hat{C}_{sem}$:** An RGB image rendered from the radiance field using the selected camera pose [G].
*   **Pixel Grid $P(s_i)$:** A set of 2D pixel coordinates $(u, v)$ sampled from the image plane with stride $s_i$ [S1, unofficial].
*   **Feature Vectors $\phi_{sem}, \phi_i$:** High-dimensional vectors output by the CLIP image encoder [S1, unofficial].

**Numbered Steps**
1.  **Random Pose Selection:** Randomly select a known camera pose from the training dataset [S1, unofficial].
2.  **Rendering:** Render an image $\hat{C}_{sem}$ from the selected pose using the current radiance field parameters [G].
3.  **Stride Calculation:** Compute the current sampling stride $s_i$ based on the current training iteration $i$ and total iterations $N_{hsg}$:
    $$
    s_i = \max\left(\left\lceil s_{max} \cdot \frac{1 + \cos((i/N_{hsg})\pi)}{2} \right\rceil, 1\right)
    $$
    where $\lceil \cdot \rceil$ is the ceiling operation [S1, unofficial].
4.  **Grid Sampling:** Define the set of pixel locations $P(s_i)$ to sample:
    $$
    P(s_i) = \{(u, v) \mid u \in [0, H, \text{stride} = s_i], v \in [0, W, \text{stride} = s_i]\}
    $$
    where $H$ and $W$ are the height and width of the image [S1, unofficial].
5.  **Feature Encoding:** Encode the rendered image $\hat{C}_{sem}$ and the ground-truth image $\hat{C}_i$ using the CLIP image encoder $f_{clip}$ to obtain feature vectors $\phi_{sem}$ and $\phi_i$:
    $$
    \phi_{sem} = f_{clip}(\hat{C}_{sem}), \quad \phi_i = f_{clip}(\hat{C}_i)
    $$
    [S1, unofficial].
6.  **Loss Computation:** Compute the cosine similarity loss between $\phi_{sem}$ and $\phi_i$ [S1, unofficial]. The gradients from this loss are backpropagated through the rendering process to update the radiance field [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def hierarchical_semantic_guidance_step(
    radiance_field, 
    training_data, 
    clip_encoder, 
    current_iteration, 
    total_hsg_iterations, 
    max_stride, 
    image_height, 
    image_width
):
    # 1. Randomly select a known camera pose
    pose_index = random.randint(0, len(training_data) - 1)
    camera_pose = training_data[pose_index].pose
    ground_truth_image = training_data[pose_index].image
    
    # 2. Render image from the selected pose
    rendered_image = radiance_field.render(camera_pose)
    
    # 3. Calculate current stride s_i
    cosine_term = (1 + math.cos((current_iteration / total_hsg_iterations) * math.pi)) / 2
    raw_stride = max_stride * cosine_term
    current_stride = max(math.ceil(raw_stride), 1)
    
    # 4. Define pixel grid P(s_i)
    u_coords = range(0, image_height + current_stride, current_stride)
    v_coords = range(0, image_width + current_stride, current_stride)
    pixel_grid = [(u, v) for u in u_coords for v in v_coords]
    
    # 5. Encode images using CLIP
    feature_rendered = clip_encoder.encode(rendered_image)
    feature_ground_truth = clip_encoder.encode(ground_truth_image)
    
    # 6. Compute cosine similarity loss
    dot_product = sum(a * b for a, b in zip(feature_rendered, feature_ground_truth))
    norm_rendered = math.sqrt(sum(x ** 2 for x in feature_rendered))
    norm_ground_truth = math.sqrt(sum(x ** 2 for x in feature_ground_truth))
    
    cosine_sim = dot_product / (norm_rendered * norm_ground_truth + 1e-8)
    semantic_loss = 1 - cosine_sim
    
    # 7. Backpropagate to get gradients
    # Standard automatic differentiation computes gradients for radiance_field.parameters
    return semantic_loss

import random
```

**Parameters**
*   $s_{max}$: Maximum sampling stride. Typical value: $0.1 \cdot \min(H, W)$ [S1, unofficial].
*   $N_{hsg}$: Number of iterations until full pixels are sampled. Typical value: 50% of total training iterations [S1, unofficial].
*   $\lambda$: Weighting factor for the prior loss in the total objective $\mathcal{L}_{total} = \mathcal{L}_{rgb} + \lambda \mathcal{L}_{prior}$. Typical value: 0.2 [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Resolution Mismatch:** Standard CLIP semantic consistency is limited for multi-resolution images; cosine similarity decreases sharply with down-sampling rates, especially in complex real-world scenes [S1, unofficial]. HSG mitigates this by ensuring the rendered image and ground-truth image are compared at the same effective scale via the coarse-to-fine grid [S1, unofficial].
*   **Early Training Blur:** Rendered images at the start of training are blurry and resemble low-resolution images, making direct comparison with high-resolution ground truth ineffective [S1, unofficial]. The coarse-to-fine strategy starts with down-sampled (coarse) features, which are more comparable to the blurry renders [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial]. The method adds overhead proportional to the cost of CLIP encoding and the number of sampled pixels, which increases as the stride decreases, reaching full resolution at $N_{hsg}$ iterations [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial]. The method requires storing the CLIP model and feature vectors, but no additional large data structures are needed beyond the standard radiance field storage [G].
*   **Strengths:** The method improves semantic consistency in sparse-view settings where geometric cues are insufficient [S1, unofficial]. It stabilizes training by providing meaningful gradients early on [G].
*   **Limitations:** The method relies on the quality of the CLIP encoder [G]. It is computationally expensive due to CLIP inference [G]. Its effectiveness depends on the choice of $N_{hsg}$ and $s_{max}$ [S1, unofficial].
*   **When to use:** The method is suited for sparse-view novel view synthesis where semantic consistency is crucial for high-fidelity synthesis [S1, unofficial].
*   **When not to use:** The method is not recommended for dense-view scenarios where standard photometric loss is sufficient, or when computational resources are severely limited [G].

## Background
Hierarchical Semantic Guidance was proposed in the HG3-NeRF paper [S1, unofficial]. It builds upon the observation that semantic consistency varies across images of different resolutions and that neural radiance fields learn coarse-to-fine scene representations [S1, unofficial]. The method was introduced to address the misalignment between blurry early-stage renders and high-resolution ground truth images when using global semantic priors [S1, unofficial].

## Sources
[S1] HG3-NeRF: Hierarchical Geometric, Semantic, and Photometric Guided Neural Radiance Fields for Sparse View Inputs, https://doi.org/10.48550/arXiv.2401.11711, fetched 2026-10-29 (unofficial)
