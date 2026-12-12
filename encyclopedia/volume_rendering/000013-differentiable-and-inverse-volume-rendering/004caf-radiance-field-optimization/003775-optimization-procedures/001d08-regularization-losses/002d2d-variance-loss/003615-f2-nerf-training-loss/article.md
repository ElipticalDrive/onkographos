# F2-NeRF Training Loss

Also called: F2-NeRF Loss, F2-NeRF Loss Function, F2-NeRF Regularization, F2-NeRF training objective

## Overview
The F2-NeRF training loss is a composite objective function for optimizing neural radiance fields with multiresolution hash encoding [S1][S2, unofficial]. It extends the standard reconstruction loss with two regularization terms: a disparity loss that penalizes excessively large inverse depths to reduce floating artifacts, and a total variation loss that encourages feature consistency at the borders of neighboring octree nodes [S1][S2, unofficial]. Unlike standard NeRF losses that only enforce photometric accuracy, this method explicitly addresses geometric instability in free-trajectory and unbounded volume rendering [S1][S2, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
- Rendered color $c(r)$ for a batch of rays $r$ [S1][S2, unofficial].
- Ground truth color $c_{gt}$ for the corresponding pixels [S1][S2, unofficial].
- Volume rendering weights $w_i$ and sampled distances $t_i$ (inverse depth) for each ray [S1][S2, unofficial].
- A multiresolution hash grid storing feature vectors, indexed by octree node coordinates [S1][S2, unofficial].
- Hyperparameters: $\lambda_{\text{Disp}}$, $\lambda_{\text{TV}}$, $\epsilon$ [S1][S2, unofficial].

**Outputs:**
- Scalar training loss $\mathcal{L}$ [S1][S2, unofficial].

### Data Structures
The method relies on the multiresolution hash grid described in the parent article [Variance Loss](5449-variance-loss.md) [S1][S2, unofficial].
- **Hash Table:** Contains feature vectors [S1][S2, unofficial]. In the standard F2-NeRF implementation, the hash table has 16 levels, with each level containing $2^{19}$ feature vectors of dimension 2 [S1]. The fetched feature vector size is 32 (16 levels $\times$ 2 dimensions) [S1].
- **Octree Nodes:** The spatial domain is discretized into octree nodes [S1][S2, unofficial]. The total variation loss requires identifying borders between neighboring nodes [S1].

### Formulas
The total loss is defined as [S1][S2, unofficial]:

$$
\mathcal{L} = \mathcal{L}_{\text{recon}} + \lambda_{\text{Disp}} \mathcal{L}_{\text{Disp}} + \lambda_{\text{TV}} \mathcal{L}_{\text{TV}}
$$

1.  **Reconstruction Loss ($\mathcal{L}_{\text{recon}}$):**
    $$
    \mathcal{L}_{\text{recon}}(c(r), c_{gt}) = \sqrt{\sum_p (c(r)_p - c_{gt,p})^2 + \epsilon}
    $$
    where $p$ indexes the pixel channels (RGB), and $\epsilon = 10^{-4}$ [S1][S2, unofficial].

2.  **Disparity Loss ($\mathcal{L}_{\text{Disp}}$):**
    $$
    \mathcal{L}_{\text{Disp}} = \frac{1}{n_r} \sum_{k=1}^{n_r} \text{disp}_k^2
    $$
    where $n_r$ is the number of rays, and the disparity for ray $k$ is:
    $$
    \text{disp}_k = \sum_i w_i t_i
    $$
    Here, $w_i$ are the volume rendering weights and $t_i$ are the sampled inverse distances (disparities) [S1][S2, unofficial].

3.  **Total Variation Loss ($\mathcal{L}_{\text{TV}}$):**
    $$
    \mathcal{L}_{\text{TV}} = \frac{1}{n_b} \sum_{k=1}^{n_b} \| \text{feat}_0^k - \text{feat}_1^k \|_2^2
    $$
    where $n_b$ is the number of border points sampled, and $\text{feat}_0^k, \text{feat}_1^k$ are the feature vectors fetched from the hash table for the two neighboring octree nodes adjacent to point $k$ [S1][S2, unofficial].

### Parameters
- $\epsilon$: Constant for numerical stability in reconstruction loss. Value: $10^{-4}$ [S1][S2, unofficial].
- $\lambda_{\text{Disp}}$: Weight for disparity loss.
    - LLFF dataset: $2.5 \times 10^{-4}$ [S1].
    - Free and NeRF-360-V2 datasets: $10^{-3}$ [S1].
- $\lambda_{\text{TV}}$: Weight for total variation loss.
    - LLFF, Free, and NeRF-360-V2 datasets: $10^{-1}$ [S1].
- $n_b$: Number of border points sampled for TV loss. Value: 8192 [S1][S2, unofficial].

### Steps
1.  **Compute Reconstruction Loss:** For each ray in the batch, calculate the pixel-wise difference between the rendered color $c(r)$ and ground truth $c_{gt}$ [S1][S2, unofficial]. Compute the root mean squared error with the epsilon offset [S1][S2, unofficial].
2.  **Compute Disparity Loss:** For each ray, compute the disparity as the weighted sum of sampled inverse distances: $\text{disp} = \sum_i w_i t_i$ [S1]. Square this value for each ray [S1]. Average the squared disparities over all $n_r$ rays in the batch [S1].
3.  **Compute Total Variation Loss:** Randomly sample $n_b = 8192$ points located on the borders of octree nodes [S1]. For each sample point $k$, identify the two neighboring octree nodes $i$ and $j$ sharing the border [S1]. Fetch the feature vector $\text{feat}_0^k$ from the hash table using the hash function conditioned on node $i$ [S1]. Fetch the feature vector $\text{feat}_1^k$ from the hash table using the hash function conditioned on node $j$ [S1]. Compute the squared L2 distance between these two feature vectors: $\| \text{feat}_0^k - \text{feat}_1^k \|_2^2$ [S1]. Average these squared distances over all $n_b$ border points [S1].
4.  **Combine Losses:** Compute the final loss: $\mathcal{L} = \mathcal{L}_{\text{recon}} + \lambda_{\text{Disp}} \mathcal{L}_{\text{Disp}} + \lambda_{\text{TV}} \mathcal{L}_{\text{TV}}$ [S1][S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def f2_nerf_training_loss(rendered_colors, ground_truth_colors, 
                          rendering_weights, sampled_inverse_distances,
                          hash_table, octree_node_ids, 
                          lambda_disp, lambda_tv, epsilon=1e-4):
    """
    Compute the F2-NeRF training loss.
    
    Args:
        rendered_colors: List of lists, shape (num_rays, 3), rendered RGB values.
        ground_truth_colors: List of lists, shape (num_rays, 3), ground truth RGB values.
        rendering_weights: List of lists, shape (num_rays, num_samples), weights w_i.
        sampled_inverse_distances: List of lists, shape (num_rays, num_samples), inverse depths t_i.
        hash_table: Dictionary or array mapping node IDs to feature vectors (length 32).
        octree_node_ids: List of tuples, shape (num_border_points, 2), indices of neighboring nodes.
        lambda_disp: Weight for disparity loss.
        lambda_tv: Weight for total variation loss.
        epsilon: Constant for reconstruction loss.
        
    Returns:
        total_loss: Scalar loss value.
    """
    num_rays = len(rendered_colors)
    
    # 1. Reconstruction Loss
    # L_recon = mean(sqrt(sum((c(r) - c_gt)^2) + epsilon))
    recon_sum = 0.0
    for r in range(num_rays):
        channel_diff_sq_sum = 0.0
        for p in range(3):
            diff = rendered_colors[r][p] - ground_truth_colors[r][p]
            channel_diff_sq_sum += diff * diff
        recon_sum += math.sqrt(channel_diff_sq_sum + epsilon)
    l_recon = recon_sum / num_rays
    
    # 2. Disparity Loss
    # disp_k = sum(w_i * t_i)
    # L_Disp = mean(disp_k^2)
    disp_sq_sum = 0.0
    for r in range(num_rays):
        disp = 0.0
        for s in range(len(rendering_weights[r])):
            disp += rendering_weights[r][s] * sampled_inverse_distances[r][s]
        disp_sq_sum += disp * disp
    l_disp = disp_sq_sum / num_rays
    
    # 3. Total Variation Loss
    # Sample n_b = 8192 border points. 
    # feat_0 and feat_1 are fetched from hash_table using two different hash functions 
    # conditioned on the two neighboring octree nodes.
    num_border_points = len(octree_node_ids)
    tv_diff_sq_sum = 0.0
    for k in range(num_border_points):
        node_0_id = octree_node_ids[k][0]
        node_1_id = octree_node_ids[k][1]
        # Standard hash grid implementations use two distinct hash functions for 
        # neighboring nodes to compute features [G].
        feat_0 = hash_table[node_0_id]
        feat_1 = hash_table[node_1_id]
        diff_sq = 0.0
        for d in range(len(feat_0)):
            diff = feat_0[d] - feat_1[d]
            diff_sq += diff * diff
        tv_diff_sq_sum += diff_sq
    l_tv = tv_diff_sq_sum / num_border_points
    
    # 4. Combine
    total_loss = l_recon + lambda_disp * l_disp + lambda_tv * l_tv
    
    return total_loss
```

### Edge Cases and Pitfalls
- **Hash Collisions:** The total variation loss relies on fetching features from neighboring nodes [S1]. If the hash table has collisions, the fetched features may not accurately represent the true node features, potentially leading to incorrect gradient signals [S1].
- **Numerical Stability:** The reconstruction loss uses a square root [S1]. Ensure $\epsilon$ is added before the square root to avoid NaN gradients when the error is zero or near-zero [S1][S2, unofficial].

## Operating characteristics

### Time and Memory Complexity
- **Reconstruction Loss:** $O(N_r \cdot C)$, where $N_r$ is the number of rays and $C$ is the number of color channels (typically 3) [S1][S2, unofficial].
- **Disparity Loss:** $O(N_r \cdot N_s)$, where $N_s$ is the number of samples per ray [S1][S2, unofficial].
- **Total Variation Loss:** $O(N_b \cdot D)$, where $N_b$ is the number of border points (fixed at 8192) and $D$ is the feature dimension (32) [S1][S2, unofficial]. The hash lookup is $O(1)$ on average [S1][S2, unofficial].
- **Memory:** The dominant memory cost is the hash table itself [S1][S2, unofficial]. The loss computation adds minimal overhead, storing intermediate tensors for gradients [S1][S2, unofficial].

### Measured Performance
- Evaluated on LLFF, Free, and NeRF-360-V2 datasets [S1].
- The disparity loss is particularly effective in reducing floating artifacts in unbounded scenes with free camera trajectories, where traditional NeRFs often fail [S1][S2, unofficial].
- The total variation loss improves spatial smoothness, reducing noise and artifacts at octree node boundaries [S1][S2, unofficial].

### Strengths and Limitations
- **Strengths:**
    - Effectively reduces floating artifacts in unbounded scenes [S1][S2, unofficial].
    - Enforces spatial coherence across octree nodes, improving visual quality [S1][S2, unofficial].
    - Computationally efficient as it operates on pre-computed rendering weights and hash features [S1][S2, unofficial].
- **Limitations:**
    - Requires careful tuning of hyperparameters ($\lambda_{\text{Disp}}$, $\lambda_{\text{TV}}$) for different datasets [S1][S2, unofficial].
    - May introduce bias towards smoother scenes if weights are too high [S1][S2, unofficial].

### When to Use
- Use when training NeRFs with multiresolution hash encoding (e.g., Instant-NGP, F2-NeRF) on unbounded scenes or scenes with free camera trajectories [S1][S2, unofficial].
- Use when floating artifacts are a significant issue in the rendered images [S1][S2, unofficial].
- Do not use if the scene is bounded and well-constrained, as the disparity loss may be unnecessary [S1][S2, unofficial].

## Background

### Origin
The F2-NeRF training loss was introduced in the paper "F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories" by Wang et al., published at CVPR 2023 [S1][S2, unofficial]. The paper addresses the challenge of training neural radiance fields on unbounded scenes with free camera trajectories, where traditional methods suffer from floating artifacts and poor generalization [S1][S2, unofficial].

### History and Development
- The method builds upon Instant-NGP's multiresolution hash encoding [S1][S2, unofficial].
- The disparity loss is inspired by the need to regularize depth estimates in unbounded scenes [S1][S2, unofficial].
- The total variation loss is adapted from image processing techniques to enforce smoothness in the neural field representation [S1][S2, unofficial].

### Applications
- Novel view synthesis in unbounded environments [S1][S2, unofficial].
- Scenes with free camera trajectories, such as indoor spaces or outdoor environments with arbitrary camera paths [S1][S2, unofficial].

## Sources

[S1] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://doi.org/10.1109/cvpr52729.2023.00404, fetched 2026-10-26
[S2] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://openaccess.thecvf.com/content/CVPR2023/html/Wang_F2-NeRF_Fast_Neural_Radiance_Field_Training_With_Free_Camera_Trajectories_CVPR_2023_paper.html, fetched 2026-10-27 (unofficial)
