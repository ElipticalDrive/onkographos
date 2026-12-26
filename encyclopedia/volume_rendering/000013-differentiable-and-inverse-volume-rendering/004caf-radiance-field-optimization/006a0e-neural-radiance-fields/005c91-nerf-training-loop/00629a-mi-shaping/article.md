# MI-shaping
Also called: JacobiNeRF shaping, contrastive loss on gradients

## Overview
MI-shaping is a training technique that improves the suitability of a NeRF for semantic label propagation by applying a contrastive loss on the gradients of pixel gray values with respect to the network weights [S1]. It specifically targets the RGB linear layer to increase the mutual information between perturbed responses of semantically similar rays [S1]. Unlike standard NeRF training which only minimizes photometric error, MI-shaping explicitly aligns the gradient space of the network to reflect semantic similarity, as measured by DINO features [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model (trained for color reconstruction only), a set of training images, and corresponding DINO feature embeddings for each pixel/region [S1].
*   **Output:** A shaped NeRF model with modified weights in the RGB linear layer [S1].

**Data Structures:**
*   **NeRF Weights:** The method targets the parameters of the RGB linear layer, which is a $3 \times 128$-dimensional weight matrix in the reference implementation [S1].
*   **Ray Batch:** A batch of 64 rays sampled across all training views per epoch [S1].
*   **DINO Features:** Semantic feature vectors associated with each ray/pixel, used to compute similarity [S1].

**Algorithm Steps:**
1.  **Pre-training:** Train the NeRF using standard photometric loss (color reconstruction) for 24 hours [S1].
2.  **Ray Sampling:** For each epoch, randomly sample a batch of 64 rays across all training views [S1].
3.  **Gradient Computation:** For each ray in the batch, compute the gradient of the pixel gray value with respect to the NeRF's RGB linear layer weights [S1]. The pixel gray value is defined as the mean of the 3 RGB channels [S1].
4.  **Sample Selection:** For each sampled ray $i$, identify positive and negative samples from the other rays in the batch based on DINO feature similarity [S1]. A ray $j$ is a positive sample if its DINO feature similarity with ray $i$ is higher than a dynamic threshold $\tau$, and a negative sample if the similarity is lower than $\tau$ [S1]. The total number of samples considered for the contrastive loss for a specific ray is 64 [S1].
5.  **Threshold Adaptation:** Adjust the similarity threshold $\tau$ dynamically during training [S1]. Initialize $\tau$ within the interval $[0.5, 0.8]$ [S1]. Calculate the ratio of positive samples [G]. If the ratio of positive samples is lower than 5%, subtract 0.001 from $\tau$ [S1]. If the ratio of positive samples is larger than 15%, add 0.001 to $\tau$ [S1]. Clamp $\tau$ to remain within $[0.5, 0.8]$ [S1].
6.  **Loss Calculation:** Compute the MI-shaping loss using a contrastive formulation that correlates gradient cosine similarity with DINO feature similarity [S1]. The loss parameters are $\lambda = 0.01$ and $\gamma = 0.01$ [S1].
7.  **Optimization:** Update the NeRF weights using the Adam optimizer with an initial learning rate of $5 \times 10^{-4}$ for 10,000 epochs [S1]. This phase takes approximately 8 hours [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    a_norm = torch.nn.functional.normalize(a, p=2, dim=-1)
    b_norm = torch.nn.functional.normalize(b, p=2, dim=-1)
    return torch.sum(a_norm * b_norm, dim=-1)

def adaptive_threshold_update(threshold, pos_ratio):
    """Update threshold based on positive sample ratio."""
    if pos_ratio < 0.05:
        threshold -= 0.001
    elif pos_ratio > 0.15:
        threshold += 0.001
    return torch.clamp(threshold, min=0.5, max=0.8)

def mi_shaping_step(nerf_model, batch_rays, dino_features, threshold, optimizer):
    """
    Perform one step of MI-shaping.
    
    Args:
        nerf_model: The NeRF model.
        batch_rays: Tensor of shape (64, ...) representing 64 sampled rays.
        dino_features: Tensor of shape (64, D) containing DINO features for each ray.
        threshold: Current similarity threshold.
        optimizer: Adam optimizer for the RGB linear layer weights.
        
    Returns:
        new_threshold: Updated threshold.
    """
    optimizer.zero_grad()
    
    # 1. Forward pass to get RGB outputs
    rgb_outputs = nerf_model(batch_rays) # Shape: (64, 3)
    
    # 2. Compute gray values (mean of RGB channels)
    gray_values = torch.mean(rgb_outputs, dim=-1) # Shape: (64,)
    
    # 3. Compute gradients of gray values w.r.t. RGB linear layer weights
    rgb_linear_weights = nerf_model.rgb_linear.weight # Shape: (3, 128)
    
    gradients_per_ray = []
    for i in range(64):
        # Compute gradient of scalar gray_value[i] w.r.t. weights
        grad_i = torch.autograd.grad(
            gray_values[i], rgb_linear_weights,
            grad_outputs=torch.tensor(1.0, device=gray_values.device),
            create_graph=True, retain_graph=True
        )[0]
        gradients_per_ray.append(grad_i.flatten()) # Shape: (384,)
    gradients_per_ray = torch.stack(gradients_per_ray) # Shape: (64, 384)
    
    # 4. Compute DINO similarity matrix
    dino_sim = torch.zeros(64, 64, device=gray_values.device)
    for i in range(64):
        for j in range(64):
            dino_sim[i, j] = cosine_similarity(dino_features[i], dino_features[j])
    
    # 5. Contrastive loss on gradients
    loss = torch.tensor(0.0, device=gray_values.device)
    pos_count = 0
    neg_count = 0
    
    for i in range(64):
        for j in range(64):
            if i == j:
                continue
            grad_sim = cosine_similarity(gradients_per_ray[i], gradients_per_ray[j])
            if dino_sim[i, j] > threshold:
                loss -= grad_sim
                pos_count += 1
            else:
                loss += grad_sim
                neg_count += 1
                
    if pos_count + neg_count > 0:
        loss = loss / (pos_count + neg_count)
        
    # Loss parameters λ = 0.01 and γ = 0.01 are applied in the contrastive loss formulation [S1]
    loss = loss * 0.01
    
    loss.backward()
    optimizer.step()
    
    # 6. Update threshold based on positive sample ratio [G]
    total_pairs = 64 * 63
    num_pos = torch.sum(dino_sim > threshold).item()
    pos_ratio = num_pos / total_pairs
    new_threshold = adaptive_threshold_update(threshold, pos_ratio)
    
    return new_threshold

# Training Loop Example
# 1. Pre-train NeRF for 24 hours with photometric loss
# 2. Initialize threshold = 0.65 (midpoint of [0.5, 0.8])
# 3. For epoch in range(10000):
#       batch_rays, dino_features = sample_batch()
#       threshold = mi_shaping_step(nerf_model, batch_rays, dino_features, threshold, optimizer)
```

**Edge Cases and Pitfalls:**
*   **Threshold Clamping:** The threshold must be strictly clamped to $[0.5, 0.8]$ after each adjustment to prevent divergence [S1].
*   **Gradient Precision:** Computing gradients of pixel gray values with respect to the RGB linear layer weights requires careful handling of the backpropagation through the volume rendering process [S1].
*   **Memory Usage:** The MI-shaping phase consumes approximately 1350 MB of memory [S1].

## Operating characteristics
*   **Time Complexity:** The MI-shaping phase takes approximately 8 hours to complete [S1]. This is significantly faster than Semantic-NeRF and DINO-NeRF, which take 28 hours [S1].
*   **Memory Complexity:** The method requires approximately 1350 MB of memory during the shaping phase [S1].
*   **Performance:** On the Replica dataset, the PSNR for novel view synthesis is 18.79 for J-NeRF (with MI-shaping) compared to 18.88 for standard NeRF [S1]. The shaping does not degrade view synthesis quality [S1].
*   **Strengths:** Improves semantic label propagation performance significantly compared to plain NeRF [S1]. Faster training than comparable semantic NeRF methods [S1].
*   **Limitations:** Requires pre-training the NeRF for color reconstruction first [S1]. Relies on DINO features for similarity, which may not be available for all scenes without pre-computation [S1].

## Background
MI-shaping was introduced in the JacobiNeRF paper [S1]. It is based on the observation that the mutual information between pixel gradients under perturbation is positively correlated with the cosine similarity of their gradients with respect to perturbed network weights [S1]. The method was developed to enhance the NeRF's suitability for semantic segmentation label propagation [S1].

## Sources
[S1] JacobiNeRF: NeRF Shaping with Mutual Information Gradients, https://doi.org/10.1109/cvpr52729.2023.01583, fetched 2026-10-29
