# Instance Segmentation Loss

Also called: Instance Field Training, Instance Loss

## Overview
Instance Segmentation Loss trains the instance branch of a radiance field to produce 3D-consistent instance segmentation maps by minimizing a cross-entropy loss against multi-view 2D ground truth labels [S1]. It addresses the inherent 3D inconsistency of 2D segmentation predictions by combining instance classification with a depth-aware smoothness regularization term [S1]. Unlike [IoU Loss](7110-iou-loss.md), which measures overlap on discrete voxel grids, this method operates on continuous ray-based volume predictions and is specifically designed for differentiable volume rendering pipelines where the density and color fields are pre-trained [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A pre-trained radiance field model with fixed density network $\Theta_\sigma$ and color branch $\Theta_c$ [S1]. A set of multi-view 2D instance segmentation maps (ground truth) [S1].
*   **Outputs:** Optimized instance branch parameters $\Theta_i$ [S1].

**Data Structures:**
The method uses a ray-based sampling structure. For each pixel in a training view, a ray $r(t) = o + td$ is defined, where $o$ is the camera center and $d$ is the viewing direction [S1].
*   **Quadrature Points:** $K$ points $\{t_k\}_{k=1}^K$ are sampled along the ray within the traceable volume [S1].
*   **Instance Logits:** For each point $t_k$, the instance branch outputs a vector $i(t_k)$ [S1].
*   **Accumulated Instance Logits:** The volume prediction $\hat{I}(r)$ for a ray is computed via numerical quadrature:
    $$ \hat{I}(r) = \sum_{k=1}^{K} \hat{T}(t_k) \alpha(\sigma(t_k) \delta_k) i(t_k) $$
    where $\hat{T}(t_k) = \exp\left(-\sum_{a=1}^{k-1} \sigma(t_a) \delta_a\right)$ is the transmittance, $\alpha(x) = 1 - \exp(-x)$ is the opacity, and $\delta_k = t_{k+1} - t_k$ is the distance between samples [S1].
*   **Probability Map:** The predicted instance probability $\hat{p}_l(r)$ for class $l$ is obtained by applying softmax to $\hat{I}(r)$ [S1].

**Numbered Steps:**
1.  **Freeze Radiance Fields:** Keep $\Theta_\sigma$ and $\Theta_c$ fixed. Only optimize $\Theta_i$ [S1].
2.  **Ray Sampling:** For each training image, generate rays for all pixels. Sample $K$ quadrature points along each ray [S1].
3.  **Forward Pass:** Query the fixed density network for $\sigma(t_k)$ and the instance branch for $i(t_k)$ at each sample point [S1].
4.  **Volume Rendering:** Compute the accumulated instance logits $\hat{I}(r)$ using the quadrature formula above [S1].
5.  **Probability Calculation:** Apply softmax to $\hat{I}(r)$ to get $\hat{p}_l(r)$ for each class $l$ [S1].
6.  **Loss Computation:** Calculate the instance loss $L_i$ and the instance regularization loss $L_r$ [S1].
7.  **Optimization:** Update $\Theta_i$ to minimize the total loss $L = L_p + \lambda L_i$ [S1]. Note: $L_p$ is the appearance loss from the pre-training stage, but during instance field training, the focus is on $L_i$ and $L_r$ while keeping other branches static [S1].

**Formulas:**
*   **Instance Loss ($L_i$):**
    $$ L_i = -\frac{1}{|R||L|} \sum_{r \in R} \sum_{l=1}^{L} p_l(r) \log \hat{p}_l(r) $$
    where $R$ is the set of sampled rays, $L$ is the number of instance classes, $p_l(r)$ is the ground truth multi-class instance probability, and $\hat{p}_l(r)$ is the predicted probability [S1].

*   **Instance Regularization Loss ($L_r$):**
    $$ L_r = \frac{1}{|R||L|} \sum_{r_{i,j} \in R} \sum_{l=1}^{L} \left( (\hat{I}_{i,j}^l - \hat{I}_{i,j+1}^l)^2 w_{i,j} + (\hat{I}_{i,j}^l - \hat{I}_{i+1,j}^l)^2 h_{i,j} \right) $$
    where $r_{i,j}$ is the ray passing through pixel $(i,j)$, and $\hat{I}_{i,j}^l$ is the $l$-th component of the accumulated instance logits for that ray [S1].

*   **Weights ($w_{i,j}, h_{i,j}$):**
    $$ w_{i,j} = \frac{\delta_w(i,j)}{\sum_{r'_{i',j'} \in R} \delta_w(i',j')}, \quad \delta_w(i,j) = \exp\left(-(\hat{D}(r_{i,j}) - \hat{D}(r_{i,j+1}))^2\right) $$
    $$ h_{i,j} = \frac{\delta_h(i,j)}{\sum_{r'_{i',j'} \in R} \delta_h(i',j')}, \quad \delta_h(i,j) = \exp\left(-(\hat{D}(r_{i,j}) - \hat{D}(r_{i+1,j}))^2\right) $$
    where $\hat{D}(r)$ is the expected depth predicted by the pre-trained density branch [S1].

*   **Total Loss:**
    $$ L = L_p + \lambda L_i $$
    where $\lambda$ is a hyperparameter [S1].

**Parameters:**
*   $\lambda$: Hyperparameter for instance loss weight. Typical value: 1.0 [S1].
*   $K$: Number of quadrature points per ray. Not given in the sources.
*   $L$: Number of instance classes. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **3D Inconsistency:** 2D segmentation maps from existing models are not 3D geometry-consistent across views [S1]. This is mitigated by the regularization loss $L_r$, which encourages smoothness based on depth similarity [S1].
*   **Depth Dependency:** The regularization weights rely on the accuracy of the pre-trained density branch's depth predictions $\hat{D}(r)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def instance_segmentation_loss_step(
    rays, 
    gt_instance_probs, 
    pre_trained_density_net, 
    pre_trained_color_net, 
    instance_net, 
    lambda_inst,
    num_classes
):
    """
    Computes the instance loss and regularization loss for a batch of rays.
    
    Args:
        rays: List of Ray objects, each containing origin o and direction d.
        gt_instance_probs: Tensor of shape (num_rays, num_classes), ground truth probabilities.
        pre_trained_density_net: Fixed network returning sigma.
        pre_trained_color_net: Fixed network returning color (not used in instance loss directly but part of pipeline).
        instance_net: Network to be optimized, returning instance logits i.
        lambda_inst: Weight for instance loss.
        num_classes: Number of instance classes.
        
    Returns:
        total_loss: Scalar loss value.
    """
    # 1. Sample points along rays
    # Assume K quadrature points are pre-sampled or sampled uniformly within traceable volume
    K = 128 # Not given in sources, typical value for NeRF
    t_k = sample_quadrature_points(rays, K) # Returns shape (num_rays, K)
    
    # 2. Query networks
    # sigma: (num_rays, K)
    sigma = pre_trained_density_net(rays, t_k)
    
    # i: (num_rays, K, num_classes)
    i = instance_net(rays, t_k)
    
    # 3. Compute transmittance and opacity
    # delta_k: distance between samples
    delta_k = t_k[:, 1:] - t_k[:, :-1]
    delta_k = torch.cat([delta_k, delta_k[:, -1:]], dim=1) # Approximation for last point
    
    # alpha: (num_rays, K)
    alpha = 1.0 - torch.exp(-sigma * delta_k)
    
    # T_hat: (num_rays, K)
    # T_hat[k] = exp(-sum_{a=1}^{k-1} sigma[a] * delta[a])
    # Using cumulative sum for efficiency
    sigma_delta = sigma * delta_k
    cum_sum = torch.cumsum(sigma_delta, dim=1)
    T_hat = torch.exp(-torch.cat([torch.zeros_like(cum_sum[:, :1]), cum_sum[:, :-1]], dim=1))
    
    # 4. Volume Render Instance Logits
    # I(r) = sum(T_hat[k] * alpha[k] * i[k])
    # weights: (num_rays, K, 1)
    weights = T_hat.unsqueeze(-1) * alpha.unsqueeze(-1)
    
    # I_accum: (num_rays, num_classes)
    I_accum = torch.sum(weights * i, dim=1)
    
    # 5. Compute Probabilities
    # p_hat: (num_rays, num_classes)
    p_hat = torch.softmax(I_accum, dim=1)
    
    # 6. Compute Instance Loss (Cross Entropy)
    # L_i = -1/(|R||L|) * sum(sum(p_l * log(p_hat_l)))
    # Note: gt_instance_probs should be log-probabilities or handled via NLLLoss
    # Assuming gt_instance_probs are probabilities, we use manual CE
    log_p_hat = torch.log(p_hat + 1e-8)
    L_i = -torch.mean(gt_instance_probs * log_p_hat)
    
    # 7. Compute Regularization Loss
    # Requires depth predictions for adjacent pixels
    # This step assumes rays are organized by image grid (i, j)
    # We need to reshape rays and I_accum to image dimensions
    # Let's assume rays are sorted by image and pixel coordinates
    H, W = get_image_dimensions(rays)
    
    # Reshape I_accum to (num_images, H, W, num_classes)
    # This requires grouping rays by image
    I_image = reshape_to_image(I_accum, rays, H, W) # Shape: (N_img, H, W, C)
    
    # Get depth predictions
    # D(r) = sum(T_hat[k] * alpha[k] * t_k)
    depth_weights = T_hat.unsqueeze(-1) * alpha.unsqueeze(-1)
    t_k_expanded = t_k.unsqueeze(-1) # (num_rays, K, 1)
    D_accum = torch.sum(depth_weights * t_k_expanded, dim=1) # (num_rays,)
    D_image = reshape_to_image(D_accum, rays, H, W) # Shape: (N_img, H, W)
    
    L_r = 0.0
    for img_idx in range(I_image.shape[0]):
        I_img = I_image[img_idx] # (H, W, C)
        D_img = D_image[img_idx] # (H, W)
        
        # Horizontal neighbors
        # w_{i,j} based on depth similarity between (i,j) and (i,j+1)
        # delta_w = exp(-(D(i,j) - D(i,j+1))^2)
        D_right = torch.roll(D_img, shifts=-1, dims=1)
        delta_w = torch.exp(-(D_img - D_right)**2)
        w = delta_w / torch.sum(delta_w)
        
        # Vertical neighbors
        # h_{i,j} based on depth similarity between (i,j) and (i+1,j)
        D_down = torch.roll(D_img, shifts=-1, dims=0)
        delta_h = torch.exp(-(D_img - D_down)**2)
        h = delta_h / torch.sum(delta_h)
        
        # Compute squared differences
        # Horizontal: I(i,j) - I(i,j+1)
        I_right = torch.roll(I_img, shifts=-1, dims=1)
        diff_h = (I_img - I_right)**2
        
        # Vertical: I(i,j) - I(i+1,j)
        I_down = torch.roll(I_img, shifts=-1, dims=0)
        diff_v = (I_img - I_down)**2
        
        # Weighted sum
        L_r_img = torch.mean(w.unsqueeze(-1) * diff_h + h.unsqueeze(-1) * diff_v)
        L_r += L_r_img
        
    L_r = L_r / I_image.shape[0]
    
    # 8. Total Loss
    # L = L_p + lambda * L_i
    # L_p is appearance loss, typically computed separately. 
    # In this specific training stage, we focus on L_i and L_r.
    # The source says L = L_p + lambda * L_i, but L_r is added to encourage smoothness.
    # The source equation (12) does not explicitly show L_r in the final sum, 
    # but the text says "add an instance regularization loss Lr".
    # We assume L_r is added to the loss function.
    total_loss = lambda_inst * L_i + L_r
    
    return total_loss
```

## Subtopics

### [2D Mask Refinement](10604-2d-mask-refinement.md)
2D Mask Refinement addresses the issue of missing or erroneous mask predictions in different views, which causes conflicting supervision for the instance field and results in fragmented segmentation. It refines preliminary instance segmentation results using a pre-trained 2D mask refinement model, specifically CascadePSP. Unlike methods that feed raw 2D detector outputs (e.g., Mask2Former) directly into the refinement network, this method uses Instance-NeRF rendering results as input, leveraging multi-view information fusion to fill incomplete or missing mask areas.

## Operating characteristics
*   **Time Complexity:** Dominated by the volume rendering step for each ray, which is $O(K)$ per ray, where $K$ is the number of quadrature points [S1]. The regularization loss adds a constant factor overhead for depth comparison between adjacent pixels.
*   **Memory Complexity:** Requires storing instance logits for all sample points along all rays in the batch, $O(|R| \cdot K \cdot L)$ [S1].
*   **Strengths:** Enables 3D instance segmentation without explicit 3D ground truth by leveraging multi-view consistency [S1]. The regularization term helps mitigate the noise from 2D segmentation models [S1].
*   **Limitations:** Relies on the quality of pre-trained 2D segmentation maps and the accuracy of the pre-trained density field for depth-based regularization [S1]. Performance is sensitive to the hyperparameter $\lambda$ [S1].
*   **When to use:** When performing instance segmentation on novel views of a scene using a pre-trained NeRF, and 3D ground truth masks are unavailable [S1].
*   **When not to use:** When high-precision 3D geometry is not required or when 2D segmentation inputs are extremely noisy, as the regularization may not fully correct inconsistencies [S1].

## Background
The method was introduced in "Instance Neural Radiance Field" (Instance-NeRF) by the authors of [S1]. It extends traditional NeRF by adding an instance branch to predict view-independent instance distributions [S1]. The approach is part of a two-stage process: first pre-training the radiance and density fields, then training the instance field using multi-view consistent 2D instance segmentation maps [S1]. It is used in the context of 3D object detection and segmentation in neural radiance fields, specifically in the NeRF-RCNN framework [S1].

## Sources
[S1] Instance Neural Radiance Field, https://doi.org/10.1109/ICCV51070.2023.00079, fetched 2026-10-29
