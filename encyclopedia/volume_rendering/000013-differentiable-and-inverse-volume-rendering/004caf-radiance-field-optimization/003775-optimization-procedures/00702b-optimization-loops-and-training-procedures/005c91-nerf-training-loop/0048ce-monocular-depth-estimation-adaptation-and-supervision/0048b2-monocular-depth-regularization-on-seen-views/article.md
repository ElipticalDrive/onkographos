# Monocular Depth Regularization on Seen Views

Also called: Patch-wise depth alignment, Seen-view depth distillation

## Overview
This method applies a depth consistency loss to input (seen) views by aligning pseudo-depth maps from a pre-trained Monocular Depth Estimation (MDE) network with the metric depth rendered from a Neural Radiance Field (NeRF) [S1, unofficial]. It distinguishes itself from global alignment techniques by computing scale and shift parameters locally for image patches, thereby preventing dominant objects from skewing the depth statistics and improving robustness to local depth discontinuities [S1, unofficial]. It builds on the shared principles of [Monocular Depth Estimation Adaptation and Supervision](12353-monocular-depth-estimation-adaptation-and-supervision.md) [G].

## How it works
**Inputs:**
*   Set of seen view images $S = \{I_i\}$ [S1, unofficial].
*   Pre-trained MDE network $G_\phi$ with parameters $\phi$ [S1, unofficial].
*   NeRF representation capable of rendering depth $\bar{D}$ [S1, unofficial].

**Outputs:**
*   Depth consistency loss $L_{seen}$ [S1, unofficial].

**Data Structures:**
*   $I_i$: RGB image of the $i$-th seen view [S1, unofficial].
*   $D^*_i$: Relative pseudo-depth map of size $H \times W$ predicted by $G_\phi(I_i)$ [S1, unofficial].
*   $\bar{D}_i$: Metric depth map of size $H \times W$ rendered from the NeRF for view $I_i$ [S1, unofficial].
*   $P$: Set of pixel coordinates $(u, v)$ within a specific image patch [S1, unofficial].
*   $w_i, q_i$: Scalar scale and shift parameters for the current patch [S1, unofficial].

**Parameters:**
*   $\text{sg}(\cdot)$: Stop-gradient operator [S1, unofficial].
*   Patch size: Not given in the sources [S1, unofficial].
*   Least squares solver: Standard linear least squares [S1, unofficial].

**Steps:**
1.  For each seen view image $I_i \in S$:
    a. Render the NeRF depth map $\bar{D}_i$ for the camera pose of $I_i$ [S1, unofficial].
    b. Extract the relative monocular depth map $D^*_i = G_\phi(I_i)$ [S1, unofficial].
    c. Divide the image into patches. For each patch defined by pixel set $P$:
        i. Compute the scale $w_i$ and shift $q_i$ via least squares optimization to align $D^*_i$ with $\bar{D}_i$ over pixels $p \in P$ [S1, unofficial].
        ii. Apply the stop-gradient operator to the monocular depth: $\text{sg}(D^*_i(p))$ [S1, unofficial].
        iii. Compute the aligned depth: $\hat{D}(p) = w_i \cdot \text{sg}(D^*_i(p)) + q_i$ [S1, unofficial].
        iv. Accumulate the distance between $\hat{D}(p)$ and $\bar{D}_i(p)$ [S1, unofficial].
2.  Sum the losses over all seen views $I_i \in S$ and all patches $P$ to obtain $L_{seen}$ [S1, unofficial].

**Formula:**
The depth consistency loss is defined as [S1, unofficial]:

$$
L_{seen} = \sum_{I_i \in S} \sum_{p \in P} \left\| \left( w_i \cdot \text{sg}(D^*_i(p)) + q_i \right) - \bar{D}_i(p) \right\|
$$

Where:
*   $S$ is the set of seen view images [S1, unofficial].
*   $P$ is the set of pixels within a patch [S1, unofficial].
*   $w_i$ and $q_i$ are the scale and shift parameters obtained by least squares between $D^*_i$ and $\bar{D}_i$ for the patch [S1, unofficial].
*   $\text{sg}(\cdot)$ prevents gradients from flowing into the MDE network $G_\phi$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_seen_depth_loss(views, nerf_renderer, mde_network, patch_h, patch_w):
    """
    Computes the monocular depth regularization loss on seen views using patch-wise alignment.
    
    Args:
        views: List of input view objects containing rgb and camera_pose.
        nerf_renderer: Function to render depth D_bar_i from NeRF given camera pose.
        mde_network: Pre-trained MDE network G_phi to predict pseudo-depth D_star_i.
        patch_h, patch_w: Integer dimensions defining the patch size.
        
    Returns:
        L_seen: Scalar loss value.
    """
    total_loss = 0.0
    
    for view in views:
        # 1. Render NeRF depth for the current view
        D_bar = nerf_renderer.render_depth(view.camera_pose)
        
        # 2. Extract monocular depth map
        D_star = mde_network.predict(view.rgb)
        
        H, W = D_star.shape
        # 3. Iterate over patches
        for y in range(0, H, patch_h):
            for x in range(0, W, patch_w):
                y_end = min(y + patch_h, H)
                x_end = min(x + patch_w, W)
                
                # Extract patches
                patch_D_star = D_star[y:y_end, x:x_end]
                patch_D_bar = D_bar[y:y_end, x:x_end]
                
                # 4. Compute scale w_i and shift q_i via least squares
                # Solve for w, q minimizing sum((w * D_star + q - D_bar)^2)
                n = patch_D_star.size
                sum_ds = patch_D_star.sum()
                sum_db = patch_D_bar.sum()
                sum_ds2 = (patch_D_star ** 2).sum()
                sum_ds_db = (patch_D_star * patch_D_bar).sum()
                
                denom = n * sum_ds2 - sum_ds ** 2
                if denom == 0:
                    w_i, q_i = 1.0, 0.0
                else:
                    w_i = (n * sum_ds_db - sum_ds * sum_db) / denom
                    q_i = (sum_ds2 * sum_db - sum_ds * sum_ds_db) / denom
                
                # 5. Apply stop-gradient to monocular depth
                sg_D_star = patch_D_star.detach() if hasattr(patch_D_star, 'detach') else patch_D_star
                
                # 6. Calculate aligned depth and loss
                aligned_depth = w_i * sg_D_star + q_i
                patch_loss = abs(aligned_depth - patch_D_bar).sum()
                
                total_loss += patch_loss
                
    return total_loss
```

**Edge Cases and Pitfalls:**
*   **Global vs. Local Bias:** Global scale/shift fitting favors dominant objects, causing ill-fitted depths in less dominant sections due to inconsistencies in predicted depth differences [S1, unofficial]. Patch-wise adjustment alleviates this [S1, unofficial].
*   **Gradient Flow:** The stop-gradient operator $\text{sg}(\cdot)$ is critical to prevent gradients from the NeRF loss from updating the frozen MDE network parameters $\phi$ [S1, unofficial].
*   **Computational Bottleneck:** The patch-wise approach helps overcome the computational bottleneck of full image rendering by allowing localized processing [S1, unofficial].

## Subtopics

### [Transient-Aware Depth Prior](13096-transient-aware-depth-prior.md)
Extends this method by filtering the depth loss with a transient confidence weight derived from the NeRF's density fields, allowing supervision only on static regions.

## Operating characteristics
*   **Time Complexity:** Depends on the number of seen views, the number of patches, and the cost of MDE inference and least squares solving per patch [S1, unofficial]. The patch-wise approach reduces the computational bottleneck compared to full-image global fitting [S1, unofficial].
*   **Memory Complexity:** Requires storing the rendered depth maps and MDE outputs for the current batch of views [G].
*   **Strengths:** Robust to depth discontinuities and dominant objects by avoiding global statistical fitting [S1, unofficial].
*   **Limitations:** Requires careful selection of patch size; too small may lead to noisy alignment, too large may reintroduce global bias [G].
*   **When to use:** When the scene contains objects of varying sizes or depths where global alignment fails to capture local geometry accurately [S1, unofficial].

## Background
This method was introduced in the DaRF paper, which proposes boosting radiance fields from sparse inputs with monocular depth adaptation [S1, unofficial]. It addresses the issue that global scale/shift fitting undermines local statistics, leading to inaccurate depth distillation [S1, unofficial].

## Sources
[S1] DaRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation, https://doi.org/10.48550/arxiv.2305.19201, fetched 2026-10-29 (unofficial)
