# Monocular Depth Regularization on Seen Views

Also called: Patch-wise depth alignment, Seen-view depth distillation

## Overview
This method applies a depth consistency loss to input (seen) views by aligning pseudo-depth maps from a pre-trained Monocular Depth Estimation (MDE) network with the metric depth rendered from a Neural Radiance Field (NeRF) [S1, unofficial]. It distinguishes itself from global alignment techniques by computing scale and shift parameters locally for image patches, thereby preventing dominant objects from skewing the depth statistics and improving robustness to local depth discontinuities [S1, unofficial]. It builds on the shared principles of [Monocular Depth Estimation Adaptation and Supervision](12353-monocular-depth-estimation-adaptation-and-supervision.md) [G].

## How it works
**Inputs:**
* Set of seen view images $S = \{I_i\}$ [S1, unofficial].
* Pre-trained MDE network $G_\phi$ with parameters $\phi$ [S1, unofficial].
* NeRF representation capable of rendering depth $\bar{D}$ [S1, unofficial].

**Outputs:**
* Depth consistency loss $L_{seen}$ [S1, unofficial].

**Data Structures:**
* $I_i$: RGB image of the $i$-th seen view with dimensions $H \times W \times 3$ [S1, unofficial].
* $D^*_i$: Relative pseudo-depth map of size $H \times W$ predicted by $G_\phi(I_i)$ [S1, unofficial].
* $\bar{D}_i$: Metric depth map of size $H \times W$ rendered from the NeRF for view $I_i$ [S1, unofficial].
* $P$: Set of pixel coordinates $(u, v)$ within a specific image patch [S1, unofficial].
* $w, q$: Scalar scale and shift parameters for the current patch [S1, unofficial].

**Parameters:**
* $\text{sg}(\cdot)$: Stop-gradient operator [S1, unofficial].
* Patch size: Not given in the sources [S1, unofficial].
* Least squares solver: Standard linear least squares [S1, unofficial].

**Steps:**
1. For each seen view image $I_i \in S$:
   a. Render the NeRF depth map $\bar{D}_i$ for the camera pose of $I_i$ [S1, unofficial].
   b. Extract the relative monocular depth map $D^*_i = G_\phi(I_i)$ [S1, unofficial].
   c. Divide the image into non-overlapping patches [G].
   d. For each patch defined by pixel set $P$:
      i. Compute the scale $w$ and shift $q$ via least squares optimization to align $D^*_i$ with $\bar{D}_i$ over pixels $p \in P$ [S1, unofficial].
      ii. Apply the stop-gradient operator to the monocular depth: $\text{sg}(D^*_i(p))$ [S1, unofficial].
      iii. Compute the aligned depth: $\hat{D}(p) = w \cdot \text{sg}(D^*_i(p)) + q$ [S1, unofficial].
      iv. Accumulate the distance between the aligned depth $\hat{D}(p)$ and the rendered depth $\bar{D}_i(p)$ [S1, unofficial].
2. Sum the accumulated distances over all seen views $I_i \in S$ and all patches $P$ to obtain $L_{seen}$ [S1, unofficial].

**Formula:**
The depth consistency loss is defined as [S1, unofficial]:

$$
L_{seen} = \sum_{I_i \in S} \sum_{p \in P} \left\| \left( w \cdot \text{sg}(D^*_i(p)) + q \right) - \bar{D}_i(p) \right\|
$$

Where:
* $S$ is the set of seen view images [S1, unofficial].
* $P$ is the set of pixels within a patch [S1, unofficial].
* $w$ and $q$ are the scale and shift parameters obtained by least squares between $D^*_i$ and $\bar{D}_i$ for the patch [S1, unofficial].
* $\text{sg}(\cdot)$ prevents gradients from flowing into the MDE network $G_\phi$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_seen_depth_loss(views, nerf_renderer, mde_network, patch_h, patch_w):
    total_loss = 0.0
    for view in views:
        D_bar = nerf_renderer.render_depth(view.camera_pose)
        D_star = mde_network.predict(view.rgb)
        H, W = D_star.shape
        for y in range(0, H, patch_h):
            for x in range(0, W, patch_w):
                y_end = min(y + patch_h, H)
                x_end = min(x + patch_w, W)
                patch_D_star = D_star[y:y_end, x:x_end]
                patch_D_bar = D_bar[y:y_end, x:x_end]
                n = patch_D_star.size
                sum_ds = patch_D_star.sum()
                sum_db = patch_D_bar.sum()
                sum_ds2 = (patch_D_star ** 2).sum()
                sum_ds_db = (patch_D_star * patch_D_bar).sum()
                denom = n * sum_ds2 - sum_ds ** 2
                if denom == 0:
                    w, q = 1.0, 0.0
                else:
                    w = (n * sum_ds_db - sum_ds * sum_db) / denom
                    q = (sum_ds2 * sum_db - sum_ds * sum_ds_db) / denom
                sg_D_star = patch_D_star.detach() if hasattr(patch_D_star, 'detach') else patch_D_star
                aligned_depth = w * sg_D_star + q
                patch_loss = abs(aligned_depth - patch_D_bar).sum()
                total_loss += patch_loss
    return total_loss
```

**Edge Cases and Pitfalls:**
* Global scale/shift fitting favors dominant objects, causing ill-fitted depths in less dominant sections due to inconsistencies in predicted depth differences [S1, unofficial]. Patch-wise adjustment alleviates this [S1, unofficial].
* The stop-gradient operator $\text{sg}(\cdot)$ is critical to prevent gradients from the NeRF loss from updating the frozen MDE network parameters $\phi$ [S1, unofficial].
* The patch-wise approach helps overcome the computational bottleneck of full image rendering by allowing localized processing [S1, unofficial].

## Subtopics

### [Transient-Aware Depth Prior](13096-transient-aware-depth-prior.md)
Extends this method by filtering the depth loss with a transient confidence weight derived from the NeRF's density fields, allowing supervision only on static regions.

## Operating characteristics
* Time complexity depends on the number of seen views, the number of patches, and the cost of MDE inference and least squares solving per patch [S1, unofficial]. The patch-wise approach reduces the computational bottleneck compared to full-image global fitting [S1, unofficial].
* Memory complexity requires storing the rendered depth maps and MDE outputs for the current batch of views [G].
* Strengths include robustness to depth discontinuities and dominant objects by avoiding global statistical fitting [S1, unofficial].
* Limitations include the requirement for careful patch size selection, as too small a patch may lead to noisy alignment and too large a patch may reintroduce global bias [G].
* It should be used when the scene contains objects of varying sizes or depths where global alignment fails to capture local geometry accurately [S1, unofficial].

## Background
This method was introduced in the DaRF paper, which proposes boosting radiance fields from sparse inputs with monocular depth adaptation [S1, unofficial]. It addresses the issue that global scale/shift fitting undermines local statistics, leading to inaccurate depth distillation [S1, unofficial].

## Sources
[S1] DaRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation, https://doi.org/10.48550/arxiv.2305.19201, fetched 2026-10-29 (unofficial)
