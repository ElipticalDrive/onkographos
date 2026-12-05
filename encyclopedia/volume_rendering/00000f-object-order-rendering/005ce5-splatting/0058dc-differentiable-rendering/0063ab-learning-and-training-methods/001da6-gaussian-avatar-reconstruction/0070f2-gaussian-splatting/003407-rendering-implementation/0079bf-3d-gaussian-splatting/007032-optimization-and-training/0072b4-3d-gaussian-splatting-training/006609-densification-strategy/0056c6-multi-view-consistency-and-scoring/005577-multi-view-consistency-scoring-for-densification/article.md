# Multi-View Consistency Scoring for Densification

Also called: gaussian pruning and densification score

## Overview
This method computes per-Gaussian importance and pruning scores by aggregating multi-view photometric errors to guide the structural modification of 3D Gaussian primitives during training. Unlike gradient-based methods that rely on backpropagation through a single view, it explicitly renders the scene from multiple sampled viewpoints to compute consistency metrics, building on the principles of [Multi-view Consistency and Scoring](15793-multi-view-consistency-and-scoring.md). It sets itself apart by using a direct accumulation of loss-weighted alpha contributions across views to determine visibility in high-error (densification) and low-error (pruning) regions, rather than relying solely on opacity or 2D gradient magnitude.

## How it works
**Inputs and Outputs:**
*   **Inputs:** `camlist` (list of viewpoint camera objects), `gaussians` (current Gaussian model/state), `pipe` (rendering pipeline context), `bg` (background tensor), `args` (runtime configuration including `loss_thresh` and `mult`), `DENSIFY` (boolean flag).
*   **Outputs:** `importance_score` (per-Gaussian integer counts, only if `DENSIFY` is True), `pruning_score` (normalized 0..1 per-Gaussian score).

**Data Structures:**
*   `full_metric_counts`: Tensor of shape `(num_gaussians,)`, initialized to `None`. Stores the accumulated count of views flagging a Gaussian as high-error.
*   `full_metric_score`: Tensor of shape `(num_gaussians,)`, initialized to `None`. Stores the accumulated weighted photometric loss.
*   `metric_map`: Binary tensor of shape `(H, W)`, where 1 indicates pixels with L1 loss above `args.loss_thresh`.

**Parameters:**
*   `args.loss_thresh`: Threshold for L1 loss to flag poor reconstruction. Typical value not specified in sources, but used as a binary classifier for metric maps [S1, unofficial].
*   `args.mult`: Multiplier or scaling factor passed to the renderer (implementation detail of `render_fastgs`) [S1, unofficial].

**Steps:**
1.  Initialize `full_metric_counts` and `full_metric_score` to `None`.
2.  Iterate through each camera view `c` in `camlist`:
    a.  Retrieve camera object `my_viewpoint_cam = camlist[c]`.
    b.  Render the image using `render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult)["render"]`. Let this be `render_image` [S1, unofficial].
    c.  Compute the photometric loss for this view: `photometric_loss = compute_photometric_loss(my_viewpoint_cam, render_image)` [S1, unofficial]. This typically involves L1 and DSSIM components [S1, unofficial].
    d.  Retrieve the ground truth image: `gt_image = my_viewpoint_cam.original_image.cuda()` [S1, unofficial].
    e.  Compute the normalized L1 loss: `l1_loss_norm = get_loss(render_image, gt_image)` [S1, unofficial].
    f.  Generate the metric map: `metric_map = (l1_loss_norm > args.loss_thresh).int()` [S1, unofficial]. Pixels with loss above the threshold are flagged as poor reconstruction.
    g.  Render again with metric accumulation enabled: `render_pkg = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult, get_flag=True, metric_map=metric_map)` [S1, unofficial]. This pass accumulates contributions of Gaussians to the flagged pixels.
    h.  Extract accumulated counts: `accum_loss_counts = render_pkg["accum_metric_counts"]` [S1, unofficial].
    i.  Update global accumulators:
        *   If `full_metric_counts` is `None`, set `full_metric_counts = accum_loss_counts.clone()`. Else, `full_metric_counts += accum_loss_counts` [S1, unofficial].
        *   If `full_metric_score` is `None`, set `full_metric_score = photometric_loss * accum_loss_counts.clone()`. Else, `full_metric_score += photometric_loss * accum_loss_counts` [S1, unofficial].
3.  After iterating all views, compute the pruning score:
    *   Normalize `full_metric_score` to the range [0, 1]:
        $$ S_{prune} = \frac{full\_metric\_score - \min(full\_metric\_score)}{\max(full\_metric\_score) - \min(full\_metric\_score)} $$
    *   Assign to `pruning_score` [S1, unofficial].
4.  If `DENSIFY` is True:
    *   Compute importance score by floor-dividing the total counts by the number of views:
        $$ S_{imp} = \lfloor \frac{full\_metric\_counts}{len(camlist)} \rfloor $$
    *   Assign to `importance_score` [S1, unofficial].
5.  Return `importance_score` (if computed) and `pruning_score`.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_gaussian_score_fastgs(camlist, gaussians, pipe, bg, args, DENSIFY):
    """
    Computes multi-view consistency scores for Gaussian densification and pruning.
    
    Args:
        camlist: List of camera objects.
        gaussians: Gaussian model state.
        pipe: Rendering pipeline.
        bg: Background tensor.
        args: Configuration object with 'loss_thresh' and 'mult'.
        DENSIFY: Boolean flag to compute importance score.
        
    Returns:
        importance_score: Tensor of shape (N,) or None.
        pruning_score: Tensor of shape (N,).
    """
    full_metric_counts = None
    full_metric_score = None
    num_views = len(camlist)
    
    for view_idx in range(num_views):
        my_viewpoint_cam = camlist[view_idx]
        
        # Render image
        render_pkg = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult)
        render_image = render_pkg["render"]
        
        # Compute photometric loss (L1 + DSSIM typically)
        photometric_loss = compute_photometric_loss(my_viewpoint_cam, render_image)
        
        # Get ground truth
        gt_image = my_viewpoint_cam.original_image.cuda()
        
        # Compute L1 loss norm
        l1_loss_norm = get_loss(render_image, gt_image)
        
        # Generate metric map: 1 if loss > threshold, else 0
        metric_map = (l1_loss_norm > args.loss_thresh).int()
        
        # Render with metric accumulation
        render_pkg_flag = render_fastgs(
            my_viewpoint_cam, gaussians, pipe, bg, args.mult, 
            get_flag=True, metric_map=metric_map
        )
        accum_loss_counts = render_pkg_flag["accum_metric_counts"]
        
        # Update accumulators
        if full_metric_counts is None:
            full_metric_counts = accum_loss_counts.clone()
            full_metric_score = photometric_loss * accum_loss_counts.clone()
        else:
            full_metric_counts += accum_loss_counts
            full_metric_score += photometric_loss * accum_loss_counts
            
    # Compute pruning score (normalized)
    min_score = torch.min(full_metric_score)
    max_score = torch.max(full_metric_score)
    denom = max_score - min_score
    if denom == 0:
        pruning_score = torch.zeros_like(full_metric_score)
    else:
        pruning_score = (full_metric_score - min_score) / denom
        
    importance_score = None
    if DENSIFY:
        # Floor average of counts across views
        importance_score = torch.floor_divide(full_metric_counts, num_views)
        
    return importance_score, pruning_score
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If `max(full_metric_score) == min(full_metric_score)`, the denominator in pruning score normalization is zero. The implementation must handle this, e.g., by setting the score to 0 or 1 depending on convention, or adding a small epsilon [G].
*   **Precision:** `accum_loss_counts` are integers, but `photometric_loss` is float. The accumulation `full_metric_score` is float. Ensure no overflow in `full_metric_counts` if the number of views is large, though typically `num_views` is small [S1, unofficial].
*   **Metric Map Boundary:** The threshold `args.loss_thresh` is critical. If set too low, almost all pixels are flagged, leading to excessive densification. If too high, no densification occurs [S1, unofficial].

## Subtopics

### [Cross-ray Densification](15775-cross-ray-densification.md)
Cross-ray Densification is a strategy that selectively increases 3D Gaussian density in multi-view overlapped regions to enhance multi-view consistency during optimization. It is divided into Multi-view Augmented Densification (MVAD), which adapts the densification threshold based on camera geometry, and Cross-ray Densification, which uses ray tracing to identify 3D regions contributing significantly to multiple views. Unlike standard densification which relies solely on 2D gradient magnitude, this method leverages multi-view photometric loss and ray intersection geometry to target complex, texture-dense areas that are consistently observed across different camera perspectives.

### Salient 3D Landmarks Selection
This variant selects a subset of Gaussian primitives as landmarks based on a saliency score to reduce computational cost for localization [S2]. It is used when the goal is efficient visual localization rather than full scene reconstruction. The saliency score $H(p)$ for a primitive $p$ is computed as:
$$ H(p) = 2 \cdot \text{Sig}(p) + \min(2, \text{Gen}(p)) + \text{Geo}(p) $$
where $\text{Sig}(p)$ is the significance term (learnable landmark probability score $a$), $\text{Gen}(p)$ is the generalizability term (largest angle between viewing directions), and $\text{Geo}(p)$ is the geometry consistency term [S2]. The selection uses a greedy search with a search radius $r$ to ensure spatial diversity [S2].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot V \cdot H \cdot W)$, where $N$ is the number of Gaussians, $V$ is the number of views, and $H \cdot W$ is the image resolution. The method requires two renders per view (one for loss, one for accumulation), doubling the rendering cost during the scoring phase [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing `full_metric_counts` and `full_metric_score` [S1, unofficial].
*   **Performance:** The method is computationally expensive due to multi-view rendering. However, it provides more robust densification decisions by considering geometric consistency across views, reducing artifacts in textureless or repetitive regions [S1, unofficial].
*   **Strengths:** Explicitly targets regions with poor multi-view consistency, leading to better reconstruction quality in complex scenes.
*   **Limitations:** High computational overhead. Sensitive to the choice of `loss_thresh` [S1, unofficial].
*   **When to use:** When multi-view consistency is critical and computational resources allow for multiple renders per optimization step.
*   **When not to use:** For real-time applications or when training time is constrained.

## Background
The method originates from the FastGS (Fast Gaussian Splatting) implementation, which aims to accelerate the training and rendering of 3D Gaussian Splatting [S1, unofficial]. It builds upon the general principle of multi-view consistency scoring in differentiable rendering, where photometric errors across views are used to guide Gaussian densification and pruning [S1, unofficial]. The specific implementation details, such as the use of `accum_metric_counts` and the normalization of pruning scores, are derived from the FastGS codebase [S1, unofficial].

## Sources
[S1] fastgs/FastGS, https://github.com/fastgs/FastGS, fetched 2026-10-27 (unofficial)
[S2] SplatLoc: 3D Gaussian Splatting-based Visual Localization for Augmented Reality., https://doi.org/10.1109/tvcg.2025.3549563, fetched 2026-10-26
