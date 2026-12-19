# Multi-View Consistency Scoring for Densification

Also called: gaussian pruning and densification score

## Overview
Multi-View Consistency Scoring for Densification computes per-Gaussian scores based on multi-view photometric consistency to guide densification and pruning [S1, unofficial]. It aggregates loss information across multiple camera views to identify regions with persistent reconstruction errors, distinguishing it from single-view gradient-based criteria [S1, unofficial].

## How it works
The method iterates over a list of viewpoint cameras, rendering the scene and computing photometric losses to accumulate metrics for each Gaussian primitive [S1, unofficial]. It distinguishes between an importance score for densification and a normalized score for pruning [S1, unofficial].

**Inputs:**
*   `camlist`: List of viewpoint camera objects [S1, unofficial].
*   `gaussians`: Current Gaussian representation (model/state) [S1, unofficial].
*   `pipe`: Rendering pipeline context [S1, unofficial].
*   `bg`: Background tensor [S1, unofficial].
*   `args`: Runtime configuration containing `args.loss_thresh` (threshold for pixel L1 loss) and `args.mult` (rendering multiplier) [S1, unofficial].
*   `DENSIFY`: Boolean flag. If `True`, computes importance score; if `False`, computes only pruning score [S1, unofficial].

**Outputs:**
*   `importance_score`: Per-Gaussian integer counts of views marking the Gaussian as high-error, floor-averaged across views. Returned only if `DENSIFY` is `True` [S1, unofficial].
*   `pruning_score`: Normalized (0..1) per-Gaussian score prioritizing densification based on worst reconstruction consistency [S1, unofficial].

**Data Structures:**
*   `full_metric_counts`: Tensor of shape `(N,)` storing the accumulated count of high-error views per Gaussian. Initialized to `None` [S1, unofficial].
*   `full_metric_score`: Tensor of shape `(N,)` storing the accumulated weighted photometric loss per Gaussian. Initialized to `None` [S1, unofficial].
*   `metric_map`: Binary tensor of shape `(H, W)` indicating pixels with loss above threshold [S1, unofficial].

**Steps:**

1.  Initialize `full_metric_counts = None` and `full_metric_score = None` [S1, unofficial].
2.  Loop over each view index `view` in `camlist` [S1, unofficial].
    a.  Retrieve `my_viewpoint_cam = camlist[view]` [S1, unofficial].
    b.  Render the image: `render_image = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult)["render"]` [S1, unofficial].
    c.  Retrieve ground truth: `gt_image = my_viewpoint_cam.original_image.cuda()` [S1, unofficial].
    d.  Compute scalar photometric loss: `photometric_loss = torch.mean(torch.abs(render_image - gt_image))` [G].
    e.  Compute per-pixel L1 loss: `l1_loss_norm = torch.abs(render_image - gt_image)` [G].
    f.  Create binary mask: `metric_map = (l1_loss_norm > args.loss_thresh).int()` [S1, unofficial].
    g.  Render again with metric accumulation: `render_pkg = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult, get_flag=True, metric_map=metric_map)` [S1, unofficial].
    h.  Extract accumulated loss counts: `accum_loss_counts = render_pkg["accum_metric_counts"]` [S1, unofficial].
    i.  Update global accumulators:
        *   If `DENSIFY` is `True`:
            *   If `full_metric_counts` is `None`, set `full_metric_counts = accum_loss_counts.clone()` [S1, unofficial].
            *   Else, `full_metric_counts += accum_loss_counts` [S1, unofficial].
        *   If `full_metric_score` is `None`, set `full_metric_score = photometric_loss * accum_loss_counts.clone()` [S1, unofficial].
        *   Else, `full_metric_score += photometric_loss * accum_loss_counts` [S1, unofficial].
3.  Compute pruning score:
    *   `pruning_score = (full_metric_score - min(full_metric_score)) / (max(full_metric_score) - min(full_metric_score))` [S1, unofficial].
    *   Handle division by zero if `max == min` by setting `pruning_score` to zeros [G].
4.  Compute importance score (if `DENSIFY` is `True`):
    *   `importance_score = floor_div(full_metric_counts, len(camlist))` [S1, unofficial].
5.  Return `importance_score` (if `DENSIFY`) and `pruning_score` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def render_fastgs(cam, gaussians, pipe, bg, mult, get_flag=False, metric_map=None):
    """Simplified differentiable rasterizer returning rendered image and optional metric accumulation."""
    rendered_image = ... # Standard differentiable rasterization of gaussians from cam
    accum_metric_counts = torch.zeros(gaussians.num_gaussians)
    if get_flag and metric_map is not None:
        # Accumulate counts for Gaussians splatting onto pixels where metric_map > 0
        for pixel in high_error_pixels:
            for gaussian in contributing_gaussians:
                accum_metric_counts[gaussian] += 1
    return {"render": rendered_image, "accum_metric_counts": accum_metric_counts}

def compute_multi_view_consistency_score(camlist, gaussians, pipe, bg, args, DENSIFY=True):
    """
    Computes per-Gaussian scores for densification and pruning based on multi-view photometric consistency.
    
    Args:
        camlist: List of camera objects.
        gaussians: Gaussian model state.
        pipe: Rendering pipeline.
        bg: Background tensor.
        args: Configuration object containing 'loss_thresh' and 'mult'.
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
        gt_image = my_viewpoint_cam.original_image.cuda()
        
        render_image = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult)["render"]
        photometric_loss = torch.mean(torch.abs(render_image - gt_image))
        
        l1_loss_norm = torch.abs(render_image - gt_image)
        metric_map = (l1_loss_norm > args.loss_thresh).int()
        
        render_pkg = render_fastgs(my_viewpoint_cam, gaussians, pipe, bg, args.mult, get_flag=True, metric_map=metric_map)
        accum_loss_counts = render_pkg["accum_metric_counts"]
        
        if DENSIFY:
            if full_metric_counts is None:
                full_metric_counts = accum_loss_counts.clone()
            else:
                full_metric_counts += accum_loss_counts
        
        if full_metric_score is None:
            full_metric_score = photometric_loss * accum_loss_counts.clone()
        else:
            full_metric_score += photometric_loss * accum_loss_counts
            
    min_score = torch.min(full_metric_score)
    max_score = torch.max(full_metric_score)
    denom = max_score - min_score
    
    if denom == 0:
        pruning_score = torch.zeros_like(full_metric_score)
    else:
        pruning_score = (full_metric_score - min_score) / denom
        
    importance_score = None
    if DENSIFY:
        importance_score = full_metric_counts // num_views
        
    return importance_score, pruning_score
```

**Parameters and Typical Values:**
*   `args.loss_thresh`: Threshold for classifying a pixel as high-error based on L1 loss [S1, unofficial].
*   `args.mult`: Multiplier for rendering parameters [S1, unofficial].
*   `DENSIFY`: Boolean. Typically `True` during densification phases, `False` during pruning-only phases [G].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If all Gaussians have identical `full_metric_score`, the denominator in `pruning_score` calculation is zero. The implementation must handle this, e.g., by setting scores to 0 [G].
*   **Precision:** `accum_loss_counts` are integers, but `full_metric_score` involves floating-point multiplication. Ensure tensor types are consistent to avoid overflow or precision loss [G].
*   **Memory:** Storing `full_metric_counts` and `full_metric_score` for all Gaussians requires memory proportional to $N$ [G].

## Subtopics

### [Cross-ray Densification](15775-cross-ray-densification.md)
Cross-ray Densification is a strategy that selectively increases 3D Gaussian density in multi-view overlapped regions to enhance multi-view consistency during optimization. It is divided into Multi-view Augmented Densification (MVAD), which adapts the densification threshold based on camera geometry, and Cross-ray Densification, which uses ray tracing to identify 3D regions contributing significantly to multiple views. Unlike standard densification which relies solely on 2D gradient magnitude, this method leverages multi-view photometric loss and ray intersection geometry to target complex, texture-dense areas that are consistently observed across different camera perspectives.

### Salient 3D Landmarks Selection
Salient 3D Landmarks Selection is a strategy to select a subset of Gaussian primitives as landmarks based on a saliency score to reduce computational cost for localization [S2]. It computes a saliency score $H(p)$ for each primitive $p$ using significance, generalizability, and geometry consistency terms [S2]. The score is defined as $H(p) = 2 \cdot \text{Sig}(p) + \min(2, \text{Gen}(p)) + \text{Geo}(p)$ [S2]. Significance $\text{Sig}(p)$ is the learnable landmark probability score $a$ [S2]. Generalizability $\text{Gen}(p)$ is the largest angle between any two viewing directions [S2]. Geometry consistency $\text{Geo}(p)$ is a consistency term; its exact formula is not provided in the sources [G]. A greedy search selects landmarks while maintaining a minimum distance $r$ between them [S2].

## Operating characteristics
*   **Time Complexity:** $O(V \cdot N)$, where $V$ is the number of views and $N$ is the number of Gaussians, due to rendering and metric accumulation per view [G].
*   **Memory Complexity:** $O(N)$ for storing `full_metric_counts` and `full_metric_score` [G].
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Targets Gaussians with persistent multi-view errors, potentially leading to more consistent reconstructions [G].
*   **Limitations:** Requires multiple renders per iteration, increasing training time [G]. Sensitive to the `loss_thresh` parameter [G].
*   **When to Use:** When multi-view consistency is critical and computational resources allow for multiple renders per step [G].
*   **When Not to Use:** When real-time training speed is prioritized over multi-view consistency [G].

## Background
The method is implemented in the FastGS repository [S1, unofficial]. It builds on the principles of differentiable rendering and gradient-based optimization [Parent].

## Sources
[S1] fastgs/FastGS, https://github.com/fastgs/FastGS, fetched 2026-10-27 (unofficial)
[S2] SplatLoc: 3D Gaussian Splatting-based Visual Localization for Augmented Reality., https://doi.org/10.1109/tvcg.2025.3549563, fetched 2026-10-26
