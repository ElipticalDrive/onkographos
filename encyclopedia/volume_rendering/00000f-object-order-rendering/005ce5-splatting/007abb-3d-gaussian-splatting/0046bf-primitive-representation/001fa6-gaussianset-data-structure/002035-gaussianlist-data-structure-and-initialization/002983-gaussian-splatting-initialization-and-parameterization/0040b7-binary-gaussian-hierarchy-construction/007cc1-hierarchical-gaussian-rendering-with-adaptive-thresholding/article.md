# Hierarchical Gaussian Rendering with Adaptive Thresholding

Also called: hierarchical rendering, render_set [S1, unofficial]

## Overview
Hierarchical Gaussian Rendering with Adaptive Thresholding is a rendering technique that uses a hierarchy of Gaussians (nodes) to selectively render subsets of the scene based on a spatial threshold relative to the camera's field of view, reducing computational cost by only processing relevant nodes [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   `scene.gaussians.nodes`: Hierarchy structure [S1, unofficial].
*   `scene.gaussians.boxes`: Bounding boxes for each node [S1, unofficial].
*   `viewpoint`: Contains `camera_center` (3D vector), `FoVx` (horizontal field of view), and `image_width` (integer) [S1, unofficial].
*   `tau`: Float parameter controlling hierarchy granularity [S1, unofficial].
*   `pipeline`: Rendering pipeline configuration [S1, unofficial].
*   `background_color`: Background color tensor [S1, unofficial].

**Outputs:**
*   `render_indices`: Integer tensor, size $N$, indices of nodes to render [S1, unofficial].
*   `parent_indices`: Integer tensor, size $N$, parent indices for interpolation [S1, unofficial].
*   `nodes_for_render_indices`: Integer tensor, size $N$, auxiliary node indices [S1, unofficial].
*   `interpolation_weights`: Float tensor, size $N$, weights for blending children [S1, unofficial].
*   `num_siblings`: Integer tensor, size $N$, sibling counts for normalization [S1, unofficial].
*   `rendered_image`: Float tensor, size $(H, W, 3)$, clamped to $[0.0, 1.0]$ [S1, unofficial].

### Data Structures
All state tensors are allocated on CUDA [S1, unofficial]. The exact internal layout of `nodes` and `boxes` is Not given in the sources [S1, unofficial].

### Parameters
*   `tau`: Controls threshold granularity. Typical values are $[0.0, 3.0, 6.0, 15.0]$ [S1, unofficial].

### Formulas
The spatial cutoff threshold is calculated as:
$$ \text{threshold} = \frac{2 \cdot (\tau + 0.5) \cdot \tan(\text{fovx})}{0.5 \cdot \text{image\_width}} $$
where $\text{fovx} = \text{viewpoint.FoVx} \cdot 0.5$ and $\tan(\text{fovx}) = \tan(\text{viewpoint.FoVx} \cdot 0.5)$ [S1, unofficial].

### Steps
1.  **Initialize Tensors**: Create empty CUDA tensors for `render_indices`, `parent_indices`, `nodes_for_render_indices`, `interpolation_weights`, and `num_siblings`, all sized to $N = \text{scene.gaussians._xyz.size}(0)$ [S1, unofficial].
2.  **Expand to Size**: Call `expand_to_size` with `scene.gaussians.nodes`, `scene.gaussians.boxes`, `threshold`, and `viewpoint.camera_center` to determine which nodes to render [S1, unofficial]. The function returns `to_render`, the count of nodes to render [S1, unofficial].
3.  **Extract Active Indices**: Slice the output tensors from step 2 up to `to_render` to ensure they are contiguous and contain only the relevant nodes [S1, unofficial].
4.  **Compute Interpolation Weights**: Call `get_interpolation_weights` with `node_indices` (from step 3), `threshold`, `scene.gaussians.nodes`, `scene.gaussians.boxes`, and `viewpoint.camera_center` to compute `interpolation_weights` and `num_siblings` for the selected nodes [S1, unofficial].
5.  **Render**: Call `render_post` passing `viewpoint`, `scene.gaussians`, `pipeline`, `background_color`, and the computed tensors (`render_indices`, `parent_indices`, `interpolation_weights`, `num_node_kids`) [S1, unofficial]. Clamp the result to $[0.0, 1.0]$ [S1, unofficial].
6.  **Evaluation (Optional)**: If `eval` mode is on, apply `alpha_mask` to both the rendered image and the ground truth image before computing PSNR, SSIM, and LPIPS metrics [S1, unofficial]. If `train_test_exp` is enabled, crop the image, ground truth, and alpha mask to the right half (from `width // 2` to end) before saving and evaluation [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import math

def expand_to_size(nodes, boxes, threshold, camera_center, render_indices, parent_indices, nodes_for_render_indices):
    # Not given in the sources.
    # Implementation provided by gaussian_hierarchy._C extension [S1, unofficial].
    pass

def get_interpolation_weights(node_indices, threshold, nodes, boxes, camera_center, interpolation_weights, num_siblings):
    # Not given in the sources.
    # Implementation provided by gaussian_hierarchy._C extension [S1, unofficial].
    pass

def render_post(viewpoint, gaussians, pipeline, background_color, render_indices, parent_indices, interpolation_weights, num_node_kids):
    # Not given in the sources.
    # Implementation provided by gaussian_renderer.render_post [S1, unofficial].
    pass

def hierarchical_render_with_adaptive_thresholding(
    scene, viewpoint, tau, pipeline, background_color, eval_mode=False, train_test_exp=False, alpha_mask=None, ground_truth=None
):
    """
    Renders the scene using hierarchical Gaussian culling and adaptive thresholding.
    
    Args:
        scene: Object containing gaussians.nodes, gaussians.boxes, gaussians._xyz, etc.
        viewpoint: Object containing camera_center (3D tensor), FoVx (float), image_width (int).
        tau: Float parameter for threshold granularity.
        pipeline: Rendering pipeline object.
        background_color: Tensor for background.
        eval_mode: Boolean, if True, apply alpha mask for metrics.
        train_test_exp: Boolean, if True, crop to right half.
        alpha_mask: Tensor for alpha masking during evaluation [G].
        ground_truth: Tensor for ground truth during evaluation [G].
        
    Returns:
        rendered_image: Tensor (H, W, 3).
    """
    # 1. Initialize tensors for rendering state
    N = scene.gaussians._xyz.size(0)
    
    render_indices = torch.zeros(N, dtype=torch.int32, device='cuda')
    parent_indices = torch.zeros(N, dtype=torch.int32, device='cuda')
    nodes_for_render_indices = torch.zeros(N, dtype=torch.int32, device='cuda')
    interpolation_weights = torch.zeros(N, dtype=torch.float32, device='cuda')
    num_siblings = torch.zeros(N, dtype=torch.int32, device='cuda')
    
    # 2. Calculate threshold
    fovx_rad = viewpoint.FoVx * 0.5
    tan_fovx = math.tan(fovx_rad)
    threshold = (2.0 * (tau + 0.5) * tan_fovx) / (0.5 * viewpoint.image_width)
    
    # 3. Call expand_to_size to determine which nodes to render
    to_render = expand_to_size(
        scene.gaussians.nodes,
        scene.gaussians.boxes,
        threshold,
        viewpoint.camera_center,
        render_indices,
        parent_indices,
        nodes_for_render_indices
    )
    
    # 4. Extract active indices up to to_render
    render_indices = render_indices[:to_render]
    parent_indices = parent_indices[:to_render]
    nodes_for_render_indices = nodes_for_render_indices[:to_render]
    
    # 5. Call get_interpolation_weights
    get_interpolation_weights(
        render_indices,
        threshold,
        scene.gaussians.nodes,
        scene.gaussians.boxes,
        viewpoint.camera_center.cpu(),
        interpolation_weights,
        num_siblings
    )
    
    interpolation_weights = interpolation_weights[:to_render]
    num_siblings = num_siblings[:to_render]
    
    # 6. Render the image
    rendered_image = render_post(
        viewpoint=viewpoint,
        gaussians=scene.gaussians,
        pipeline=pipeline,
        background_color=background_color,
        render_indices=render_indices,
        parent_indices=parent_indices,
        interpolation_weights=interpolation_weights,
        num_node_kids=num_siblings
    )
    
    # Clamp result to [0.0, 1.0]
    rendered_image = torch.clamp(rendered_image, 0.0, 1.0)
    
    # 7. Evaluation handling
    if eval_mode and alpha_mask is not None:
        rendered_image = rendered_image * alpha_mask
        # ground_truth = ground_truth * alpha_mask  # Applied to GT before metrics [S1, unofficial]
        
    if train_test_exp:
        h, w, _ = rendered_image.shape
        rendered_image = rendered_image[:, w // 2 :, :]
        
    return rendered_image
```

### Edge Cases and Pitfalls
*   **Camera Center**: `viewpoint.camera_center` must be a 3D vector [S1, unofficial].
*   **Empty Selection**: If `to_render` is 0, the render step should handle empty inputs gracefully to avoid crashes in `render_post` [G].
*   **Malformed Input**: If `scene.gaussians.nodes` or `boxes` are empty or malformed, `expand_to_size` may fail [G].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Measured Performance**: Not given in the sources [S1, unofficial].
*   **Scaling**: Not given in the sources [S1, unofficial].
*   **Strengths**: Reduces computational cost by only processing relevant nodes [S1, unofficial].
*   **Limitations**: Not given in the sources [S1, unofficial].
*   **When to use**: Not given in the sources [S1, unofficial].
*   **When not to use**: Not given in the sources [S1, unofficial].

## Background
The method is part of the Hierarchical 3D Gaussians framework, an extension of 3D Gaussian Splatting [S1, unofficial]. It was introduced by the GRAPHDECO research group at Inria [S1, unofficial]. The code is available in the `graphdeco-inria/hierarchical-3d-gaussians` repository [S1, unofficial].

## Sources
[S1] graphdeco-inria/hierarchical-3d-gaussians, https://github.com/graphdeco-inria/hierarchical-3d-gaussians, fetched 2026-11-03 (unofficial)
