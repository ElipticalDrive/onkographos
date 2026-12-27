# eval3d

Also called: ray-based 3D gaussian evaluation

## Overview
eval3d is a rendering evaluation method for 3D Gaussian particles that computes the Gaussian response along the pixel's view ray rather than using the projected 2D footprint [S1, unofficial]. It solves the visual degradation (washed-out, hazy appearance) that occurs when scenes trained with the 3D Gaussian Unscented Transform (3DGUT) are rendered using standard EWA splatting [S1, unofficial]. It is distinct from its parent [3D Gaussian Unscented Transform (3DGUT)](9154-3d-gaussian-unscented-transform-3dgut.md) in that it implements the specific ray-based evaluation metric required by 3DGUT-trained data, whereas 3DGUT provides the training and projection framework [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians (position, covariance, opacity, color) and camera parameters [S1, unofficial].
*   **Output:** A rendered image where Gaussian contributions are evaluated via ray intersection/response [S1, unofficial].

**Data Structures:**
*   **Per-splat cache:** An extra texture storing ray terms [S1, unofficial].
    *   **Size:** 16 bytes per splat [S1, unofficial].
    *   **Content:** Specific ray terms required for the fragment shader evaluation (exact fields not specified in sources) [S1, unofficial].

**Steps:**
1.  **Projector Stage:** For each Gaussian splat, compute the necessary ray terms and write them to the per-splat cache texture (16 bytes per splat) [S1, unofficial].
2.  **Fragment Stage:** Interpolate the cached ray terms linearly across the splat's quad [S1, unofficial]. Evaluate the Gaussian response exactly using the interpolated terms and the pixel's view ray [S1, unofficial].
3.  **Fallbacks and Exceptions:** Picking, rings, and selection operations continue to use the existing EWA footprint, not the eval3d evaluation [S1, unofficial]. Orthographic views fall back to standard EWA evaluation [S1, unofficial].

**Parameters:**
*   **Toggle:** A per-layer "3D Evaluation" toggle in the UI [S1, unofficial].
    *   **Default:** Off [S1, unofficial].
    *   **Persistence:** Saved in the document [S1, unofficial].
    *   **Scope:** Per-layer, as the training method depends on how the scene was trained and PLY files do not mark 3DGUT scenes [S1, unofficial].

**Pitfalls:**
*   **Incomplete Projection:** The implementation of eval3d does not include the full Unscented Transform (UT) projection logic from 3DGUT [S1, unofficial].
*   **Quad Bounds:** For undistorted pinhole views, the UT only affects the quad bounds, which still originate from the EWA footprint [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_eval3d(gaussians, camera, layer_config):
    """Renders 3D Gaussians using ray-based evaluation if enabled."""
    if not layer_config.eval3d_enabled:
        # Fallback to standard EWA splatting when toggle is off
        return standard_ewa_rasterize(gaussians, camera)
    
    # Allocate per-splat cache texture (16 bytes per splat)
    cache = allocate_texture(len(gaussians) * 16)
    
    # Step 1: Projector writes ray terms to cache
    for i, gaussian in enumerate(gaussians):
        # Compute ray terms specific to the view ray and gaussian
        # Exact formula for these 16 bytes is not provided in sources [S1, unofficial]
        ray_terms = compute_ray_terms(gaussian, camera)
        cache.write(i * 16, ray_terms)
    
    # Step 2: Fragment stage evaluation
    output_image = allocate_image(camera.resolution)
    for pixel in output_image:
        # Find quads covering this pixel
        covering_quads = find_quads_covering_pixel(pixel, gaussians)
        for quad in covering_quads:
            # Interpolate cached ray terms linearly across the quad
            uv = pixel.uv_on_quad(quad)
            interpolated_terms = cache.read_at_uv(quad.cache_offset, uv)
            # Evaluate Gaussian response exactly using view ray
            view_ray = camera.view_ray_at(pixel)
            response = evaluate_ray_response(interpolated_terms, view_ray)
            # Accumulate color
            output_image.accumulate(pixel, response)
    return output_image
```

## Operating characteristics
*   **Performance:** On a 6M-gaussian 3DGUT-trained scene at 960x540 resolution, eval3d achieved a PSNR of 38.2 dB and a mean absolute error of 1.1 (0-255) compared to gsplat's 3DGUT rasterizer [S1, unofficial].
*   **Comparison:** Stock EWA (toggle off) on the same scene achieved 33.0 dB PSNR and 3.0 mean absolute error [S1, unofficial].
*   **Strengths:** Correctly renders scenes trained with 3DGUT, avoiding the washed-out/hazy artifacts of EWA [S1, unofficial].
*   **Limitations:** Does not implement the full UT projection; relies on EWA footprint for quad bounds in undistorted pinhole views [S1, unofficial]. Requires manual toggle per layer as PLY files do not indicate training method [S1, unofficial].

## Background
eval3d was proposed as a contribution to the SuperSplat viewer to support scenes trained with NVIDIA's 3dgrut or gsplat with `with_ut`/`with_eval3d` [S1, unofficial]. The method addresses the discrepancy between the training objective (ray-based evaluation) and the default rendering engine (EWA splatting) [S1, unofficial]. The implementation was developed by husuninder and proposed via a GitHub issue in October 2026 [S1, unofficial].

## Sources
[S1] Proposal: ray-based 3D gaussian evaluation (eval3d) for 3DGUT-trained scenes, https://github.com/playcanvas/supersplat/issues/1067, fetched 2026-10-27 (unofficial)
