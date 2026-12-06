# Gaussian Splat TAA Jitter Integration

Also called: gaussian_splatting: render splats with the engine's TAA jitter

## Overview
This method integrates temporal anti-aliasing (TAA) jitter into the Gaussian Splatting rendering pipeline to prevent splats from appearing "swimming" or bit-stable while surrounding meshes are correctly jittered [S1, unofficial]. It solves the problem where splats, previously rendered with an unjittered projection matrix, failed to accumulate temporal history correctly under TAA and temporal upscaling (e.g., FSR2), causing residual displacement and visual artifacts [S1, unofficial]. It differs from standard mesh rendering by explicitly excluding the engine's depth correction from the jittered projection, as the Gaussian pipeline relies on linear view-space depth [S1, unofficial].

## How it works
**Inputs:**
- `scene_data->cam_projection`: The base camera projection matrix [S1, unofficial].
- `scene_data->flip_y`: Boolean indicating if the Y-axis of the projection needs flipping [S1, unofficial].
- `scene_data->taa_jitter`: A 2D vector representing the temporal jitter offset [S1, unofficial].
- `scene_data->depth_correction`: The engine's standard depth correction matrix (ignored by this method) [S1, unofficial].

**Outputs:**
- `render_projection`: The GPU projection matrix, including jitter, used for culling and rendering [S1, unofficial].

**Data Structures:**
- `Projection`: A 4x4 matrix structure. Access via `columns[row][col]` or standard indexing [S1, unofficial].
- `Vector2`: A 2D vector with `x` and `y` components [S1, unofficial].

**Steps:**
1. **Initialize:** Copy `scene_data->cam_projection` into `render_projection` [S1, unofficial].
2. **Flip Y:** If `scene_data->flip_y` is true, negate the Y-axis scaling factor:
   $$ \text{render\_projection}[1][1] = -\text{render\_projection}[1][1] $$
3. **Check Jitter:** If `scene_data->taa_jitter` is exactly $(0,0)$, return `render_projection` immediately [S1, unofficial]. This short-circuits the non-temporal path, ensuring bit-identical results to the pre-jitter state [S1, unofficial].
4. **Apply Jitter:** If `scene_data->taa_jitter` is non-zero, apply an identity-plus-translation correction to `render_projection` [S1, unofficial]. This matches the engine's standard jitter application method (e.g., `Projection::add_jitter_offset()`) [S1, unofficial]. The correction is a translation in the projection space corresponding to the jitter vector [S1, unofficial]. Do not apply the engine's depth correction, as the Gaussian pipeline uses linear view-space depth and applying depth correction would distort the splat positions [S1, unofficial].
5. **Return:** Return the modified `render_projection` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_render_projection(cam_projection, flip_y, taa_jitter):
    """
    Builds the GPU projection matrix for Gaussian Splatting with TAA jitter.
    
    Args:
        cam_projection (Matrix4x4): Base camera projection.
        flip_y (bool): Whether to flip the Y-axis.
        taa_jitter (Vector2): Temporal jitter offset (0,0) if no temporal stage.
        
    Returns:
        Matrix4x4: The jittered projection matrix.
    """
    # Step 1: Copy base projection
    render_projection = cam_projection.copy()
    
    # Step 2: Apply Y-flip if necessary
    if flip_y:
        render_projection[1][1] = -render_projection[1][1]
        
    # Step 3: Check for zero jitter
    if taa_jitter.x == 0.0 and taa_jitter.y == 0.0:
        return render_projection
        
    # Step 4: Apply TAA jitter (identity-plus-translation correction)
    # Adds the jitter vector to the translation components of the projection matrix.
    render_projection[3][0] += taa_jitter.x
    render_projection[3][1] += taa_jitter.y
    
    return render_projection
```

**Parameters:**
- `scene_data->taa_jitter`: A vector representing the temporal jitter offset. It is exactly $(0,0)$ unless a temporal stage (TAA or temporal upscaling) is active [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Cache Key:** The render cache reuse key must include the jittered projection matrix [S1, unofficial]. Previously, the key was the unjittered `p_input.projection`, causing static camera frames to re-compose frozen jitter phases every frame [S1, unofficial]. The key must be the GPU projection carrying the jitter [S1, unofficial].
- **Depth Correction:** Do not apply the engine's depth correction to the projection [S1, unofficial]. The Gaussian pipeline uses linear view-space depth, and applying depth correction would distort the splat positions [S1, unofficial].
- **Zero Jitter:** If `taa_jitter` is zero, the method must short-circuit and return the flipped matrix immediately without further modification to ensure bit-identical results to the pre-jitter state [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ for matrix modification [G]. The short-circuit for zero jitter ensures minimal overhead when no temporal stage is active [S1, unofficial].
- **Memory Complexity:** $O(1)$ additional memory for the projection matrix [G].
- **Measured Performance:**
  - **TAA:** Under TAA, splats previously had 0.0000 px displacement (bit-stable). After the fix, splats move by ~0.0156 px, matching the mesh order of magnitude (~0.0152 px) [S1, unofficial].
  - **FSR2 @1.0:** Splat displacement reduced from 0.2525 px to 0.0900 px (-64%) [S1, unofficial].
  - **FSR2 @0.5:** Splat displacement reduced from 0.3603 px to 0.0927 px (-74%) [S1, unofficial].
- **Strengths:** Eliminates "swimming" artifacts under TAA and temporal upscaling. Matches mesh jitter behavior [S1, unofficial].
- **Limitations:** Residual displacement of ~0.09 px remains under FSR2 due to FSR2 not accumulating history on splat pixels (clamped to 0.9 destination alpha) [S1, unofficial]. This is not a defect of the jitter integration but a limitation of the composite feed [S1, unofficial].
- **When to Use:** Use when rendering Gaussian Splats in a scene with TAA or temporal upscaling to ensure visual consistency with meshes [S1, unofficial].
- **When Not to Use:** Not applicable; this is a necessary fix for correct temporal behavior [S1, unofficial].

## Background
This method originated from a fix for the Gaussian Splat Renderer in Godot, where splats were not jittered, causing them to 'swim' under FSR2 and remain bit-stable (non-antialiased) under TAA, while meshes were correctly jittered [S1, unofficial]. The fix was implemented in PR #929 and #1026 by klausi3D in the `godotGS` repository [S1, unofficial]. The issue was identified as the projection uploaded to the splat GPU pipeline never carrying the engine's temporal jitter [S1, unofficial]. The fix involved modifying `GaussianSplatRenderer::build_render_projection()` to apply the jitter and updating the render cache key to include the jittered projection [S1, unofficial].

## Sources
[S1] gaussian_splatting: render splats with the engine's TAA jitter, and key the render cache on the matrix that carries it (#929), https://github.com/klausi3D/godotGS/pull/1026, fetched 2026-10-28 (unofficial)
