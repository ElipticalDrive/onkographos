# Multi-Resolution Sphere Tracing

Also called: Gradually increasing resolution, Gradually increasing resolution as sphere tracing progresses

## Overview
Multi-Resolution Sphere Tracing is a rendering strategy that accelerates sphere tracing by applying the algorithm at gradually increasing resolutions across multiple render passes [S1, S2, S3, unofficial]. It leverages the observation that rays have already been traced far along during coarse passes, reducing the computational burden for the final high-resolution steps [S2, unofficial]. Unlike single-resolution approaches, it trades off early-pass precision for significant performance gains, particularly for fast-converging algorithms [S1, S3, unofficial].

## How it works
Multi-Resolution Sphere Tracing operates by executing a sequence of render passes, each at a different resolution. The core insight is that the geometric structure of the scene is captured coarsely in early passes, allowing subsequent passes to focus computational effort on refining the surface details near the ray-surface intersection [S2, unofficial].

### Inputs and Outputs
*   **Input:** A signed distance field (SDF) or implicit surface definition, camera parameters, and a total iteration budget $N_{total}$ for each ray [S1, S2, unofficial].
*   **Output:** A final color and depth buffer at full resolution [S3, unofficial].

### Data Structures
The method requires storage for intermediate render targets. For $P$ passes, $P$ textures are typically allocated, where texture $i$ has dimensions $W_i \times H_i$.
*   **Resolution Buffer:** Stores depth values.
*   **Color Buffer:** Stores accumulated color or shading information.
*   **Sampling:** When transitioning between resolutions, depth values are fetched using nearest-neighbor sampling, while color values use bilinear interpolation [S3, unofficial].

### Parameters and Schedule
The performance of the method depends heavily on the schedule of resolution changes and iteration distribution. Equal subdivision of iterations across passes yields inferior performance [S1, S2, S3, unofficial]. The sources provide specific optimized patterns for common pass counts [S1, S2, S3, unofficial].

#### Resolution Ratios
Let $R_{final}$ be the target resolution. The resolution for pass $i$ (where $i=1 \dots P$) is defined by a ratio $r_i$:
*   **Two passes ($P=2$):** $r_1 = 1/2$, $r_2 = 1$ [S1, S2, S3, unofficial].
*   **Four passes ($P=4$):** $r_1 = 1/4$, $r_2 = 1/2$, $r_3 = 3/4$, $r_4 = 1$ [S1, S2, S3, unofficial].
*   **Six passes ($P=6$):** $r_1 = 1/6$, $r_2 = 1/3$, $r_3 = 1/2$, $r_4 = 2/3$, $r_5 = 5/6$, $r_6 = 1$ [S1, S2, S3, unofficial].

#### Iteration Distribution
Let $N_i$ be the number of iterations allocated to pass $i$. The sum $\sum N_i = N_{total}$. The sources recommend the following distributions [S1, S2, S3, unofficial]:
*   **Two passes:** $N_1 = \frac{1}{8} N_{total}$, $N_2 = \frac{7}{8} N_{total}$ [S1, S2, S3, unofficial].
*   **Four passes:** $N_1 = \frac{1}{8} N_{total}$, $N_2 = \frac{1}{8} N_{total}$, $N_3 = \frac{1}{8} N_{total}$, $N_4 = \frac{5}{8} N_{total}$ [S1, S2, S3, unofficial].
*   **Six passes:** $N_1 = \frac{1}{8} N_{total}$, $N_2 = \frac{1}{8} N_{total}$, $N_3 = \frac{1}{8} N_{total}$, $N_4 = \frac{1}{8} N_{total}$, $N_5 = \frac{1}{8} N_{total}$, $N_6 = \frac{3}{8} N_{total}$ [S1, S2, S3, unofficial].

### Algorithm Steps
1.  **Initialize:** Determine the number of passes $P$ and the resolution ratios $r_i$ and iteration counts $N_i$ based on the chosen schedule. Allocate render targets for each pass.
2.  **Loop Passes:** For $i = 1$ to $P$:
    a.  **Set Resolution:** Configure the viewport and texture coordinates to match resolution $r_i \times R_{final}$.
    b.  **Ray Marching:** For each pixel in the current resolution:
        i.  Initialize ray origin and direction.
        ii. Perform sphere tracing for $N_i$ iterations.
        iii. If the surface is hit (distance $< \epsilon$), record depth and color.
        iv. If the ray escapes or exceeds iterations, record appropriate fallback values.
    c.  **Upsample/Interpolate:** If $i < P$, prepare the output of pass $i$ as input for pass $i+1$.
        *   Depth values are sampled using nearest-neighbor filtering to preserve sharp edges [S3, unofficial].
        *   Color values are sampled using bilinear interpolation [S3, unofficial].
        *   *Note:* The sources imply that the "start" of the ray march in pass $i+1$ benefits from the position determined in pass $i$, effectively skipping the coarse traversal phase for rays that are already close to the surface [S2, unofficial].
3.  **Final Output:** The result of the final pass ($i=P$) is the final image [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_resolution_sphere_tracing(total_iterations, passes_config):
    """
    passes_config: List of tuples (resolution_ratio, iteration_fraction)
    Example for 2 passes: [(0.5, 1/8), (1.0, 7/8)]
    """
    # Allocate render targets for each pass
    render_targets = []
    for res_ratio, _ in passes_config:
        w, h = int(res_ratio * SCREEN_WIDTH), int(res_ratio * SCREEN_HEIGHT)
        render_targets.append(create_texture(w, h))

    current_depth_buffer = None
    current_color_buffer = None

    for i, (res_ratio, iter_frac) in enumerate(passes_config):
        # 1. Set Resolution
        width = int(res_ratio * SCREEN_WIDTH)
        height = int(res_ratio * SCREEN_HEIGHT)
        
        # 2. Ray Marching
        new_depth_buffer = create_texture(width, height)
        new_color_buffer = create_texture(width, height)
        
        for y in range(height):
            for x in range(width):
                # Map pixel to UV coordinates
                uv = (x / width, y / height)
                
                # Initialize ray
                ray_origin, ray_direction = get_ray_for_uv(uv)
                
                # Sphere Tracing
                # If this is not the first pass, we can use previous depth to 
                # initialize or skip coarse steps. The sources state that 
                # "rays have already been traced far along" [S2, unofficial].
                # Implementation detail: The previous pass's depth provides 
                # a starting point closer to the surface.
                
                current_dist = 0.0
                hit = False
                
                # Allocate iterations for this pass
                n_iters = int(total_iterations * iter_frac)
                
                for step in range(n_iters):
                    # Evaluate SDF
                    d = evaluate_sdf(ray_origin + ray_direction * current_dist)
                    
                    if d < EPSILON:
                        hit = True
                        break
                    
                    if current_dist > MAX_DISTANCE:
                        break
                        
                    current_dist += d
                
                if hit:
                    new_depth_buffer[x, y] = current_dist
                    new_color_buffer[x, y] = shade(ray_origin + ray_direction * current_dist)
                else:
                    new_depth_buffer[x, y] = MAX_DISTANCE
                    new_color_buffer[x, y] = BACKGROUND_COLOR

        # 3. Upsample/Interpolate for next pass
        if i < len(passes_config) - 1:
            # Prepare for next pass: The next pass runs at higher resolution.
            # We need to map the current lower-res results to the higher-res grid.
            # The sources specify nearest neighbor for depth, bilinear for color [S3, unofficial].
            
            next_res_ratio = passes_config[i+1][0]
            next_width = int(next_res_ratio * SCREEN_WIDTH)
            next_height = int(next_res_ratio * SCREEN_HEIGHT)
            
            # Resize buffers for the next pass's input
            # Note: In a real implementation, this might be done via texture sampling 
            # during the next pass's ray initialization or as a pre-processing step.
            # Here we explicitly resize to match the data structure requirements.
            
            current_depth_buffer = resize_texture(new_depth_buffer, next_width, next_height, filter='nearest')
            current_color_buffer = resize_texture(new_color_buffer, next_width, next_height, filter='bilinear')
            
            # Update render targets for the next iteration
            render_targets[i] = new_depth_buffer # Store if needed for debugging
            
        else:
            # Final pass
            final_depth = new_depth_buffer
            final_color = new_color_buffer

    return final_color
```

### Edge Cases and Pitfalls
*   **Equal Iteration Subdivision:** Dividing iterations equally among passes results in inferior performance compared to the recommended uneven distributions [S1, S2, S3, unofficial].
*   **Convergence Speed:** Algorithms that converge slowly (e.g., basic sphere tracing) gain less from this strategy than faster-converging algorithms (e.g., enhanced sphere tracing) [S1, S2, S3, unofficial].
*   **Sampling Artifacts:** Using bilinear interpolation for depth would blur the surface; nearest-neighbor is required for depth to maintain sharpness [S3, unofficial].

## Operating characteristics
*   **Performance Gain:** Multi-resolution sphere tracing can increase performance by up to 20% for enhanced sphere tracing with two resolutions [S1, S2, unofficial]. The gain varies depending on the underlying algorithm [S2, unofficial].
*   **Complexity:** The method adds overhead for multiple render passes and texture resizing/sampling. However, it reduces the total number of SDF evaluations in the high-resolution pass because rays start closer to the surface [S2, unofficial].
*   **Scaling:** The strategy is effective for all sphere tracing algorithms but the scale of improvement depends on the algorithm's convergence rate [S2, S3, unofficial].
*   **Limitations:** Slower-converging algorithms see smaller gains [S1, S3, unofficial]. The optimal resolution change strategy is not universally fixed and may require further research or tuning for specific scenes [S1, S3, unofficial].

## Background
Multi-Resolution Sphere Tracing was presented as a strategy to improve sphere tracing performance in the paper "Accelerating Sphere Tracing" [S1, S2, S3, unofficial]. The authors demonstrated that gradually increasing resolution as sphere tracing progresses offers improvements for all algorithms, leveraging the fact that nearby rays march similarly and that coarse passes capture the general geometry [S2, unofficial]. The work was supported by the European Union, co-financed by the European Social Fund [S1, S2, S3, unofficial].

## Sources
[S1] Accelerating Sphere Tracing, https://doi.org/10.2312/egs.20181037, fetched 2026-10-26 (unofficial)
[S2] (PDF) Accelerating Sphere Tracing - ResearchGate, https://www.researchgate.net/publication/329152815_Accelerating_Sphere_Tracing, fetched 2026-11-04 (unofficial)
[S3] Accelerating Sphere Tracing, https://people.inf.elte.hu/csabix/publications/articles/eurographics-2018-shortpaper.pdf, fetched 2026-10-28 (unofficial)
