# Reprojection with Temporal Accumulation

Also called: Frame interpolation, Reverse reprojection caching, TAA via reprojection, Temporal Anti-Aliasing (TAA) via reprojection

## Overview
Reprojection with Temporal Accumulation stabilizes voxel and volume rendering over time by blending the current frame's computed color with an accumulated history buffer from the previous frame, using camera motion vectors to align pixels [S2, unofficial]. It solves the problem of temporal flickering and noise in stochastic volume rendering by leveraging temporal coherence, reducing the required sample count per frame [S2, unofficial]. It sets itself apart from [Inter-Ray Coherency](1030-inter-ray-coherency.md) by operating in image space (pixel-based) rather than ray space, and from [Temporal Differential Rendering](5499-temporal-differential-rendering.md) by accumulating raw radiance values rather than differential quantities [S1, S2, unofficial].

## How it works
The method consists of two primary phases: reprojection validation and temporal blending [S1, S2, unofficial]. It requires access to the current frame's color and world position, as well as the previous frame's color, normal, material ID, and offset ID [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- Current frame color $C_{curr}$ and world position $P_{curr}$ at pixel sample position $(u, v)$ [S2, unofficial].
- Previous frame textures: $T_{prev\_color}$, $T_{prev\_normal}$, $T_{prev\_mat}$, $T_{prev\_offset}$ [S1, unofficial].
- Camera matrices: Current projection matrix $M_{proj}$, previous view matrix $M_{prev\_view}$ [S1, unofficial].
- Parameters: `reproject` weight $w_{rep}$, `reprojection_factor` $\alpha$, `indirect_lighting` flag [S1, S2, unofficial].

**Outputs:**
- Final accumulated color $C_{final}$ [S2, unofficial].
- Updated accumulation buffer for the next frame [S2, unofficial].

### Data Structures
The method uses the following texture layouts for history storage [S1, S2, unofficial]:
- **Previous Frame Textures** (read-only):
  - `prev_color_tex`: `texture_2d<f32>` (RGB/A color) [S1, unofficial].
  - `prev_normal_tex`: `texture_2d<f32>` (surface normal) [S1, unofficial].
  - `prev_mat_tex`: `texture_2d<f32>` (material ID) [S1, unofficial].
  - `prev_offset_tex`: `texture_2d<f32>` (offset ID) [S1, unofficial].
- **Current Frame Attachments** (read/write):
  - `colour_attachment`: `texture_2d<f32>` (current computed color) [S2, unofficial].
  - `position_attachment`: `texture_storage_2d<rgba32float, read_write>` (world position) [S2, unofficial].
  - `accumulation_attachment`: `texture_storage_2d<rgba16float, read_write>` (history buffer) [S2, unofficial].

### Steps
1. **Reproject Current Position:** Transform the current world position $P_{curr}$ into the previous frame's clip space [S2, unofficial].
   $$ P_{clip} = M_{proj} \cdot M_{prev\_view} \cdot [P_{curr}, 1]^T $$
   Perform perspective division to obtain normalized device coordinates (NDC):
   $$ p = \frac{P_{clip}.xyz}{P_{clip}.w} $$
   Convert NDC to previous frame UV coordinates:
   $$ uv_{prev} = \left( \frac{p.x + 1.0}{2.0}, \frac{1.0 - p.y}{2.0} \right) $$
   *(Note: Y-axis inversion is applied for texture coordinate systems)* [S1, unofficial].

2. **Validate History:** Sample the previous frame's auxiliary buffers at $uv_{prev}$ [S1, unofficial]:
   - $C_{hist} = T_{prev\_color}(uv_{prev})$ [S1, unofficial].
   - $N_{hist} = T_{prev\_normal}(uv_{prev})$ [S1, unofficial].
   - $M_{hist} = T_{prev\_mat}(uv_{prev})$ [S1, unofficial].
   - $O_{hist} = T_{prev\_offset}(uv_{prev})$ [S1, unofficial].
   
   Check validity conditions [S1, S2, unofficial]:
   - $uv_{prev} \in [0, 1]$ (within bounds) [S1, unofficial].
   - $M_{curr} == M_{hist}$ (material ID match) [S1, unofficial].
   - $\|N_{curr} - N_{hist}\| < 0.1$ (normal distance threshold) [S1, unofficial].
   - $O_{curr} == O_{hist}$ (offset ID match) [S1, unofficial].
   - If `indirect_lighting` is zero or `reprojection_factor` $\le 0.0$, skip blending [S2, unofficial].

3. **Compute Local Bounds (Edge Detection):** To prevent ghosting across edges, compute local color bounds using the current pixel and its 8 neighbors ($sample_0 \dots sample_8$) [S2, unofficial]:
   - Calculate `min_col` and `max_col` as the component-wise minimum and maximum of the current pixel and its neighbors [S2, unofficial].
   - Some implementations average the 'plus' bounds (cross pattern) and 'square' bounds (3x3 pattern) [S2, unofficial].

4. **Blend Colors:** If valid, blend the current color $C_{curr}$ with the history color $C_{hist}$ using `reprojection_factor` $\alpha$ (some implementations use a fixed $\alpha=0.1$) [S1, S2, unofficial]:
   $$ C_{mixed} = \alpha \cdot C_{curr} + (1 - \alpha) \cdot C_{hist} $$
   Apply the reprojection weight $w_{rep}$:
   $$ C_{final} = w_{rep} \cdot C_{mixed} + (1 - w_{rep}) \cdot C_{curr} $$
   *(Note: If $w_{rep}=1$, this simplifies to standard blending)* [S1, unofficial].

5. **Clamp:** Clamp $C_{final}$ to the local bounds [`min_col`, `max_col`] to prevent bleeding across discontinuities [S2, unofficial].

6. **Update Accumulation:** Store $C_{final}$ into `accumulation_attachment` for use in the next frame [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reprojection_step(u, v, C_curr, P_curr, N_curr, M_curr, O_curr, 
                      M_proj, M_prev_view, 
                      T_prev_color, T_prev_normal, T_prev_mat, T_prev_offset,
                      current_color, reprojection_factor, w_rep, indirect_lighting):
    """
    u, v: Current screen coordinates
    C_curr: Current frame color (vec3/vec4)
    P_curr: Current world position (vec3)
    N_curr: Current normal (vec3)
    M_curr: Current material ID
    O_curr: Current offset ID
    M_proj: Current projection matrix
    M_prev_view: Previous view matrix
    T_prev_*: Previous frame textures
    current_color: Current frame color buffer for neighbor sampling
    reprojection_factor: Blend weight alpha (0.0 to 1.0)
    w_rep: Reproject weight (0.0 to 1.0)
    indirect_lighting: Integer flag
    """
    
    # Step 1: Reproject
    P_homogeneous = vec4(P_curr, 1.0)
    P_prev_clip = M_proj * M_prev_view * P_homogeneous
    
    # Perspective division
    p_ndc = P_prev_clip.xyz / P_prev_clip.w
    
    # Check NDC range [-1, 1]
    if not (-1.0 <= p_ndc.x <= 1.0 and -1.0 <= p_ndc.y <= 1.0 and p_ndc.w > 0.0):
        return C_curr # Disocclusion or invalid projection
        
    # Convert to UV (handle Y-flip for texture coords)
    uv_prev_x = (p_ndc.x + 1.0) * 0.5
    uv_prev_y = (1.0 - p_ndc.y) * 0.5
    uv_prev = vec2(uv_prev_x, uv_prev_y)
    
    # Check UV bounds
    if not (0.0 <= uv_prev.x <= 1.0 and 0.0 <= uv_prev.y <= 1.0):
        return C_curr
        
    # Check flags
    if indirect_lighting == 0 or reprojection_factor <= 0.0:
        return C_curr
        
    # Step 2: Validate
    C_hist = sample(T_prev_color, uv_prev)
    N_hist = sample(T_prev_normal, uv_prev)
    M_hist = sample(T_prev_mat, uv_prev)
    O_hist = sample(T_prev_offset, uv_prev)
    
    # Validation checks
    if M_curr != M_hist:
        return C_curr
    if length(N_curr - N_hist) >= 0.1:
        return C_curr
    if O_curr != O_hist:
        return C_curr
        
    # Step 3: Local Bounds (Edge Detection)
    # Sample 8 neighbors from the current color buffer for min/max bounds
    neighbors = [
        sample(current_color, uv_prev + vec2(-1, -1)),
        sample(current_color, uv_prev + vec2(0, -1)),
        sample(current_color, uv_prev + vec2(1, -1)),
        sample(current_color, uv_prev + vec2(-1, 0)),
        sample(current_color, uv_prev + vec2(1, 0)),
        sample(current_color, uv_prev + vec2(-1, 1)),
        sample(current_color, uv_prev + vec2(0, 1)),
        sample(current_color, uv_prev + vec2(1, 1))
    ]
    # Include current pixel
    all_colors = [C_curr] + neighbors
    min_col = min(all_colors)
    max_col = max(all_colors)
    
    # Step 4: Blend
    C_mixed = reprojection_factor * C_curr + (1.0 - reprojection_factor) * C_hist
    C_final = w_rep * C_mixed + (1.0 - w_rep) * C_curr
    
    # Step 5: Clamp
    C_final = clamp(C_final, min_col, max_col)
    
    return C_final
```

### Parameters
- `reproject` ($w_{rep}$): Weight applied to the reprojected color. Defined in `Settings` struct [S1, unofficial].
- `reprojection_factor` ($\alpha$): Float uniform controlling the blend weight between the current frame and the accumulation buffer. If $\le 0.0$, reprojection is skipped [S2, unofficial].
- `indirect_lighting`: Unsigned integer uniform. Reprojection is only performed if this is non-zero [S2, unofficial].

### Edge Cases and Pitfalls
- **Disocclusion:** If the projected previous position is outside NDC range $[-1, 1]$, the pixel is newly visible or occluded. Blending history in this case causes ghosting [S2, unofficial].
- **Precision:** Floating-point precision in matrix multiplication and perspective division can cause jitter in reprojection coordinates, leading to "shimmering" if not handled by robust validation [S1, unofficial].
- **Depth Ambiguity:** In volume rendering, there is no single surface depth [S3]. Standard depth-based reprojection fails. This method uses material/normal/offset validation as a proxy for surface consistency [S1, unofficial].

## Subtopics

### [Temporal Reprojection for Linear Models](11484-temporal-reprojection-for-linear-models.md)
A technique to exploit temporal coherence by reprojecting linear models (coefficients and features) rather than just pixel colors, allowing the model to react immediately to abrupt changes in camera, light, or transfer functions. It sets itself apart from its parent [Reprojection with Temporal Accumulation](8337-reprojection-with-temporal-accumulation.md) by maintaining a predictive linear regression model per pixel instead of a simple color accumulator, and from its sibling [Temporal Gradient Denoising](15080-temporal-gradient-denoising.md) by operating on regression coefficients and history buffers rather than spatial gradients.

### [Temporal Gradient Denoising](15080-temporal-gradient-denoising.md)
Temporal Gradient Denoising reduces noise in volume rendering by applying temporal reprojection and blending to gradient images rather than the final radiance image. It solves the problem of high noise levels in Monte Carlo volume rendering, particularly in high-order scattering-dominant media, while avoiding the visible bias and artifacts that occur when denoising the original image directly. It sets itself apart from standard temporal accumulation by operating on the derivative of the radiance with respect to a source parameter (albedo), leveraging the fact that denoising artifacts in the gradient domain are not directly visible in the final color.

### Alpha-Max Quasi-Depth Motion Vector
A method to compute screen-space motion vectors for direct volume rendering (DVR) by using the 3D position of the point with maximum alpha along the ray as a proxy for depth, enabling temporal reprojection despite the lack of a single surface depth value [S3]. For each pixel, the point $p$ in world space with maximum alpha along the ray is identified [S3]. This point is reprojected to the previous frame's coordinates $(u', v')$ using previous camera matrices [S1, unofficial]. The motion vector is $(u-u', v-v')$. This heuristic provides an acceptable approximation for motion estimation in DVR [S3].

### Frame Averaging at Rest
A post-processing technique where, when the camera stops, consecutive frames are averaged with tiny sub-pixel offsets so the image settles into a clean still [S4, unofficial]. This is used in progressive loading scenarios to refine static images without requiring additional ray samples, effectively performing temporal anti-aliasing during idle periods [S4, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel for reprojection and blending, assuming constant-time texture sampling and validation [G]. The cost is independent of volume resolution, depending only on screen resolution [G].
- **Memory Complexity:** Requires storage for previous frame textures (color, normal, material, offset) and an accumulation buffer [S1, S2, unofficial]. Typically 5 textures of screen resolution size [G].
- **Performance:** Significantly reduces noise in stochastic volume rendering, allowing for lower sample counts per frame [S2, unofficial]. Performance impact is minimal compared to the ray marching cost, as it is a post-process pass [S2, unofficial].
- **Strengths:** Effective at reducing flicker and noise in dynamic scenes. Simple to implement as a post-processing pass [S2, unofficial].
- **Limitations:** Prone to ghosting artifacts if validation fails or if objects move rapidly. Does not handle self-occlusion or complex motion well without robust motion vector generation [S3].
- **When to Use:** Real-time volume rendering with stochastic sampling (e.g., path tracing, Monte Carlo) where temporal stability is desired [S2, unofficial].
- **When Not to Use:** Scenes with rapid, unpredictable camera motion or non-rigid deformations that break temporal coherence assumptions [S3].

## Background
Reprojection with Temporal Accumulation is a technique adapted from real-time rasterization (TAA) for use in volume rendering [G]. It was implemented in various voxel rendering engines to stabilize stochastic rendering results [S1, S2, unofficial]. The use of alpha-max quasi-depth for motion vectors in DVR is described in academic literature on super-resolution for medical volume visualization [S3]. Frame averaging at rest is noted in discussions of progressive loading for large histotomography volumes [S4, unofficial].

## Sources
[S1] Holodome/voxel-water, https://github.com/Holodome/voxel-water, fetched 2026-10-24 (unofficial)
[S2] ria8651/bevy-voxel-engine, https://github.com/ria8651/bevy-voxel-engine, fetched 2026-10-27 (unofficial)
[S3] Deep Learning Based Super-Resolution for Medical Volume Visualization with Direct Volume Rendering, https://doi.org/10.1007/978-3-031-20713-6_8, fetched 2026-10-26
[S4] Volume rendering: progressive multiscale loading, sorted compositing, lighting and more from a histotomography fork (2.8 TB volume @ 16bits) - what, if anything, would be worth upstreaming?, https://github.com/google/neuroglancer/issues/1134, fetched 2026-10-26 (unofficial)
