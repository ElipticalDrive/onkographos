# NeRF with Learned Background

Also called: Background Scene Representation, Learned Background NeRF

## Overview
A method for rendering the background behind the primary scene geometry using a separate neural radiance field (NeRF) conditioned on viewing direction, combined with the primary scene's opacity to blend the results [S1][S2, unofficial]. It solves the gap between diverse background training data and foreground-only focus, alleviating the burden on the foreground NeRF and helping to remove floating artifacts [S1]. It sets itself apart from [NeRF Background Rendering](19907-nerf-background-rendering.md) by using a learned background field rather than a constant color or occupancy grid for the background region [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray parameters (origin, direction), primary scene state (trained NeRF), background NeRF state [S2, unofficial].
*   **Output:** Composed RGB image, opacity map, sample counts [S2, unofficial].

**Data Structures:**
*   `BackgroundNeRF`: A neural network taking ray direction as input [S1].
*   `PrimaryNeRF`: The standard NeRF for the foreground scene [S2, unofficial].
*   `BackgroundColor`: A constant color vector used as a fallback [S2, unofficial].

**Steps:**
1.  **Primary Rendering:** Render the primary scene using the standard volume rendering process to obtain the composed RGB (`comp_rgb_fg`), opacity (`opacity_fg`), and other metadata (`num_samples_fg`, `rays_valid_fg`) [S2, unofficial].
2.  **Background Check:** If the `learned_background` configuration flag is true, proceed to step 3 [S2, unofficial]. Otherwise, set `comp_rgb_bg` to `BackgroundColor`, and set `opacity_bg`, `num_samples_bg`, and `rays_valid_bg` to zero [S2, unofficial].
3.  **Background Rendering:** Pass the ray direction to the `BackgroundNeRF` to generate the background color (`comp_rgb_bg`) [S1][S2, unofficial]. The background NeRF conditions on the viewing direction to generate a harmonious background [S1].
4.  **Composition:** Combine the primary and background results [S2, unofficial]. The final composed RGB is calculated as:
    $$ \text{comp\_rgb} = \text{comp\_rgb\_fg} + \text{comp\_rgb\_bg} \times (1.0 - \text{opacity\_fg}) $$
    where $\text{comp\_rgb\_fg}$ is the foreground RGB, $\text{comp\_rgb\_bg}$ is the background RGB, and $\text{opacity\_fg}$ is the foreground opacity [S2, unofficial]. The total number of samples and valid rays are summed:
    $$ \text{num\_samples} = \text{num\_samples\_fg} + \text{num\_samples\_bg} $$
    $$ \text{rays\_valid} = \text{rays\_valid\_fg} + \text{rays\_valid\_bg} $$
    [S2, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_with_learned_background(rays, primary_nerf, background_nerf, background_color, learned_background_enabled):
    """
    Renders a frame by combining a primary scene NeRF and a learned background NeRF.
    
    Args:
        rays: Ray origins and directions.
        primary_nerf: The primary scene NeRF model.
        background_nerf: The background NeRF model.
        background_color: Constant fallback color for background.
        learned_background_enabled: Boolean flag for using learned background.
        
    Returns:
        dict: Composed RGB, opacity, num_samples, rays_valid.
    """
    # Step 1: Render primary scene
    out_fg = primary_nerf(rays)
    comp_rgb_fg = out_fg['comp_rgb']
    opacity_fg = out_fg['opacity']
    num_samples_fg = out_fg['num_samples']
    rays_valid_fg = out_fg['rays_valid']
    
    # Step 2 & 3: Handle background
    if learned_background_enabled:
        # Background NeRF conditions on ray direction [S1][S2, unofficial]
        out_bg = background_nerf(rays)
        comp_rgb_bg = out_bg['comp_rgb']
        opacity_bg = out_bg['opacity']
        num_samples_bg = out_bg['num_samples']
        rays_valid_bg = out_bg['rays_valid']
    else:
        # Fallback to constant background color [S2, unofficial]
        comp_rgb_bg = background_color
        opacity_bg = 0.0
        num_samples_bg = 0
        rays_valid_bg = 0
        
    # Step 4: Combine results [S2, unofficial]
    comp_rgb = comp_rgb_fg + comp_rgb_bg * (1.0 - opacity_fg)
    num_samples = num_samples_fg + num_samples_bg
    rays_valid = rays_valid_fg + rays_valid_bg
    
    return {
        'comp_rgb': comp_rgb,
        'opacity': opacity_fg,
        'num_samples': num_samples,
        'rays_valid': rays_valid
    }
```

**Parameters:**
*   `learned_background`: Boolean flag enabling the background NeRF pass [S2, unofficial].
*   `background_color`: Constant color used when `learned_background` is false or as a fallback [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Textureless Sky:** Directly using a background NeRF for foreground-background separation on textureless sky (which lacks motion parallax) can lead to reconstructions contained in spherical shells [S3]. This requires specific supervision strategies (see Subtopics) [S3].
*   **Range Issues:** Large guidance weights in diffusion-based training can cause predictions to exceed the $[-1, 1]$ range, leading to train-test mismatches, though this is less of an issue in the rendering pass itself [S1].

## Subtopics

### Sky and Background Supervision
A supervision strategy for textureless sky and background rays using semantic masks and a free-space penalty loss to prevent spherical shell reconstructions [S3]. It addresses the pitfall where direct background NeRF usage on textureless sky leads to spherical shell artifacts [S3]. It uses an L1 loss for color ($L_{COLOR}$) and an eikonal term for SDF regularization ($L_{REG}$) [S3]. A free-space penalty loss ($L_{MASK}$) is applied with a small weight to remove sky while keeping foreground structures intact, as semantic masks for the background are imperfect and may contain foreground structures [S3].

## Operating characteristics
*   **Time Complexity:** Increases rendering time by the cost of an additional NeRF forward pass for the background, conditioned on ray direction [S1].
*   **Memory Complexity:** Requires storing the parameters for the additional background NeRF [S1].
*   **Performance:** Alleviates the burden for the foreground NeRF and helps remove floating artifacts [S1].
*   **Strengths:** Generates coherent and harmonious backgrounds, handling diverse background training data better than constant colors [S1].
*   **Limitations:** Can suffer from spherical shell reconstructions on textureless sky without proper supervision [S3].

## Background
Originated in the context of lifting in-the-wild 2D photos to 3D objects with 360° views, where diffusion models are trained on images with diverse backgrounds but the focus is on the foreground object [S1]. The method was developed to solve the gap between diverse background training data and foreground-only focus [S1]. It is used in conjunction with NeRF-based 3D reconstruction pipelines [S1, S3].

## Sources
[S1] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
[S2] city-super/GSDF, https://github.com/city-super/GSDF, fetched 2026-10-27 (unofficial)
[S3] Neural 3D Reconstruction in the Wild, https://doi.org/10.1145/3528233.3530718, fetched 2026-10-29
