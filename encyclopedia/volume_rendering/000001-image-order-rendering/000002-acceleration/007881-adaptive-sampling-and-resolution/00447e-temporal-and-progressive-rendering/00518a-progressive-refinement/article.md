# Progressive Refinement

Also called: Progressive Path Tracing with Preview Scaling, Progressive Refinement Ray Casting, Progressive Rendering with Pause

## Overview
Progressive refinement is a rendering technique that generates partial images which are gradually improved in quality as the user interacts with the crude image [S1, unofficial][S3, unofficial]. It solves the problem of long rendering times by generating initial low-fidelity previews that refine interactively [S1, unofficial][S3, unofficial], and supports pausing the process to see material changes without restarting [S2]. Unlike methods that compute a final image in a single pass, progressive refinement accumulates samples over frames or resolution levels [S1, unofficial].

## How it works
The method operates via two primary paradigms: Forward Viewing (pyramid-based) and Backward Viewing (screen-space based) [S3, unofficial].

**Inputs and Outputs:**
*   **Input:** Volume dataset, camera parameters, transfer function, and user interaction state (moving vs. paused) [S3, unofficial][S4, unofficial].
*   **Output:** A rendered image that starts at low resolution/quality and converges to high resolution/quality [S3, unofficial].

**Data Structures:**
*   **Pyramid Data Structure:** A hierarchy of volume representations at decreasing resolutions, used in forward viewing [S3, unofficial].
*   **Screen Buffer:** Stores the current rendered image and a sampling mask to track which pixels have been accurately cast versus interpolated [G].

**Steps:**

1.  **Initialization:** Determine the initial rendering mode (Forward or Backward) and the coarsest resolution level of the data pyramid [S3, unofficial].
2.  **Coarse Rendering (Forward):** Render the smallest volume in the pyramid using large-footprint splats or low-resolution ray casting [S3, unofficial]. This provides the initial crude image.
3.  **Coarse Sampling (Backward):** Sample the screen at low resolution, assigning rays to a subset of pixels [S3, unofficial].
4.  **Interpolation (Backward):** Compute values for regions where no rays were emitted by interpolating from close pixels that were assigned rays [S3, unofficial].
5.  **Interaction Loop:** Maintain coarse resolution or low sampling rate during interaction to ensure interactive frame rates; use spare cycles to refine when paused [S4, unofficial].
6.  **Refinement (Forward):** Render higher-resolution components of the pyramid, replacing or adding detail to the lower-resolution base [S3, unofficial]. Rays intended to cover large screen areas are traced in lower-resolution components, while fine details are added later [S3, unofficial].
7.  **Refinement (Backward):** Cast more rays for previously interpolated or low-resolution pixels, replacing interpolated values with accurate results [S3, unofficial].
8.  **Accumulation:** Accumulate samples over frames to gradually reduce noise and improve quality [S1, unofficial].
9.  **Stopping Criteria:** Refinement continues until the user resumes interaction or a target resolution/sampling rate is reached [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def progressive_refinement(volume, dims, camera, user_state):
    # Build pyramid by recursively downsampling the volume dataset [G]
    pyramid = [volume]
    current_dims = dims
    while current_dims[0] > 1 or current_dims[1] > 1 or current_dims[2] > 1:
        new_dims = tuple(max(1, d // 2) for d in current_dims)
        pyramid.append(downsample_volume(pyramid[-1], current_dims, new_dims))
        current_dims = new_dims
    num_levels = len(pyramid)

    current_image = [[(0.0, 0.0, 0.0, 1.0)] * camera.width for _ in range(camera.height)]
    sampled_mask = [[False] * camera.width for _ in range(camera.height)]
    resolution_level = 0
    samples_per_pixel = 1
    dt = camera.step_size

    while not user_state.finished:
        if user_state.mode == "forward":
            level_data = pyramid[resolution_level]
            level_dims = pyramid_dims[resolution_level]
            for y in range(camera.height):
                for x in range(camera.width):
                    if not sampled_mask[y][x]:
                        current_image[y][x] = cast_ray(level_data, level_dims, camera.rays[y][x], dt)
                        sampled_mask[y][x] = True
        else:
            step = max(1, camera.width // samples_per_pixel)
            for y in range(0, camera.height, step):
                for x in range(0, camera.width, step):
                    current_image[y][x] = cast_ray(volume, dims, camera.rays[y][x], dt)
                    sampled_mask[y][x] = True
            for y in range(camera.height):
                for x in range(camera.width):
                    if not sampled_mask[y][x]:
                        current_image[y][x] = interpolate_nearest(current_image, sampled_mask, x, y)

        if not user_state.is_interacting:
            if resolution_level < num_levels - 1:
                resolution_level += 1
            else:
                samples_per_pixel *= 2

        user_state.update()

    return current_image

def cast_ray(data, dims, ray_origin, ray_dir, dt):
    T = 1.0
    C = (0.0, 0.0, 0.0)
    t = 0.0
    max_t = 0.0
    for i in range(3):
        if ray_dir[i] > 0:
            max_t = max(max_t, (dims[i] - ray_origin[i]) / ray_dir[i])
        elif ray_dir[i] < 0:
            max_t = max(max_t, -ray_origin[i] / ray_dir[i])
    if max_t <= 0:
        return (0.0, 0.0, 0.0, 1.0)

    while t < max_t:
        pos = [ray_origin[i] + ray_dir[i] * t for i in range(3)]
        if 0 <= pos[0] < dims[0] and 0 <= pos[1] < dims[1] and 0 <= pos[2] < dims[2]:
            color, alpha = sample_volume(data, pos)
            C = tuple(C[i] + (1.0 - T) * alpha * color[i] for i in range(3))
            T = T * (1.0 - alpha)
        t += dt
    return (C[0], C[1], C[2], T)

def sample_volume(data, pos):
    # Standard trilinear interpolation from volume dataset [G]
    # Returns (color, alpha) tuple
    pass

def downsample_volume(data, old_dims, new_dims):
    # Standard box-filter downsampling of volume dataset [G]
    pass

def interpolate_nearest(img, mask, x, y):
    for r in range(1, max(len(img), len(img[0]))):
        for dy in range(-r, r+1):
            for dx in range(-r, r+1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < len(img) and 0 <= nx < len(img[0]) and mask[ny][nx]:
                    return img[ny][nx]
    return img[y][x]
```

**Parameters:**
*   **Pyramid Levels:** Number of resolution levels in the data structure. Not given in the sources.
*   **Initial Sampling Rate:** Typically 1 ray every 4-16 pixels for adaptive-progressive variants [S4, unofficial].
*   **Rocking Cineloop Frames:** 7 highest-resolution frames for kinetic depth effect [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **GPU Intensity:** Highly GPU-intensive; requires a high-end GPU for responsive viewport feedback [S2].
*   **User Interaction:** Frequent interaction defers high-resolution refinement until the user pauses [S4, unofficial].
*   **Degenerate Rays:** Rays with zero direction components require careful boundary calculation to avoid division by zero or infinite traversal [G].

## Subtopics

### Adaptive-Progressive Refinement
A rendering strategy that balances image quality and generation speed by displaying coarse frames at interactive rates and using spare cycles to increase resolution when the user pauses [S4, unofficial]. It supplements this with kinetic depth cues via rocking cineloops (7 frames of oscillatory rotation) [S4, unofficial]. It uses adaptive sampling (1 ray every 4-16 pixels) during interaction and full resolution (1 ray per pixel) when paused [S4, unofficial]. It is chosen when interactive frame rates are critical but depth perception is needed [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of refinement steps and pyramid levels. Initial previews are fast, while final high-resolution images require several seconds on older hardware (e.g., Pixel-Planes 5) [S4, unofficial].
*   **Memory Complexity:** Requires storage for the pyramid data structure in forward viewing, or the screen buffer in backward viewing [S3, unofficial].
*   **Performance:** Rendering time for high-resolution images can be several seconds on older hardware (e.g., Pixel-Planes 5) [S4, unofficial]. Modern implementations require high-end GPUs for responsive feedback [S2].
*   **Strengths:** Enables initial low-fidelity previews that refine interactively and allows users to pause the process to see material changes without restarting [S1, unofficial][S2][S3, unofficial].
*   **Limitations:** High computational cost for final high-resolution images; requires significant GPU resources [S2][S4, unofficial].
*   **When to use:** Interactive volume visualization where user exploration is key [S3, unofficial][S4, unofficial].
*   **When not to use:** Batch rendering where final quality is the only concern and interactivity is not needed [S4, unofficial].

## Background
Progressive refinement was introduced as a practical solution to the rendering time problem in volume visualization [S3, unofficial]. It was notably implemented in systems like VISTAnet on the Pixel-Planes 5 graphics machine [S4, unofficial]. The technique allows users to interact with crude images and progressively refine them, supporting both forward (pyramid-based) and backward (screen-space) approaches [S3, unofficial]. It is often used in medical imaging and radiation therapy planning where rapid assessment of spatial relationships is crucial [S4, unofficial].

## Sources
[S1] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S2] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
[S3] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S4] Interactive Multimodal Volume Visualization for a ..., http://www.cs.unc.edu/techreports/94-040.pdf, fetched 2026-10-29 (unofficial)
