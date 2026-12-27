# Foveated Rendering

Also called: Foveated Volume Rendering

## Overview
Foveated rendering reduces computational load by rendering the central region of the viewport at high resolution and the periphery at lower resolution, leveraging gaze position to adapt resolution or primitive filtering [G]. While correct foveation should account for human visual system limitations [S3], implementations often use simplified models such as a linear eccentricity-to-frequency relationship for proof-of-concept demonstrations [S3]. It spatially varies resolution or primitive filtering based on gaze position to maintain target frame rates without sacrificing perceived quality in the foveal region [G].

## How it works
The method adapts rendering resolution or primitive filtering based on the distance from the foveal center (gaze point) [G]. Two primary implementations exist: image-order compositing for rasterized or splat-based scenes and frequency-based primitive culling for volume rendering [G].

### Inputs and Outputs
- **Inputs**: Viewport dimensions $(W, H)$, foveal center coordinates $(x_f, y_f)$, foveal radius $R_f$ (high-res zone), transition width $W_t$, and primitive data (Gaussian splats [S1] or Gabor fields [S3]).
- **Outputs**: Final composited image.

### Data Structures
- **Blending Weights**: A 2D array mapping pixel coordinates to a weight $w \in [0, 1]$ for gradual adjustment in a transition band [S1].
- **Frequency Thresholds**: A per-pixel threshold $\tau(x,y)$ derived from eccentricity for Gabor fields [S3].

### Steps

1. **Determine Eccentricity**: For each pixel $(x,y)$, calculate distance to foveal center:
   $$ d(x,y) = \sqrt{(x - x_f)^2 + (y - y_f)^2} $$
   [S1, S3]

2. **Compute Blending/Frequency Threshold**:
   - **Image-order [S1]**: Define a transition band around $R_f$. The weight $w(x,y)$ is linearly interpolated between 1 and 0 across the band [G].
   - **Frequency-based [S3]**: Assume a linear relationship between eccentricity and frequency threshold. Discard primitives with frequency content above the threshold for the pixel's eccentricity [S3].

3. **Render High-Resolution Region**:
   - Use a tight projection frustum for the high-resolution center region to maximize culling efficiency [S1].
   - For Gabor fields, discard all levels containing Gabor primitives with frequencies above the threshold for each pixel [S3].

4. **Render Low-Resolution Region**:
   - Render the periphery at a lower resolution (e.g., half resolution) [S1].
   - For Gabor fields, apply stochastic smoothing by randomly perturbing the per-pixel frequency threshold around transitions between levels to mitigate discontinuities [S3].

5. **Upscale and Composite**:
   - Upscale the low-resolution peripheral image to match the high-resolution center dimensions [S1].
   - Blend the high-resolution and upscaled low-resolution images using the computed weights $w(x,y)$ [S1].
   - Implementation may use NVIDIA Performance Primitives (NPP) and custom CUDA kernels for compositing [S1].

### Parameters
- **Foveal Radius ($R_f$)**: Implementation-dependent [G].
- **Transition Width ($W_t$)**: Implementation-dependent [G].
- **Low-Res Factor**: Typically 2x reduction (half resolution) [S1].

### Edge Cases and Pitfalls
- **Discontinuities**: Abrupt changes in resolution or primitive inclusion cause visible artifacts. A transition band with gradual blending weights is required [S1].
- **Discrete Levels**: In frequency-based foveation, discrete LOD levels mean the strategy does not provide truly continuous foveation [S3].
- **Performance**: Frequency-based checks and branching may be slightly slower than pure level masking, depending on asset and frequency distributions [S3].
- **Hardware Limits**: Holographic variants have not been found to run at high video rates on current GPUs [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def foveated_render_image_order(foveal_center, foveal_radius, transition_width, high_res_image, low_res_image):
    """
    Composite high-res center and low-res periphery using blending weights.
    """
    H, W = high_res_image.shape[:2]
    blend_weights = [[0.0] * W for _ in range(H)]
    fx, fy = foveal_center

    for y in range(H):
        for x in range(W):
            dist = math.sqrt((x - fx)**2 + (y - fy)**2)
            if dist <= foveal_radius:
                blend_weights[y][x] = 1.0
            elif dist < foveal_radius + transition_width:
                blend_weights[y][x] = 1.0 - (dist - foveal_radius) / transition_width
            else:
                blend_weights[y][x] = 0.0

    # Standard bilinear upscale [G]
    upscaled_low_res = bilinear_upscale(low_res_image, W, H)

    # Composite using blending weights [S1]
    final_image = [[0.0] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            w = blend_weights[y][x]
            final_image[y][x] = w * high_res_image[y][x] + (1.0 - w) * upscaled_low_res[y][x]
    return final_image

def bilinear_upscale(img, target_w, target_h):
    """Nearest-neighbor/bilinear upscale for demonstration [G]."""
    h, w = img.shape[:2]
    scale_x = w / target_w
    scale_y = h / target_h
    out = [[0.0] * target_w for _ in range(target_h)]
    for ty in range(target_h):
        for tx in range(target_w):
            src_y = ty * scale_y
            src_x = tx * scale_x
            y0, y1 = int(src_y), min(int(src_y) + 1, h - 1)
            x0, x1 = int(src_x), min(int(src_x) + 1, w - 1)
            dy, dx = src_y - y0, src_x - x0
            out[ty][tx] = (1-dy)*(1-dx)*img[y0][x0] + dy*(1-dx)*img[y1][x0] + (1-dy)*dx*img[y0][x1] + dy*dx*img[y1][x1]
    return out

def foveated_render_gabor_fields(foveal_center, primitives, viewport_size):
    """
    Filter Gabor primitives based on eccentricity-dependent frequency thresholds.
    Assumes primitive objects have .frequency and .center fields [G].
    """
    H, W = viewport_size
    rendered_primitives = []
    max_frequency = 10.0

    for prim in primitives:
        freq = abs(prim.frequency)
        cx, cy = prim.center
        dist = math.sqrt((cx - foveal_center[0])**2 + (cy - foveal_center[1])**2)

        # Linear relationship between eccentricity and frequency threshold [S3]
        threshold = max_frequency - dist

        # Discard primitives with frequencies above the threshold [S3]
        if freq > threshold:
            continue

        # Prevent integration if frequency falls below threshold to improve continuity [S3]
        if freq < threshold:
            continue

        # Stochastic smoothing around transitions [S3]
        perturbed_threshold = threshold + random.uniform(-0.5, 0.5)
        if freq > perturbed_threshold:
            continue

        rendered_primitives.append(prim)

    return rendered_primitives
```

## Subtopics

### Foveated Hologram Resolution Reduction
A method to increase performance in eye-tracked displays by reducing the resolution of the hologram outside the tracked fovea position [S2]. It includes all object points but decreases the sub-hologram width $w$ outside the fovea, cutting high frequencies, rather than reducing the density of object points $o_i$ as in Hong et al. [2016] [S2]. This approach keeps all object points to reduce temporal aliasing but has not been found to run at high video rates on current GPUs [S2].

### Frequency-based Foveated Rendering
An implementation of foveated rendering assuming a linear relationship between eccentricity and frequency threshold for discarding primitives [S3]. It discards all levels containing Gabor primitives with frequencies above the threshold for each pixel, masking entire hierarchy levels to reduce BVH traversal cost [S3]. It checks each remaining primitive's frequency content for the given ray direction and prevents integration if frequency falls below the threshold to improve continuity [S3]. Levels are discrete, so this strategy does not provide truly continuous foveation, and checks/additional code branching make it slightly slower than pure level masking depending on asset and frequency distributions [S3].

## Operating characteristics
- **Time Complexity**: Depends on the implementation. Image-order blending scales linearly with pixel count [G]. Frequency-based culling reduces the number of primitives processed, potentially lowering traversal cost, but adds per-primitive frequency checks [S3].
- **Memory Complexity**: Requires storage for blending weights or frequency thresholds [S1, S3].
- **Performance**: Image-order foveation achieved high frame rates on Meta Quest 3 with RTX 4090 [S1]. Holographic variants are currently too slow for high video rates [S2]. Frequency-based foveation is slightly slower than pure level masking due to branching [S3].
- **Strengths**: Maximizes culling efficiency with tight frustums [S1]; maintains user experience by preserving high-res center [S1].
- **Limitations**: Discrete LOD levels prevent truly continuous foveation in Gabor fields [S3]; hardware limitations for holographic variants [S2]; potential for noticeable discontinuities if transition bands are not properly implemented [S1].

## Background
Foveated rendering reduces resolution outside the fovea to save computation [G]. The concept was explored for holograms by Guenter et al. [2012] and Hong et al. [2016] [S2]. Modern implementations adapt it for Gaussian splatting [S1] and Gabor field volume rendering [S3].

## Sources
[S1] Fast and Robust 3D Gaussian Splatting for Virtual Reality, https://doi.org/10.1145/3681756.3697947, fetched 2026-10-30
[S2] Holographic near-eye displays for virtual and augmented reality, https://doi.org/10.1145/3072959.3073624, fetched 2026-10-30
[S3] Gabor Fields: Orientation-Selective Level-of-Detail for Volume Rendering, https://arxiv.org/abs/2602.05081, fetched 2026-10-27
