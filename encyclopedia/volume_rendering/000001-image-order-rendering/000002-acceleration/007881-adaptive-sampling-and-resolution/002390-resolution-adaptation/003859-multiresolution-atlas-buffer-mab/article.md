# Multiresolution Atlas Buffer (MAB)

Also called: VR DVR acceleration wrapper, bracket approach for VR raycasting, gaze-dependent resolution DVR

## Overview
The Multiresolution Atlas Buffer (MAB) is an acceleration wrapper for Direct Volume Rendering (DVR) in Virtual Reality (VR) that reduces ray density adaptively based on peripheral vision and Head-Mounted Display (HMD) lens distortion, then reconstructs the full-resolution image via compositing [S1]. It differs from standard foveated rendering by not requiring high-speed eye-tracking hardware; instead, it leverages the fixed nature of HMD lenses and the non-uniform resolution of the human visual system to create a static, gaze-centered resolution map [S1]. Unlike sibling methods that modify the ray traversal itself (e.g., [Level-of-detail (LOD) methods](1007-level-of-detail-lod-methods.md)) or dynamic volume resolution ([Dynamic Volume Resolution & Alpha Mask Update](2539-dynamic-volume-resolution-alpha-mask-update.md)), MAB operates as a "bracket" around existing raycasters, modifying ray construction and post-traversal compositing [S1].

## How it works
The method consists of two primary steps injected into the rendering pipeline: (1) adaptive ray density reduction during ray construction, and (2) compositing computation after ray traversal to reconstruct the final image [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Current frame buffer dimensions (typically matching HMD resolution, e.g., $2880 \times 1600$) [S1].
    *   Gaze center coordinates in screen space (assumed to be the center of the viewport or a fixed point due to lack of eye-tracking) [S1].
    *   Target refresh rate (e.g., $\ge 90$ Hz, tending toward $120$ Hz or more) [S1].
    *   Current frame timing metrics [S1].
*   **Outputs:**
    *   A full-resolution, consistent framebuffer image submitted to the HMD [S1].
    *   A set of rays with reduced density sent to the underlying raycaster [S1].

### Data Structures
**Multiresolution Atlas Buffer (MAB):**
*   **Layout:** The MAB is a buffer partitioned into multiple regions, where each region corresponds to the entire frame buffer at a specific resolution [S1].
*   **Resolution Levels:** The system supports discrete levels with progressively lower resolutions [S1].
*   **Scaling:** Resolution scaling values between subsequent levels are arbitrary and not necessarily a power of two [S1].
*   **Ordering:** Levels are ordered to minimize the overall framebuffer size [S1].
*   **Discarding:** Black areas (empty regions) in each level are discarded before ray traversal to save computation [S1].

**Mapping Functions:**
A bidirectional mapping between the framebuffer space and MAB space is mandatory [S1].
*   **Forward Mapping:** Assigns every MAB fragment a unique position in the framebuffer and a blending factor [S1].
*   **Inverse Mapping:** Assigns each framebuffer fragment several MAB fragments and blending factors for compositing [S1].

### Numbered Steps
1.  **MAB Construction:**
    *   Define the set of resolution levels with arbitrary scaling ratios between them [S1].
    *   Allocate the MAB structure with regions for each resolution level [S1].
2.  **Ray Construction (Opening Brace):**
    *   For each pixel in the target framebuffer, determine the required resolution level based on the distance to the gaze center [S1].
    *   Compute the ray origin and direction [S1].
    *   The ray density is adaptively reduced in peripheral regions [S1].
    *   Feed the reduced set of rays to the underlying raycaster [S1].
3.  **Ray Traversal:**
    *   The underlying raycaster traverses the volume data for the provided rays and stores results into the corresponding regions of the MAB [S1].
4.  **Compositing (Closing Brace):**
    *   Render a full-screen primitive covering the entire output framebuffer [S1].
    *   For each generated fragment in the framebuffer, compute the mapping to the MAB using two functions [S1].
    *   **Function $f_a$:** Takes the distance to the center of gaze (based on screen-space coordinates) and outputs a set of blending factors for the MAB [S1].
    *   **Function $f_b$:** Takes the screen-space coordinates of the fragment and outputs a set of corresponding coordinates in the MAB [S1].
    *   For each nonzero entry in the blending factor set from $f_a$, perform a lookup into the MAB using the coordinates from $f_b$ to obtain stored color values [S1].
    *   Blend these values together into a single color for display [S1].
5.  **Adaptive Timing Adjustment:**
    *   Evaluate frame timings for the current frame [S1].
    *   Adjust rendering parameters (such as the number of resolution levels or the resolution scaling factors) for the next subsampling stage to maintain a consistent refresh rate [S1].

### Formulas
The exact mathematical formulas for the mapping functions $f_a$ and $f_b$ are not given in the sources [S1]. Conceptually, $f_a(d) \rightarrow \{w_0, w_1, \dots, w_n\}$ maps gaze distance $d$ to blending weights, and $f_b(x, y) \rightarrow \{(x_0, y_0), (x_1, y_1), \dots\}$ maps framebuffer coordinates $(x, y)$ to MAB coordinates [S1]. The final color $C_{final}$ for a framebuffer pixel is computed as $C_{final} = \sum_{i} w_i \cdot C_{MAB}(x_i, y_i)$, where $w_i$ are the blending factors and $C_{MAB}$ are the sampled colors [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants
HMD_WIDTH = 2880
HMD_HEIGHT = 1600
TARGET_FPS = 90.0

# Data Structures
class MABLevel:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.buffer = [[(0.0, 0.0, 0.0, 0.0) for _ in range(width)] for _ in range(height)]

class MAB:
    def __init__(self, levels):
        self.levels = levels  # Ordered to minimize overall framebuffer size

# Mapping Functions
def compute_blending_factors(dist_to_gaze, max_dist, mab):
    """[G] Computes blending weights for each MAB level based on distance to gaze center."""
    weights = []
    for i in range(len(mab.levels)):
        level_scale = mab.levels[i].width / HMD_WIDTH
        # Standard distance-based falloff mapping to resolution weights
        weight = max(0.0, 1.0 - (dist_to_gaze / max_dist) * (1.0 - level_scale))
        weights.append(weight)
    return weights

def map_to_mab_coords(screen_x, screen_y, level_idx, mab):
    """Maps framebuffer coordinates to MAB level coordinates."""
    level = mab.levels[level_idx]
    scale_x = level.width / HMD_WIDTH
    scale_y = level.height / HMD_HEIGHT
    return (screen_x * scale_x, screen_y * scale_y)

def generate_ray(screen_x, screen_y, level_width, level_height):
    """Generates a ray for the given resolution level."""
    nx = screen_x / HMD_WIDTH
    ny = screen_y / HMD_HEIGHT
    lx = nx * level_width
    ly = ny * level_height
    return {"origin": (0.0, 0.0, 0.0), "direction": (nx, ny, 1.0), "level_coords": (lx, ly)}

def traverse_volume(ray):
    """[G] Simulates volume ray traversal returning a color."""
    return (1.0, 1.0, 1.0, 1.0)

def render_frame(gaze_x, gaze_y, frame_time, mab):
    # Step 1: Adaptive Parameter Adjustment
    # [G] Adjust MAB configuration based on frame timing to maintain target refresh rate
    if frame_time > 1.0 / TARGET_FPS:
        pass  # Logic to reduce resolution levels or scaling factors for next frame

    # Step 2: Ray Construction (Opening Brace)
    rays = []
    for y in range(HMD_HEIGHT):
        for x in range(HMD_WIDTH):
            dist = math.sqrt((x - gaze_x)**2 + (y - gaze_y)**2)
            # Select primary level based on distance
            level_idx = max(0, int(dist / (HMD_WIDTH / len(mab.levels))))
            level = mab.levels[level_idx]
            ray = generate_ray(x, y, level.width, level.height)
            rays.append((x, y, ray))

    # Step 3: Ray Traversal
    for x, y, ray in rays:
        color = traverse_volume(ray)
        # Store result in corresponding MAB level region
        lx, ly = ray["level_coords"]
        mab.levels[len(mab.levels)-1].buffer[int(ly)][int(lx)] = color

    # Step 4: Compositing (Closing Brace)
    output_buffer = [[(0.0, 0.0, 0.0, 0.0) for _ in range(HMD_WIDTH)] for _ in range(HMD_HEIGHT)]

    for y in range(HMD_HEIGHT):
        for x in range(HMD_WIDTH):
            dist = math.sqrt((x - gaze_x)**2 + (y - gaze_y)**2)
            factors = compute_blending_factors(dist, HMD_WIDTH, mab)

            final_color = [0.0, 0.0, 0.0, 0.0]
            for i, weight in enumerate(factors):
                if weight > 0.0:
                    mab_x, mab_y = map_to_mab_coords(x, y, i, mab)
                    color = mab.levels[i].buffer[int(mab_y)][int(mab_x)]
                    for c in range(4):
                        final_color[c] += color[c] * weight

            output_buffer[y][x] = tuple(final_color)

    return output_buffer
```

### Parameters
*   **Resolution Scaling:** Arbitrary values between subsequent MAB levels; not necessarily powers of two [S1].
*   **HMD Update Rate:** At least 90 Hz, tending toward 120 Hz or more [S1].
*   **HMD Resolution:** Around $2880 \times 1600$ pixels [S1].

### Edge Cases and Pitfalls
*   **Eye Tracking:** The method does not consider rapid eye movements because HMD lenses are fixed and provide only a slight angle with the highest projected resolution [S1].
*   **Precision:** Not given in the sources.
*   **Boundaries:** Not given in the sources.

## Subtopics

### FAVR (Foveated Adaptive Volume Rendering)
The predecessor method by Waschk and Krüger (2020) that considers human perception and HMD lens distortion but is the conceptual basis for MAB [S1].

### Mip-Maps
A related texture filtering technique. MAB differs by supporting arbitrary, non-power-of-two resolution ratios between levels to minimize noticeable differences [S1].

## Operating characteristics
*   **Time Complexity:** The method reduces the number of primary rays traversed by the raycaster, thereby reducing the computational load of the volume rendering step [S1].
*   **Memory Complexity:** Requires storage for the MAB, which contains multiple resolution levels of the frame buffer [S1]. The levels are ordered to minimize the overall framebuffer size [S1].
*   **Measured Performance:** Designed to make DVR feasible in VR setups by guaranteeing stable high refresh rates (90 Hz+) to avoid cyber-sickness [S1].
*   **Strengths:** Works as a wrapper around existing raycasters with minimal code changes; does not require eye-tracking hardware; adapts to hardware characteristics [S1].
*   **Limitations:** Does not account for rapid eye movements; relies on fixed gaze assumption (typically center) [S1].
*   **When to use:** VR setups with HMDs where DVR is performance-bound by fragment processing and high refresh rates are critical [S1].
*   **When not to use:** Desktop rendering without VR constraints; scenarios requiring dynamic, eye-tracked foveation rather than fixed gaze-centered adaptation [S1].

## Background
The Multiresolution Atlas Buffer (MAB) method was introduced by Jens Krüger and Andre Waschk in the WSCG 2022 Proceedings (CSRN 3201) [S1]. It builds upon the FAVR (Foveated Adaptive Volume Rendering) approach by Waschk and Krüger (2020) and earlier gaze-dependent rendering works [S1]. The method addresses the challenge of rendering high-resolution volume data in VR, where HMD resolutions (e.g., $2880 \times 1600$) and high refresh rates (90-120 Hz) create significant performance bottlenecks for DVR raycasters [S1]. By leveraging the non-uniform resolution of the human visual system and the fixed nature of HMD lenses, MAB reduces ray density in peripheral regions while maintaining visual fidelity in the center [S1].

## Sources
[S1] Embracing Raycasting for Virtual Reality, https://doi.org/10.24132/csrn.3201.16, fetched 2026-10-29
