# Layer Separation Heuristic

Also called: Feature Peeling

## Overview
Layer Separation Heuristic is a heuristic method to separate volume layers for multi-frame rate rendering by identifying main visual effects along a ray [S1]. It solves the problem of determining where to split raycasting from image warping to preserve depth cues [S1]. It sets itself apart from simple depth-based splitting by evaluating opacity and color impact metrics along the ray, rather than relying on fixed depth intervals [S1].

## How it works
The method operates on a per-ray basis within Multi-layer Volume Ray Casting [S1]. It identifies a single depth value that represents the most visually significant part of the ray's interaction with the volume [S1]. This depth separates the ray into a raycasting segment (from camera to split point) and a warping segment (from split point to exit) [S1].

**Inputs and Outputs:**
*   **Input:** A viewing ray traversing a volumetric dataset sampled at discrete steps [S1].
*   **Output:** A split depth $z_{split}$ along the ray where the layer separation occurs [S1].

**Data Structures:**
The method evaluates discrete sample points along the ray [S1]. For each sample point $i$ at depth $z_i$:
*   $o_i$: The classified opacity of the voxel at sample $i$ [S1].
*   $T_i$: The remaining opacity (transmittance) from sample $i$ to the ray exit [G].

**Steps:**
1.  **Sample the Ray:** Traverse the ray from the camera to the exit depth, computing the classified opacity $o_i$ at each step [S1].
2.  **Calculate Metrics:** For each sample point $i$, compute one of two metrics to locate the main effect [S1]:
    *   **Maximum Opacity:** Find the index $i$ where $o_i$ is maximal [S1].
    *   **Maximum Color Impact:** Find the index $i$ where the impact on the final color is maximal, calculated as $I_i = o_i \cdot T_i$, where $T_i$ is the remaining opacity along the ray segment [S1].
3.  **Determine Split Point:** Set $z_{split} = z_{i_{max}}$ for the chosen metric [S1]. The Maximum Color Impact method is preferred as it accounts for light attenuation [S1].
4.  **Handle Continuous Peaks:** If the maximum spans several consecutive sample points, select the median of these sample points [S1].
5.  **Assign Layer:** Use $z_{split}$ to define the boundary between the raycasting segment and the subsequent warping segments [S1].

**Parameters:**
*   **Criterion:** Selection between "Maximum Opacity" and "Maximum Color Impact" [S1]. Recommended: Maximum Color Impact [S1].
*   **Number of Layers:** Fixed in advance, with memory allocated beforehand [S1].

**Edge Cases and Pitfalls:**
*   **Fixed Layer Count:** Memory for layers must be allocated in advance [S1]. If the heuristic is overly sensitive, it wastes layers on features close to the camera, leaving distant features underrepresented [S1].
*   **Insufficient Layers:** An insufficient number of layers causes visual quality to suffer [S1].
*   **Opaque vs. Transparent:** The heuristic is most critical for transparent transfer functions (e.g., MANIX dataset) [S1]. For opaque transfer functions revealing bones (e.g., VIX dataset), the quality difference compared to simpler methods is less significant [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def find_split_point(ray_samples):
    """
    ray_samples: list of dicts with keys 'z', 'opacity', 'remaining_opacity'
    Returns: split_depth (float)
    """
    max_impact = -1.0
    peak_samples = []

    for sample in ray_samples:
        o = sample['opacity']
        t = sample['remaining_opacity']
        impact = o * t
        if impact > max_impact:
            max_impact = impact
            peak_samples = [sample]
        elif impact == max_impact:
            peak_samples.append(sample)

    # Select the median of these sample points [S1]
    consecutive = []
    for i, s in enumerate(peak_samples):
        if i == 0 or i == len(consecutive):
            consecutive.append(s)
        else:
            break

    if not consecutive:
        return ray_samples[-1]['z']

    n = len(consecutive)
    if n % 2 == 1:
        return consecutive[n // 2]['z']
    else:
        return (consecutive[n // 2 - 1]['z'] + consecutive[n // 2]['z']) / 2.0
```

## Subtopics

### [Layered Image Warping](11344-layered-image-warping.md)
Represents inner structure as multiple partial images to preserve depth cues and handle view-dependent lighting, grouping volume elements by distance and opacity. It sets itself apart from sibling methods that use uniform or heuristic-based splitting by focusing on the warping mechanism itself.

### [Distribution by Depth Layer](11346-distribution-by-depth-layer.md)
Assigns high-quality raycasting to the first $n$ depth layers and multi-frame rate image warping to the rest, exploiting depth proximity for quality allocation. It sets itself apart from sibling methods by using depth proximity as the primary heuristic for quality allocation, whereas Layered Image Warping focuses on the warping mechanism.

### [Ray-Profile Peeling](16494-ray-profile-peeling.md)
Segments volumetric data by analyzing scalar value transitions along viewing rays rather than accumulated opacity, enabling interactive exploration without manual transfer functions. It sets itself apart from opacity peeling by identifying feature boundaries (valleys in the ray profile) to split rays at possible feature transition points.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Layer buffers must be pre-allocated in advance [S1].
*   **Performance:** The primary gain comes from preserving depth cues by splitting raycasting from image warping [S1].
*   **Strengths:** Preserves depth cues better than single-layer warping [S1]. Outperforms single surface approaches for transparent transfer functions [S1]. Allows early transfer of completed layers to reduce latency [S1].
*   **Limitations:** Visual quality suffers if layers are not distributed well inside the volume, due to an insufficient number of layers or an overly sensitive heuristic [S1].
*   **When to Use:** Transparent volumes where depth cues are critical [S1].
*   **When Not to Use:** Opaque volumes revealing bones where quality differences are negligible [S1].

## Background
The method was introduced in the context of Multi-Frame Rate Volume Rendering by Hauswiesner, Kalkofen, and Schmalstieg [S1]. It addresses the limitations of simple depth-based splitting, which frequently fails to capture the main effect of light attenuation occurring in the middle of a ray interval [S1]. The approach was evaluated on datasets such as MANIX (head CT, transparent) and VIX (foot, opaque) [S1].

## Sources
[S1] Multi-Frame Rate Volume Rendering, https://doi.org/10.2312/egpgv.egpgv10.019-026, fetched 2026-10-29
