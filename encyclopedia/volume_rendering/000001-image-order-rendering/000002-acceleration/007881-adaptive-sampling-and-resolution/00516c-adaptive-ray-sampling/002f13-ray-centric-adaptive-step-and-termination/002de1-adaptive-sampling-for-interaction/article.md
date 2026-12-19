# Adaptive Sampling for Interaction

Also called: Adaptive Quality for Volume Rendering, Adaptive Sampling for Interactive Volume Rendering, Dynamic Sampling Rate, Interaction-aware Adaptive Sampling, Two-rate Interaction Sampling

## Overview
Adaptive Sampling for Interaction is a rendering strategy that maintains interactive frame rates during camera manipulation by dynamically lowering the sampling rate (increasing step size), then restoring high-quality resolution after the user interaction ceases [S1, unofficial][S2]. It addresses the high computational cost of volume rendering, where frame updates at high sampling rates can take nearly two seconds on older hardware like the Octane2 or nearly one second on the GeForce3 [S2][S3][S4, unofficial]. Unlike static adaptive methods that optimize for local geometric complexity, this method optimizes for temporal interactivity, accepting coarser visual feedback during motion to preserve user control [S2][S3][S4, unofficial].

## How it works
The method builds on the parent family's core mechanism of modifying the ray marching loop defined in [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) [G].

### Inputs and Outputs
*   **Input:** Scalar field volume $V$, camera pose $C$, interaction state $I$ (active/inactive), high-quality sampling rate $S_{high}$ (typically 6–10 samples per voxel) [S2][S3][S4, unofficial].
*   **Output:** Rendered image with adaptive step size $\Delta t_{curr}$ [G].

### Data Structures
*   **Step Size Bounds:** $\Delta t_{min}$ (corresponding to $S_{high}$) and $\Delta t_{max}$ (coarsest allowed) [S1, unofficial].
*   **Interaction State:** Event-based quality change flag or framerate monitor [S1, unofficial].
*   **Settled Delay:** Counter tracking time since last interaction ended, triggering a final pass [S1, unofficial].

### Algorithm Steps
1.  **Detect Interaction:** Monitor camera velocity or framerate; if movement exceeds a threshold or framerate drops, trigger a coarse quality mode [S1, unofficial][S2].
2.  **Adjust Sampling Rate:** In coarse mode, increase $\Delta t_{curr}$ (or `relative_step_size`) to reduce samples per frame [S1, unofficial]. When interaction stops and the settled delay expires, set $\Delta t_{curr} = \Delta t_{min}$ for a final high-quality pass [S1, unofficial].
3.  **Ray Marching:** For each pixel, cast ray $R(t) = O + tD$ [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) [G]. Sample scalar field $s$ at current position using $\Delta t_{curr}$ [G]. Compute opacity $\alpha$ and color $c$ using transfer function $T(s, \Delta t_{curr})$ [G]. Composite using front-to-back accumulation:
    $$ C_{new} = C_{old} + (1 - A_{old}) c $$
    $$ A_{new} = A_{old} + (1 - A_{old}) \alpha $$
    Terminate if $A \ge 1 - \epsilon$ or ray exits volume [G].
4.  **Post-Interaction Pass:** Once interaction stops and the settled timer expires, perform a final high-quality pass with $\Delta t_{curr} = \Delta t_{min}$ to restore detail [S1, unofficial][S2].

### Parameters
*   **High Sampling Rate:** 6 to 10 samples per voxel [S2][S3][S4, unofficial].
*   **Min Step Size:** In implementations like Vispy, `relative_step_size` must be clamped to $\ge 0.1$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Brightness Fluctuations:** Changing step size causes brightness artifacts (de-attenuation) during rotation, especially with attenuated MIPs, which resolve after the high-quality pass [S1, unofficial].
*   **Coarse Visuals:** During interaction, surfaces appear coarser, but size and location remain readily apparent for effective feedback [S2][S3][S4, unofficial].
*   **Implementation Constraints:** Some libraries (e.g., Vispy's `VolumeVisual`) raise errors if `relative_step_size` is set below 0.1, requiring clamping [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_adaptive_interaction(volume, camera, params):
    # Compute ray-volume intersection bounds
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        if camera.direction[i] == 0.0:
            if camera.origin[i] < volume.bounds.min[i] or camera.origin[i] > volume.bounds.max[i]:
                return [0.0, 0.0, 0.0]
        else:
            t1 = (volume.bounds.min[i] - camera.origin[i]) / camera.direction[i]
            t2 = (volume.bounds.max[i] - camera.origin[i]) / camera.direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    t_min = max(0.0, t_min)
    if t_min >= t_max:
        return [0.0, 0.0, 0.0]

    t = t_min
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    is_interacting = False
    settled_time = 0.0
    dt_current = params['dt_min']

    # Interaction detection & step size adjustment
    if camera.velocity > params['velocity_threshold']:
        is_interacting = True
        settled_time = 0.0
    elif is_interacting:
        settled_time += params['frame_duration']
        if settled_time >= params['settle_threshold']:
            is_interacting = False

    if is_interacting:
        dt_current = params['dt_max']
    else:
        # Linear interpolation for settle ramp [G]
        progress = min(1.0, settled_time / params['settle_threshold'])
        dt_current = params['dt_max'] * (1.0 - progress) + params['dt_min'] * progress

    # Clamp to library constraints (e.g., Vispy requires >= 0.1)
    dt_current = max(dt_current, 0.1)

    # Ray marching loop
    while t < t_max and accumulated_opacity < 1.0 - params['epsilon']:
        # Ensure step does not overshoot volume exit
        dt_current = min(dt_current, t_max - t)
        pos = [camera.origin[i] + t * camera.direction[i] for i in range(3)]
        s = volume.sample(pos)

        # Transfer function must depend on dt_current for brightness consistency [Parent]
        alpha, color_contrib = volume.transfer_function(s, dt_current)

        # Front-to-back compositing
        weight = (1.0 - accumulated_opacity) * alpha
        accumulated_color = [accumulated_color[i] + weight * color_contrib[i] for i in range(3)]
        accumulated_opacity += weight

        t += dt_current

    return accumulated_color
```

## Subtopics

### [Interaction Render Scale Damping](8891-interaction-render-scale-damping.md)
Interaction Render Scale Damping is an adaptive rendering strategy that temporarily reduces the output resolution during camera interaction to maintain interactive frame rates, then restores the full resolution once the view direction settles. It addresses the high computational cost of volume rendering, where every view direction change requires resampling the entire dataset and re-casting rays, making it significantly slower than surface rendering.

### Interaction Quality Ramp
Interaction Quality Ramp is a technique to smoothly restore rendering quality after user interaction by ramping step and render scales over multiple painted frames instead of instantly, preventing visual popping [S5, unofficial]. On gesture start, it immediately sets step scale to `INTERACTION_STEP_SCALE` and render scale to `INTERACTION_RENDER_SCALE` [S5, unofficial]. On gesture end (idle), it initiates a settle ramp: the first level sets step scale to 0.7 and render scale to 1 [S5, unofficial]. Each painted frame advances the ramp exactly one level until full quality (scale 1) is reached [S5, unofficial]. If a new gesture starts mid-ramp, it immediately re-enters interaction quality, interrupting the restore sequence [S5, unofficial]. Fly mode uses full resolution render scale but coarser step scale (0.7) [S5, unofficial]. On idle, it settles to full quality without changing render scale [S5, unofficial]. Marker drag triggers interaction quality on active edge (true→false), coarsening volume; release falls back to fly tier if fly is live, otherwise follows settle ramp [S5, unofficial]. It differs from node worker collapse by using a frame-by-frame ramp instead of an instant pop, ensuring one painted frame per quality level [S5, unofficial].

## Operating characteristics
*   **Performance:** During interaction, frame rates can reach 60 fps, compared to 17-30 fps without adaptive quality for attenuated MIPs [S1, unofficial]. High-quality passes can take 2-3 seconds [S1, unofficial].
*   **Visual Quality:** Surfaces appear coarser during interaction, but size and location remain readily apparent, providing effective feedback for guiding user exploration [S2][S3][S4, unofficial].
*   **Hardware Dependency:** Performance gains are critical on slower hardware (e.g., Octane2, GeForce3) where high sampling rates take nearly 1-2 seconds per frame [S2][S3][S4, unofficial].
*   **Limitations:** Brightness fluctuations may occur during rotation due to step size changes, particularly with attenuated MIPs [S1, unofficial].
*   **When to use:** Interactive transfer function exploration or camera manipulation on large volumes where immediate feedback is prioritized over pixel-perfect accuracy [S2][S3][S4, unofficial].

## Background
The concept of lowering sampling rates during interaction to maintain performance was introduced in the context of interactive volume rendering using multi-dimensional transfer functions [S2][S3][S4, unofficial]. The original work noted that high sampling rates (6-10 samples per voxel) were necessary for smooth boundaries but too slow for interaction on hardware of the time (Octane2, GeForce3) [S2][S3][S4, unofficial]. Modern implementations, such as those in Napari and Vispy, have adapted this principle to provide smooth panning and zooming for large volumes, followed by a high-quality pass upon pausing [S1, unofficial]. The Interaction Quality Ramp variant was developed to address visual popping during the transition back to high quality [S5, unofficial].

## Sources
[S1] Adaptive quality for volume rendering, https://github.com/napari/napari/pull/6930, fetched 2026-10-26 (unofficial)
[S2] PDF Interactive Volume Rendering Using Multi-Dimensional Transfer Functions ..., https://publications.sci.utah.edu/publications/jmk01/simian-paper.pdf, fetched 2026-10-27
[S3] PDF Interactive Volume Rendering Using Multi-Dimensional Transfer Functions ..., https://collections.lib.utah.edu/dl_files/d4/e4/d4e47bfc09e54eee9f532e4f22b17e9214f4c755.pdf, fetched 2026-10-27
[S4] https://www.researchgate.net/publication/2399866_Interactive_Volume_Rendering_Using_Multi-Dimensional_Transfer_Functions_and_Direct_Manipulation_Widgets, fetched 2026-11-01 (unofficial)
[S5] rusaitis/webpic, https://github.com/rusaitis/webpic, fetched 2026-10-27 (unofficial)
