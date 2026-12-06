# Interaction Render Scale Damping

Also called: Dynamic Resolution Damping, Interaction-aware Resolution Scaling, Resolution Reduction for Interaction

## Overview
Interaction Render Scale Damping is an adaptive rendering strategy that temporarily reduces the output resolution during user interaction (such as camera rotation) to maintain interactive frame rates, then restores the full resolution once the interaction ceases [S1, unofficial][S2]. It addresses the high computational cost of volume rendering, where every view direction change requires resampling the entire dataset and re-casting rays, making it significantly slower than surface rendering [S2]. Unlike static resolution reduction, this method dynamically toggles between low and high fidelity based on user activity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Current camera state (active/inactive), user-defined base render scale (`userRenderScale`), and interaction-specific scale factor (`interactionRenderScale`).
*   **Output:** A rendered image at the effective resolution determined by the current state.

**Data Structures:**
*   `interactionRenderScale`: A float multiplier (0–1) applied during interaction. A value of 0 disables scaling [S1, unofficial].
*   `userRenderScale`: The target render scale intended by the user when not interacting [S1, unofficial].
*   `lastMoveTime`: A timestamp recording the last detected camera movement [S1, unofficial].
*   `INTERACTION_HOLD_MS`: A constant delay (typically 200ms) before restoring full resolution after movement stops [S1, unofficial].

**Steps:**
1.  **Detect Interaction:** Monitor camera movement. If movement is detected, set the current state to `INTERACTING`. If no movement is detected for a duration exceeding `INTERACTION_HOLD_MS`, set the state to `SETTLED`.
2.  **Determine Effective Scale:**
    *   If `state == INTERACTING`: `effectiveScale = interactionRenderScale`.
    *   If `state == SETTLED`: `effectiveScale = userRenderScale`.
3.  **Calculate Resolution:** Compute the rendering dimensions based on `effectiveScale` and the target display resolution.
4.  **Render:** Perform volume rendering at the calculated resolution.
5.  **Upscale (Optional):** If the rendered resolution is lower than the display resolution, upscale the result to fill the screen [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Configuration constants
INTERACTION_HOLD_MS = 200
interactionRenderScale = 0.25  # Reduces resolution to 25% during interaction
userRenderScale = 1.0          # Full resolution when settled
lastMoveTime = 0
isInteracting = False

def update_render_scale(camera_moved: bool, current_time_ms: int) -> float:
    """
    Determines the effective render scale based on interaction state.
    Returns the scale factor to apply to the base resolution.
    """
    global lastMoveTime, isInteracting

    if camera_moved:
        lastMoveTime = current_time_ms
        isInteracting = True
        return interactionRenderScale
    else:
        # Check if interaction has ended
        if isInteracting:
            time_since_move = current_time_ms - lastMoveTime
            if time_since_move > INTERACTION_HOLD_MS:
                isInteracting = False
                return userRenderScale
        return userRenderScale if not isInteracting else interactionRenderScale

def render_volume(effective_scale: float, base_width: int, base_height: int):
    """
    Renders the volume at the effective scale.
    """
    # Calculate reduced dimensions
    render_width = int(base_width * effective_scale)
    render_height = int(base_height * effective_scale)
    
    # Perform volume rendering at reduced resolution
    # Note: This involves resampling the volume dataset for the new view
    image = volume_ray_marching(render_width, render_height)
    
    # Upscale to full display resolution if necessary
    if effective_scale < 1.0:
        image = upscale_image(image, base_width, base_height)
        
    return image
```

**Edge Cases and Pitfalls:**
*   **Volume Resampling Cost:** Unlike surface rendering, volume rendering requires resampling the entire dataset for every view change. This makes the transition from low to high resolution computationally expensive if not managed carefully [S2].
*   **Precision:** Ensure that `interactionRenderScale` is handled as a float to avoid integer division errors when calculating dimensions [S1, unofficial].
*   **Boundary Conditions:** If `interactionRenderScale` is 0, rendering may be disabled or result in an empty buffer; handle this case explicitly [S1, unofficial].

## Subtopics

### [Reduced Resolution Ray Casting](10738-reduced-resolution-ray-casting.md)
A technique that reduces the number of rays or image resolution during interaction to enable low-latency feedback, then upscales the result. It is chosen when continuous low-latency navigation is prioritized over image accuracy during movement.

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to the number of pixels rendered. During interaction, time is reduced by a factor of `interactionRenderScale^2` (for 2D resolution reduction) [S1, unofficial].
*   **Memory Complexity:** Memory usage for the rendered image is reduced during interaction, but the volume dataset remains in memory [S2].
*   **Performance:** Significantly improves frame rates during camera rotation by reducing the number of rays cast [S2].
*   **Strengths:** Maintains interactivity during navigation; simple to implement with a hold timer.
*   **Limitations:** Visual quality drops during interaction; may cause noticeable popping when resolution is restored if not smoothed [S2].
*   **When to Use:** Interactive volume visualization where real-time feedback is critical, such as medical imaging or scientific data exploration [S2].
*   **When Not to Use:** Static visualization or when high fidelity is required at all times.

## Background
Interaction Render Scale Damping was introduced as part of interactive volume visualization techniques to address the performance limitations of volume rendering compared to surface rendering [S2]. It is commonly used in applications requiring real-time navigation of large 3D datasets, such as medical imaging and scientific visualization [S2]. The method leverages the fact that users are less sensitive to resolution during rapid camera movement [S1, unofficial].

## Sources
[S1] Show HN: Kiln – WebGPU-native out-of-core volume rendering for multi-GB datasets, https://github.com/MPanknin/kiln-render, fetched 2026-10-26 (unofficial)
[S2] A multivolume visualization method for spatially aligned volumes after 3D/3D image registration, https://doi.org/10.1016/j.irbm.2011.01.040, fetched 2026-10-26
