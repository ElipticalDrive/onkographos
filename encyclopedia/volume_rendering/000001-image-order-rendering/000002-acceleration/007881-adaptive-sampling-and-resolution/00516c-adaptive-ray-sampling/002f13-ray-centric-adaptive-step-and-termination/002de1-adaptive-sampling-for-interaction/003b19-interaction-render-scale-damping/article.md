# Interaction Render Scale Damping

Also called: Dynamic Resolution Damping, Interaction-aware Resolution Scaling, Resolution Reduction for Interaction

## Overview
Interaction Render Scale Damping is an adaptive rendering strategy that temporarily reduces the output resolution during camera interaction to maintain interactive frame rates, then restores the full resolution once the view direction settles [S1, unofficial][S2]. It addresses the high computational cost of volume rendering, where every view direction change requires resampling the entire dataset and re-casting rays, making it significantly slower than surface rendering [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Camera movement state, base display resolution (`baseWidth`, `baseHeight`), `userRenderScale`, and `interactionRenderScale` [S1, unofficial].
*   **Output:** Rendered image at the effective resolution [G].

**Data Structures:**
*   `interactionRenderScale`: Render scale multiplier during interaction (0–1). A value of 0 disables scaling [S1, unofficial].
*   `userRenderScale`: User-intended render scale, temporarily overridden during interaction [S1, unofficial].
*   `INTERACTION_HOLD_MS`: Constant delay before restoring `userRenderScale` after movement stops [S1, unofficial].

**Parameters:**
*   `interactionRenderScale`: 0.25 (reduces resolution to 25% during camera movement) [S1, unofficial].
*   `INTERACTION_HOLD_MS`: 200 (milliseconds) [S1, unofficial].

**Steps and Formulas:**
1. Monitor camera movement. If movement is detected, record the timestamp in `lastMoveTime` and set state to `INTERACTING` [S1, unofficial]. If no movement is detected for a duration exceeding `INTERACTION_HOLD_MS`, set state to `SETTLED` [S1, unofficial].
2. Determine effective scale: if `state == INTERACTING`, `effectiveScale = interactionRenderScale`; if `state == SETTLED`, `effectiveScale = userRenderScale` [S1, unofficial].
3. Calculate rendering dimensions: `renderWidth = max(1, ceil(baseWidth * effectiveScale))`, `renderHeight = max(1, ceil(baseHeight * effectiveScale))` [G].
4. Render the volume at the calculated resolution [G].
5. If `effectiveScale < 1.0`, upscale the rendered image to the base display resolution [S2].

**Edge Cases and Pitfalls:**
*   **Volume Resampling Cost:** Unlike surface rendering, volume rendering requires resampling the entire dataset for every view change, leading to low rendering speed [S2].
*   **Scale Zero:** If `interactionRenderScale` is 0, rendering is disabled; handle this case explicitly [S1, unofficial].
*   **Resolution Boundaries:** Use ceiling division clamped to 1 to ensure at least 1 pixel per dimension [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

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
    if isInteracting and (current_time_ms - lastMoveTime) > INTERACTION_HOLD_MS:
        isInteracting = False
    return interactionRenderScale if isInteracting else userRenderScale

def render_volume(effective_scale: float, base_width: int, base_height: int):
    """
    Renders the volume at the effective scale.
    """
    if effective_scale <= 0:
        return None  # Scaling disabled [S1, unofficial]
    render_width = max(1, math.ceil(base_width * effective_scale))
    render_height = max(1, math.ceil(base_height * effective_scale))
    # Standard volume ray marching at (render_width, render_height) [G]
    image = []  # [G]
    if effective_scale < 1.0:
        # Standard bilinear upsampling to (base_width, base_height) [G]
        image = []  # [G]
    return image
```

## Subtopics

### [Reduced Resolution Ray Casting](10738-reduced-resolution-ray-casting.md)
A technique that reduces the image resolution or number of rays during interaction to enable low-latency feedback, then upscales the result to full size. Chosen when continuous low-latency navigation is prioritized over image accuracy during movement.

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to the number of pixels rendered, scaling with `effectiveScale^2` [G].
*   **Memory Complexity:** Output buffer memory scales with `effectiveScale^2`, while the volume dataset remains resident in memory [S2].
*   **Performance:** Improves frame rates during camera rotation by reducing the number of pixels processed [S2].
*   **Strengths:** Maintains interactivity during navigation; simple to implement with a hold timer [S1, unofficial][S2].
*   **Limitations:** Visual quality drops during interaction; may cause noticeable resolution changes when restored if not smoothed [S2].
*   **When to Use:** Interactive volume visualization where real-time feedback is critical [S2].
*   **When Not to Use:** Static visualization or when high fidelity is required at all times [G].

## Background
Interaction Render Scale Damping was introduced to address the performance limitations of volume rendering compared to surface rendering [S2]. It was proposed as an eclectic method to interactively choose appropriate visual directions by reducing resolution during the interactive process and restoring it when the view direction is settled [S2].

## Sources
[S1] Show HN: Kiln – WebGPU-native out-of-core volume rendering for multi-GB datasets, https://github.com/MPanknin/kiln-render, fetched 2026-10-26 (unofficial)
[S2] A multivolume visualization method for spatially aligned volumes after 3D/3D image registration, https://doi.org/10.1016/j.irbm.2011.01.040, fetched 2026-10-26
