# Dynamic Resolution Adaptation

Also called: ComputeReductionFactor, Frame Rate Maintenance via Resolution Adjustment

## Overview
Dynamic Resolution Adaptation builds on [Resolution Adaptation](3063-resolution-adaptation.md) by modulating the output viewport resolution based on per-frame timing metrics to maintain a target frame rate during interactive exploration [G]. It sets itself apart from static resolution schemes by continuously adjusting the rendering budget rather than using fixed blending factors [G].

## How it works
**Inputs and Outputs:**
The exact input and output signatures are not given in the sources [S1, unofficial][S2].

**Data Structures:**
The method operates on scalar floating-point values representing time budgets and reduction factors [G].

**Steps:**
1. Evaluate the current frame's rendering time against the allocated time budget [G].
2. Compute a new reduction factor to adjust the viewport resolution for the next frame [G].
3. Clamp the reduction factor to a valid range to prevent invalid rendering states [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_reduction_factor(current_reduction_factor: float, time_to_draw: float, allocated_time: float) -> float:
    # Guard against invalid initial state [G]
    if not (0.0 < current_reduction_factor <= 1.0):
        raise ValueError("ReductionFactor must be in range (0.0, 1.0]")
    if time_to_draw < 0.0:
        raise ValueError("TimeToDraw must be >= 0.0")
    if allocated_time <= 0.0:
        return current_reduction_factor [G]
    if time_to_draw == 0.0:
        return current_reduction_factor [G]
    # Exact adjustment formula not provided in the sources [S1, unofficial][S2].
    # A standard proportional control scales the factor by the inverse time ratio.
    new_factor = current_reduction_factor * (allocated_time / time_to_draw)
    # Clamp to valid range [G]
    return max(0.001, min(1.0, new_factor))
```

**Parameters:**
The specific parameter names and typical values are not given in the sources [S1, unofficial][S2].

**Edge Cases and Pitfalls:**
Division by zero must be guarded against if the time budget is zero [G]. The reduction factor must remain strictly positive to avoid degenerate rendering states [G].

## Subtopics

### [Dynamic Frame Rate Adaptation](8221-dynamic-frame-rate-adaptation.md)
Dynamic Frame Rate Adaptation is a runtime adjustment system that tracks rendering performance and adjusts the distribution of resolution levels on the fly to maintain a consistently high update rate above a set threshold. It solves the problem of performance instability in volume rendering, where small parametric changes can cause frame rate dips leading to cybersickness. It sets itself apart from static resolution schemes by continuously shifting the anchor points between resolution levels based on the gradient of recent frame times, rather than using fixed blending factors. See [Dynamic Frame Rate Adaptation](8221-dynamic-frame-rate-adaptation.md).

### [Time-critical level-of-detail selection](9455-time-critical-level-of-detail-selection.md)
Time-critical level-of-detail selection is an adaptive rendering technique that dynamically adjusts the visual fidelity of a volume rendering to maintain a target frame rate. It solves the problem of unpredictable rendering times in complex scenes by predicting the cost of the next frame and selecting an appropriate level-of-detail beforehand. Unlike static LOD schemes, this method is driven by real-time performance statistics, allowing it to react to scene complexity changes or hardware load variations. It differs from [Dynamic Resolution Adaptation](2683-dynamic-resolution-adaptation.md) by adjusting the geometric or shader complexity of the volume representation rather than the pixel resolution of the output viewport [G]. See [Time-critical level-of-detail selection](9455-time-critical-level-of-detail-selection.md).

### [Foveated Rendering](11952-foveated-rendering.md)
Foveated rendering reduces computational load by rendering the central region of the viewport at high resolution and the periphery at lower resolution, leveraging the human visual system's decreasing acuity with eccentricity [G]. It spatially varies resolution or primitive filtering based on gaze position to maintain target frame rates without sacrificing perceived quality in the foveal region [G]. See [Foveated Rendering](11952-foveated-rendering.md).

### [Render State Machine](12246-render-state-machine.md)
The Render State Machine is a threaded state machine that manages rendering resolution and interruption based on camera movement and user actions to maintain a target frames per second (FPS). It builds on [Dynamic Resolution Adaptation](2683-dynamic-resolution-adaptation.md) by explicitly using a Python trace function to raise an `IOChangeException` that discards incomplete frames during state transitions, ensuring the viewer never sees a partially rendered low-resolution image during a high-priority update. It differs from [Dynamic Frame Rate Adaptation](8221-dynamic-frame-rate-adaptation.md) and [Time-critical level-of-detail selection](9455-time-critical-level-of-detail-selection.md) by operating at the render loop interruption level rather than adjusting frame budgets or LOD levels. See [Render State Machine](12246-render-state-machine.md).

### Adaptive Quality
Adaptive Quality is a quality reduction mechanism that relies on measuring the current rendering time and adjusting quality (number of casted rays, sampling distances, etc.) for the next rendering request to achieve a requested frame rate [S2]. It works well for CPUs because computation time is predictable [S2].

### Frame Rate Targeting via Resolution Adjustment
Frame Rate Targeting via Resolution Adjustment is a quality setting that ensures a given frame per second (FPS) is enforced in the views during interaction [S2]. The higher the FPS, the lower the resolution of the volume rendering [S2].

## Operating characteristics
**Time and Memory Complexity:**
The computational complexity of the adaptation logic is not given in the sources [S1, unofficial][S2].

**Measured Performance:**
Measured performance metrics are not given in the sources [S1, unofficial][S2].

**Strengths and Limitations:**
The method maintains consistent frame rates during interactive exploration [S2]. It is less effective on GPU-based renderers where fixed quality may provide better stability [S2].

**When to Use:**
Use the method when maintaining a target frame rate during interactive exploration is critical, especially on CPU-based renderers [S2]. Avoid the method on GPU-based renderers if fixed quality provides better stability [S2].

## Background
The concept is implemented as a feature in 3D Slicer, where it is exposed as "Adaptive" quality and "Interactive speed" settings [S2]. The specific implementation details in other visualization toolkits are not provided in the sources [S1, unofficial][S2].

## Sources
[S1] bozorgi/VTKMultiVolumeRayCaster, https://github.com/bozorgi/VTKMultiVolumeRayCaster, fetched 2026-10-26 (unofficial)
[S2] Volume rendering — 3D Slicer documentation, https://slicer.readthedocs.io/en/5.0/user_guide/modules/volumerendering.html, fetched 2026-10-27
