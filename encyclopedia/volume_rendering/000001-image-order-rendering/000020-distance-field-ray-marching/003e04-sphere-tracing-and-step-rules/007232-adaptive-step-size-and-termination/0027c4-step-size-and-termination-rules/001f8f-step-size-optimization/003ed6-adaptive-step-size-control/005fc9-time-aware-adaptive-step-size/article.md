# Time-Aware Adaptive Step Size

Also called: Ray Step Size Steering, Ray step size adaptation, Use Case 1

## Overview
Time-Aware Adaptive Step Size is a technique for controlling rendering frame rate by dynamically adjusting the ray step size based on a predicted rendering time [S1, unofficial]. It solves the problem of maintaining a target frame rate during interactive exploration, particularly when scene complexity changes due to camera movement or transfer function adjustments [S1, unofficial]. It builds on [Adaptive Step Size Control](9843-adaptive-step-size-control.md) and sets itself apart from reactive methods like OLP and PID controllers by predicting rendering time proactively before rendering each frame, thereby avoiding the one-frame lag inherent in reactive approaches [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera path, transfer function $\kappa$, total duration $T$, target rendering time $t_{target}$, reference step size $\delta_{ref}$, time prediction model $ENTIRE$, and the volume dataset [S1, unofficial].
*   **Outputs:** Adapted step size $\delta_{adapt}$ for each frame, which is passed to the renderer [S1, unofficial].

**Data Structures:**
*   Exact memory layouts, fields, sizes, and bit packing are not given in the sources. Conceptually, the method relies on a callable time prediction model and a callable inverse impact function.

**Numbered Steps:**
1.  Start a timer for the total duration $T$ [S1, unofficial].
2.  While the current timer value is less than $T$:
    a.  Get the current camera pose from the path at the current timer value [S1, unofficial].
    b.  Get the current transfer function $\kappa$ at the current timer value [S1, unofficial].
    c.  Predict the rendering time $t_{pred}$ using the $ENTIRE$ model with the volume, current pose, and current transfer function [S1, unofficial].
    d.  Calculate the adapted step size $\delta_{adapt}$ using the formula:
        $$ \delta_{adapt} = \delta_{ref} G^{-1}\left(\frac{t_{target}}{t_{pred}}\right) $$
        [S1, unofficial]
    e.  Render the volume using the adapted step size $\delta_{adapt}$ [S1, unofficial].

**Formulas:**
*   $\delta_{adapt} = \delta_{ref} G^{-1}\left(\frac{t_{target}}{t_{pred}}\right)$: Computes the new step size by scaling the reference step size by the inverse impact function evaluated at the ratio of target to predicted time [S1, unofficial].

**Parameters:**
*   $\delta_{ref}$: Reference ray step size used for normalization and as the starting point for adaptation [S1, unofficial].
*   $t_{pred}$: The predicted rendering time for the current frame, obtained from the $ENTIRE$ model [S1, unofficial].
*   $t_{target}$: The target rendering time for the frame (e.g., 25 ms for 40 FPS) [S1, unofficial].
*   $G(\cdot)$: Function modeling the relative impact of ray step size on rendering time, determined experimentally by sampling rendering times of different volumes/poses and normalizing with respect to $\delta_{ref}$ [S1, unofficial].
*   $G^{-1}(\cdot)$: The inverse of $G$, used to calculate the required step size adjustment [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Dramatic Time Changes:** OLP and PID controllers struggle with dramatic rendering time changes induced by transfer function adjustments, whereas ENTIRE maintains stable predictions [S1, unofficial].
*   **Manual Tuning:** PID controllers require careful manual tuning of proportional, integral, and derivative settings, which differ across volumes, renderers, and hardware [S1, unofficial]. Time-Aware Adaptive Step Size avoids this by using a learned model [S1, unofficial].
*   **Reactive Lag:** Reactive methods (OLP, PID) suffer from a one-frame lag because they adjust based on past frames [S1, unofficial]. Time-Aware Adaptive Step Size predicts proactively, avoiding this lag [S1, unofficial].
*   **Misprediction:** ENTIRE may occasionally produce fluctuations due to misprediction (e.g., frames 49 and 126 in experiments) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def time_aware_adaptive_step_size(path, transfer_function, total_duration, t_target, delta_ref, G_inv, entire_model, volume):
    """
    Steers ray step size based on predicted rendering time.
    path(t) -> pose
    transfer_function(t) -> tf
    entire_model(vol, pose, tf) -> t_pred
    G_inv(ratio) -> scaling_factor
    """
    current_time = 0.0
    while current_time < total_duration:
        pose = path(current_time)
        tf = transfer_function(current_time)
        t_pred = entire_model(volume, pose, tf)
        ratio = t_target / t_pred
        delta_adapt = delta_ref * G_inv(ratio)
        # renderer(volume, pose, tf, delta_adapt)
        # Time step advancement is not specified in the source [G]
        current_time += 0.016 # Dummy increment; actual step depends on application [G]
```

## Operating characteristics
*   **Time Complexity:** The ENTIRE prediction takes less than 0.3 ms [S1, unofficial]. The rendering step is adjusted to meet the target frame time $t_{target}$ [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** In experiments with the CUDA raycaster and Nyx dataset, ENTIRE achieved more stable frame rates compared to OLP and PID controllers, especially during dramatic rendering time changes [S1, unofficial]. The target rendering time was 25 ms (40 FPS) [S1, unofficial].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Proactive prediction avoids one-frame lag; no manual tuning required; stable frame rates during dramatic changes; high PSNR values with imperceptible degradation in image quality [S1, unofficial].
*   **Limitations:** Requires training a learned model (ENTIRE); may have occasional fluctuations due to misprediction; fundamentally different cost profile compared to reactive methods [S1, unofficial].
*   **When to use:** Interactive volume exploration where maintaining a target frame rate is essential, especially when transfer functions or camera poses change significantly [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
*   **Origin:** The method is part of the ENTIRE (Learning-based Volume Rendering Time Prediction) framework [S1, unofficial].
*   **History and Development:** The method was evaluated in the ENTIRE paper for interactive frame rate control, comparing it against OLP and PID controllers [S1, unofficial].
*   **Where it is used:** Interactive volume visualization, particularly for exploring volumes with dynamic transfer functions and camera paths [S1, unofficial].

## Sources
[S1] ENTIRE: Learning-based Volume Rendering Time Prediction, https://doi.org/10.48550/arxiv.2501.12119, fetched 2026-10-26 (unofficial)
