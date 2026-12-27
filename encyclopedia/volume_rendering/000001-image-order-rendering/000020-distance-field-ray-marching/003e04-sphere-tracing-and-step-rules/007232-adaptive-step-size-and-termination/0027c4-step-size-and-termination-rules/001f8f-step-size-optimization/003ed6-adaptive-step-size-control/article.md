# Adaptive Step Size Control

Also called: Adaptive Step Size Controller, Integrator Step Controller, Step Safety Factor

## Overview
Adaptive Step Size Control is a family of techniques that dynamically adjust the distance $\Delta t$ between consecutive samples along a ray during volume rendering or ray marching [G]. It solves the problem of balancing rendering performance against visual fidelity by allocating more samples to complex or dense regions and fewer samples to empty or simple regions [G]. It distinguishes itself from fixed-step methods by varying $\Delta t$ based on local scene properties (density, variance, or interaction state) rather than using a constant interval [G]. It differs from its siblings by the specific metric used to drive adaptation: [Adaptive Step Size Ray Marching](2312-adaptive-step-size-ray-marching.md) uses density gradients and transmittance; [Dynamic Sampling Step Adjustment](2442-dynamic-sampling-step-adjustment.md) uses empty-space detection with mip-map switching; [Adaptive Step Size for Interaction](6615-adaptive-step-size-for-interaction.md) uses a global interaction flag; [Variance-based Step Size Adaptation](13161-variance-based-step-size-adaptation.md) uses precomputed spatial variance; and [Time-Aware Adaptive Step Size](17974-time-aware-adaptive-step-size.md) uses predicted rendering time [G].

## Shared principles
All methods in this family operate on a ray defined by origin $\mathbf{o}$ and normalized direction $\mathbf{d}$, parameterized by distance $t$ [G]. The core loop evaluates a scene function (SDF, density field, or volume texture) at the current position $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ to determine the next step size $\Delta t$ and check for termination [G].

**Termination Conditions:**
1. **Surface Hit:** The ray has intersected the target geometry [G]. For SDFs, this is typically $|f(\mathbf{p})| < \epsilon$ or $f(\mathbf{p}) \le 0$ [G]. For volumes, this may be a density threshold or opacity accumulation [G].
2. **Escape/Miss:** The ray has traveled beyond a maximum distance $t_{max}$ or exceeded a maximum iteration count $N_{max}$ [G].
3. **Early Termination (Volumes):** Accumulated opacity $\alpha_{acc}$ exceeds a threshold (e.g., $1 - \epsilon$), or accumulated transmission falls below a minimum threshold, allowing the ray to stop early as further contributions are negligible [G].

**Step Size Determination:**
The step size $\Delta t$ is computed based on local scene properties and bounded by absolute limits to prevent aliasing or excessive computation [G]. A standard adaptive controller scales the previous step using a growth/shrink factor derived from an error norm or local gradient [G].
* If the error norm approaches zero, the step grows up to `GROWTH_MAX` (5.0) [G].
* If the error norm is large, the step shrinks down to `GROWTH_MIN` (0.2) [G].
* The resulting step is clamped to `minStep` (1e-6) and `maxStep` (10.0) [G].
Specific children implement this differently: [Adaptive Step Size Ray Marching](2312-adaptive-step-size-ray-marching.md) couples step size to density gradients and transmittance thresholds; [Dynamic Sampling Step Adjustment](2442-dynamic-sampling-step-adjustment.md) doubles the step size after consecutive empty samples and switches mip-maps; [Adaptive Step Size for Interaction](6615-adaptive-step-size-for-interaction.md) switches between base and interaction step sizes based on a global flag; [Variance-based Step Size Adaptation](13161-variance-based-step-size-adaptation.md) maps precomputed brick variance to a coefficient $\kappa$ to compute $\Delta t_{ijk} = \min(dx, dy, dz) / \kappa_{ijk}$; and [Time-Aware Adaptive Step Size](17974-time-aware-adaptive-step-size.md) predicts rendering time and adjusts $\delta_{adapt} = \delta_{ref} G^{-1}(t_{target} / t_{pred})$ [G].

**Pseudocode Structure:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_march_loop(ray_origin, ray_direction, t_entry, t_exit, scene_func, max_steps, epsilon, min_step=1e-6, max_step=10.0):
    """
    Generic ray marching loop with adaptive step size and termination.
    scene_func(p) returns (density, color).
    """
    t = t_entry
    alpha_acc = 0.0
    current_step = 1.0
    consecutive_empty = 0
    
    for i in range(max_steps):
        if t >= t_exit:
            return False, t, alpha_acc
        p = ray_origin + ray_direction * t
        density, color = scene_func(p)
        
        # Surface hit check (SDF or density threshold)
        if density <= epsilon:
            return True, t, alpha_acc
            
        # Early exit check (volume opacity)
        if alpha_acc >= 1.0 - epsilon:
            return False, t, alpha_acc
            
        # Volume accumulation
        alpha = 1.0 - math.exp(-density * current_step)
        alpha_acc += alpha * (1.0 - alpha_acc)
        
        # Adaptive step size calculation
        # Note: The exact error norm formula from [S1, unofficial] is not provided in the sources.
        # Standard implementations adjust step based on density or empty space detection.
        if density < 0.01:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                current_step = min(current_step * 2.0, max_step)
        else:
            consecutive_empty = 0
            current_step = max(min_step, current_step / 2.0)
            
        t += current_step
    return False, t, alpha_acc
```

## Subtopics

### [Adaptive Step Size Ray Marching](2312-adaptive-step-size-ray-marching.md)
Adaptive Step Size Ray Marching is a volume rendering technique that optimizes computational cost by varying the sampling interval along a ray based on local density changes and transmittance [G]. Unlike fixed-step linear sampling, which forces a trade-off between quality and efficiency, this method uses fine steps in high-density regions and coarse steps in empty space or at distance [G]. It distinguishes itself from siblings like [Dynamic Sampling Step Adjustment](2442-dynamic-sampling-step-adjustment.md) by explicitly coupling step size to density gradients and transmittance thresholds, and from [Variance-based Step Size Adaptation](13161-variance-based-step-size-adaptation.md) by relying on deterministic density thresholds rather than statistical variance [G].

### [Dynamic Sampling Step Adjustment](2442-dynamic-sampling-step-adjustment.md)
Dynamic Sampling Step Adjustment is a volume rendering technique where the distance between sampled points along projection rays is explicitly controlled to balance image quality, resolution, and rendering performance [G]. It sets itself apart from fixed-step ray marching by dynamically trading off rendering time for profile smoothness and Full Width at Half Maximum (FWHM) resolution, and from purely opacity-driven methods by allowing explicit configuration of the sampling distance parameter to optimize clinical or visual fidelity [G].

### [Adaptive Step Size for Interaction](6615-adaptive-step-size-for-interaction.md)
Adaptive Step Size for Interaction is a performance optimization technique that dynamically increases the ray marching step size during user interaction (e.g., viewpoint changes) to maintain frame rate, then restores smaller step sizes for high-quality final image generation [G]. It differs from continuous adaptive methods like [Adaptive Step Size Ray Marching](2312-adaptive-step-size-ray-marching.md) by switching step size based on a global interaction state rather than continuously adapting to local geometric features [G].

### [Variance-based Step Size Adaptation](13161-variance-based-step-size-adaptation.md)
Variance-based Step Size Adaptation is a preprocessing technique that determines the adaptive ray traversal step size ($\Delta t$) for volume rendering by calculating the statistical variance of voxel data within spatial bricks [G]. It solves the problem of selecting an appropriate step size for sparse or local traversal without the computational cost of calculating iso-surface normals at runtime [G]. Unlike fixed-step methods, it adjusts $\Delta t$ based on local data complexity: high variance (frequent normal changes) yields smaller steps, while low variance allows larger steps [G].

### [Time-Aware Adaptive Step Size](17974-time-aware-adaptive-step-size.md)
Time-Aware Adaptive Step Size is a technique for controlling rendering frame rate by dynamically adjusting the ray step size based on a predicted rendering time [G]. It solves the problem of maintaining a target frame rate during interactive exploration, particularly when scene complexity changes due to camera movement or transfer function adjustments [G]. It builds on [Adaptive Step Size Control](9843-adaptive-step-size-control.md) and sets itself apart from reactive methods like OLP and PID controllers by predicting rendering time proactively before rendering each frame, thereby avoiding the one-frame lag inherent in reactive approaches [G].

### Adaptive Stepsize Rendering
**Definition:** A rendering method where the ray marching step size is provided per-pixel via an input tensor, allowing for variable sampling density across the image [S2, unofficial].

**Step:** The PyTorch wrapper `adaptiveStepsizeRendering` asserts that the input `stepsizes` tensor has shape B*1*H*W and C=1 [S2, unofficial]. The stepsizes tensor is moved to the CUDA device [S2, unofficial]. For each batch item, the renderer settings are sent to update the renderer state [S2, unofficial]. The viewport dimensions are extracted from settings and asserted to match the H and W of the stepsizes tensor [S2, unofficial]. The stepsizes tensor is padded to match the viewport requirements [S2, unofficial].

**Parameter:** `fd_epsilon`: A float parameter with default value 1e-5, used for gradient propagation support [S2, unofficial].

**Layout:** Input tensor `stepsize` is a float tensor on the GPU of size HxW with only positive values [S2, unofficial]. Output tensor `output` is a float tensor on the GPU of size BxHxW with B=8 channels: 0=mask, 1=normalX, 2=normalY, 3=normalZ, 4=depth, 5=ao, 6=flowX, 7=flowY [S2, unofficial].

**Comparison:** Unlike standard rendering which uses a uniform or pre-computed step size, this method accepts a per-pixel tensor of step sizes, enabling adaptive sampling based on importance maps [S2, unofficial].

### PID-based Adaptive Step Size Control
**Definition:** A reactive feedback-loop controller that adjusts the ray step size based on the error between actual and target rendering times [S3, unofficial].

**Step:** Calculate the error as the difference between the actual rendering time and the target rendering time of the previous frame [S3, unofficial]. Apply proportional, integral, and derivative coefficients to the error to compute the control signal [S3, unofficial]. Update the ray step size using the computed control signal [S3, unofficial].

**Parameter:** Proportional coefficient: 0.3 [S3, unofficial]. Integral coefficient: 0.05 [S3, unofficial]. Derivative coefficient: 0.1 [S3, unofficial].

### Performance-based Step Size Adaptation
**Definition:** A technique to adapt ray step size during volume rendering by constructing a lookup table from median measured rendering times across discrete step sizes, then using linear interpolation to predict rendering time for arbitrary step sizes [S3, unofficial].

**Step:** Measure rendering times for a set of discrete ray step sizes to generate sampled $\delta$-t$_{norm}$ curves [S3, unofficial]. Compute the median rendering time at each ray step size across all measured curves to form the adaptation curve G [S3, unofficial]. Store G as a lookup table indexed by ray step size [S3, unofficial]. Query the lookup table for a desired step size using linear interpolation to estimate rendering time [S3, unofficial].

**Layout:** Lookup table mapping ray step size (input) to predicted rendering time (output), accessed via linear interpolation between stored points [S3, unofficial].

**Usage:** Integrated into an interactive widget for Use Case 1 based on the CUDA-raycaster, enabling real-time transfer function adjustment and volume exploration with live frame rate feedback [S3, unofficial].

## Background
The historical development and origin of adaptive step size control are not detailed in the provided sources [G]. The family encompasses density-driven traversal, variance-based precomputation, interaction-aware switching, and learning-based time prediction, as documented in the child articles and minor variants [G]. These methods are applied in medical imaging, scientific visualization, and real-time rendering engines to optimize performance without sacrificing visual quality [G].

## Sources
[S1] rusaitis/webpic, https://github.com/rusaitis/webpic, fetched 2026-10-27 (unofficial)
[S2] Learning adaptive sampling and reconstruction for Volume Visualization, https://github.com/shamanDevel/AdaptiveSampling, fetched 2026-10-27 (unofficial)
[S3] ENTIRE: Learning-based Volume Rendering Time Prediction, https://doi.org/10.48550/arxiv.2501.12119, fetched 2026-10-26 (unofficial)
