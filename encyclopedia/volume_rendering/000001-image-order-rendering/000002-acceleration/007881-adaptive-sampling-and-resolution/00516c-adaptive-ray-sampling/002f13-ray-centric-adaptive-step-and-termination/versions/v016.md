# Ray-Centric Adaptive Step and Termination


## Overview
Ray-Centric Adaptive Step and Termination is a family of volume rendering acceleration techniques that dynamically adjust the sampling density along individual rays based on local data complexity or rendering error [G]. It solves the problem of uniform oversampling in homogeneous regions and undersampling in high-frequency areas, thereby reducing computational cost while preserving visual fidelity [G]. It sets itself apart from its siblings by focusing on the spatial distribution of samples based on geometric or scalar field properties (such as gradient magnitude or opacity) rather than purely statistical error bounds or interaction latency targets [G]. Unlike [Adaptive Sampling with Relative Standard Error](4545-adaptive-sampling-with-relative-standard-error.md) which uses per-pixel luminance variance, or [Loss-based Adaptive Sampling](6928-loss-based-adaptive-sampling.md) which minimizes training loss, this method relies on local data characteristics to determine step sizes or sampling rates [G].

## Shared principles
The core mechanism shared by all children is the deviation from a fixed, uniform sampling strategy [G]. Instead of casting a constant number of rays or samples per pixel/ray, the method computes a metric (such as gradient magnitude, rendering error, or temporal difference) and uses it to modulate the sampling rate or resolution [G].

Mathematically, this often involves a control loop:
1. **Metric Evaluation:** Compute a scalar value $M$ representing local complexity or error [G].
2. **Adaptation:** Adjust a parameter $P$ (step size $\Delta t$, resolution $R$, or sampling probability $w$) based on $M$ [G].
3. **Rendering/Training:** Execute the volume integral or loss computation with the adjusted parameter [G].

Common adaptation laws include:
* **Step Size Adaptation:** $\Delta t \propto \frac{1}{M}$ or $\Delta t = \min(\Delta t_{max}, \max(\Delta t_{min}, \frac{k}{M}))$ [G].
* **Resolution Control:** $R_{new} = R_{old} + \alpha \cdot (t_{target} - t_{actual})$ or threshold-based switching [G].
* **Probability Weighting:** $w_i \propto M_i$ for importance sampling [G].

All methods in this family aim to maintain visual fidelity while reducing the total number of volume queries [G].

## Subtopics

### [Adaptive Sampling](1385-adaptive-sampling.md)
Focuses on spatial distribution based on geometric or scalar field properties (gradient magnitude, opacity) rather than statistical error bounds. Choose when local data complexity varies significantly.

### [Adaptive Sampling Step with Early Ray Termination](4573-adaptive-sampling-step-with-early-ray-termination.md)
Optimizes performance for large, distant datasets by reducing sampling frequency with distance and terminating rays when opacity is reached, using pre-integrated transfer functions to maintain brightness. Choose for large datasets with distant structures.

### [Adaptive Sampling with Uniform Fallback](4816-adaptive-sampling-with-uniform-fallback.md)
Guarantees minimum sample density by replacing sparse adaptive samples with dense uniform distributions for rays that receive too few samples. Choose when uniform fallback is needed to prevent undersampling artifacts.

### [Adaptive Sampling for Interaction](5643-adaptive-sampling-for-interaction.md)
Prioritizes temporal responsiveness by lowering sampling rates during user interaction and restoring high quality afterwards, triggered by user activity rather than data complexity. Choose for interactive applications requiring smooth camera movement.

### [Loss-based Adaptive Sampling](6928-loss-based-adaptive-sampling.md)
Allocates more samples to image regions with higher rendering loss (gradient and pixel loss), partitioning the image into an $8 \times 8$ grid to compute local statistics. Choose for training neural radiance fields to accelerate convergence.

### [Adaptive Sampling Rate Control](8896-adaptive-sampling-rate-control.md)
Modulates slice count or step size based on view geometry and data properties to prevent undersampling artifacts during zoom or anisotropic distortion. Choose for anisotropic medical data or zooming scenarios.

### [Adaptive Preintegration Termination Criteria](9804-adaptive-preintegration-termination-criteria.md)
Recursively subdivides ray segments based on the convergence of preintegrated color and opacity estimates, targeting error in preintegrated quantities rather than raw gradients. Choose for constant transfer functions and linear scalar fields.

### [Ray-Adaptive Supersegment Generation](22985-ray-adaptive-supersegment-generation.md)
Automatically determines the sensitivity parameter for supersegment termination per ray to fit a strict budget constraint, preventing smearing artifacts. Choose when a strict supersegment budget must be enforced per ray.

## Background
Not given in the sources.

## Sources
Not given in the sources.
