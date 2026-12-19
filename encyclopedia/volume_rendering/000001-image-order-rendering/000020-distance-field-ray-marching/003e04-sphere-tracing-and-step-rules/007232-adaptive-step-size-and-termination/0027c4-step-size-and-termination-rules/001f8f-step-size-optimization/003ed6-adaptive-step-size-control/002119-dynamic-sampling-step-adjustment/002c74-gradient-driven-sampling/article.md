# Gradient-driven Sampling

Also called: Gradient-Based Refinement, Gradient-based Step Size Adjustment, Gradient-based adaptive sampling

## Overview
Gradient-driven sampling is a dynamic step size adjustment technique in volume rendering that refines the sampling interval along a ray based on the magnitude of the scalar field gradient $|\nabla s|$ [S1][S2, unofficial]. It solves the problem of balancing rendering efficiency with geometric accuracy by taking smaller steps in high-gradient regions (indicating sharp feature transitions or surfaces) and larger steps in low-gradient regions (smooth interiors) [S1][S2, unofficial]. It sets itself apart from uniform sampling by adapting to local feature sharpness, and from purely opacity-driven methods by directly utilizing spatial derivatives of the scalar field to detect boundaries, achieving efficiency gains of 2-3x over uniform sampling without aliasing artifacts in boundary-heavy volumes [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A scalar field $s(\mathbf{x})$ defined on a 3D grid; a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$; a minimum step size $t_{min}$ and maximum step size $t_{max}$; a gradient threshold $\tau$ (optional, for binary switching) or a scaling function [G].
*   **Output:** A sequence of sample points $\{t_i\}$ along the ray and the corresponding scalar values $s_i = s(\mathbf{r}(t_i))$ [G].

**Data Structures**
*   **Scalar Field:** Stored as a 3D array or texture [G]. Access requires trilinear interpolation to compute $s(\mathbf{x})$ and its gradient $\nabla s(\mathbf{x})$ at arbitrary positions [G].
*   **Ray State:** Current position $t$, current step size $t_{step}$ [G].

**Method Steps**
1.  **Initialize:** Set current ray parameter $t = t_{start}$ (entry point) and initial step size $t_{step} = t_{max}$ (or a heuristic initial value) [G].
2.  **Sample:** Evaluate the scalar field $s$ at the current position $\mathbf{x} = \mathbf{r}(t)$ [G].
3.  **Compute Gradient:** Calculate the local gradient $\nabla s(\mathbf{x})$ using finite differences or analytical derivatives from the scalar field data [S2, unofficial].
    *   Formula: $\nabla s(\mathbf{x}) = \left[ \frac{\partial s}{\partial x}, \frac{\partial s}{\partial y}, \frac{\partial s}{\partial z} \right]$ [G].
4.  **Estimate Step Size:** Determine the next step size $t_{next}$ based on the gradient magnitude $|\nabla s(\mathbf{x})|$ [S1][S2, unofficial].
    *   The step size is inversely proportional to the gradient magnitude [S2, unofficial]. High gradients (sharp transitions) yield small steps; low gradients (smooth regions) yield large steps [S2, unofficial].
    *   A common implementation scales the step size by a factor related to $1/|\nabla s|$ or uses a threshold-based switch: if $|\nabla s| > \tau$, use $t_{min}$; otherwise, use $t_{max}$ or an interpolated value [G].
    *   [G] To prevent division by zero or instability in constant regions, clamp the gradient magnitude to a small epsilon $\epsilon$: $|\nabla s|_{eff} = \max(|\nabla s|, \epsilon)$.
5.  **Bound Step Size:** Clamp $t_{next}$ to the valid range $[t_{min}, t_{max}]$ to prevent under-sampling (aliasing) or over-sampling (performance loss) [S1].
    *   $t_{step} = \min(t_{max}, \max(t_{min}, t_{next}))$ [G].
6.  **Advance:** Update the ray parameter: $t \leftarrow t + t_{step}$ [G].
7.  **Terminate:** If $t$ exceeds the exit point of the volume, stop. Otherwise, return to Step 2 [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gradient_driven_sampling(ray_origin, ray_direction, scalar_field, t_min, t_max, epsilon=1e-6):
    t = ray_origin.t_start
    t_step = t_max
    
    while t < ray_origin.t_end:
        # 1. Sample scalar field
        pos = ray_origin + ray_direction * t
        s_val = scalar_field.sample(pos)
        
        # 2. Compute gradient magnitude
        grad = scalar_field.compute_gradient(pos)
        grad_mag = length(grad)
        
        # 3. Determine next step size based on gradient
        # Step size is inversely proportional to gradient magnitude [S2, unofficial]
        # Clamp to prevent division by zero in homogeneous regions [G]
        grad_mag_eff = max(grad_mag, epsilon)
        t_next = t_max / grad_mag_eff
        
        # 4. Bound step size to [t_min, t_max] [S1]
        t_step = max(t_min, min(t_max, t_next))
        
        # 5. Advance
        t += t_step
        
        # Store sample (pos, s_val) for compositing
        yield pos, s_val
```

**Edge Cases and Pitfalls**
*   **Zero Gradient:** In homogeneous regions, $\nabla s \approx 0$ [G]. Without clamping, step sizes could become infinite or unstable [G]. The bound $t_{max}$ prevents this, but the lower bound $t_{min}$ ensures we don't get stuck if the logic inverts [G].
*   **Noise:** High-frequency noise in the scalar field can cause erratic gradient spikes, leading to excessive sampling [G]. Pre-filtering the scalar field or smoothing the gradient magnitude is often required [G].
*   **Boundary Precision:** If the threshold or scaling is too aggressive, the method may oversample slightly outside the actual surface, wasting compute [S1]. If too loose, it may undersample, causing aliasing at boundaries [S1].

## Subtopics

### [Dynamic Sampling Strategy](9081-dynamic-sampling-strategy.md)
A procedure to dynamically determine the number and locations of sample points in a participating medium to accurately reproduce shading variations and minimize rendering errors. It adapts sample locations based on shading error, unlike prior methods that sample based on density distribution. It builds on Gradient-driven Sampling by using a specific gradient-based error metric to drive a recursive splitting process.

### [FTLE-based Quad Size Estimation](12446-ftle-based-quad-size-estimation.md)
A method to determine conservative quad sizes for isosurface rendering that guarantees complete covering of isosurfaces by estimating the separation factor between seeds using Finite-Time Lyapunov Exponent (FTLE) concepts from dynamical systems theory. Unlike standard FTLE which measures predictability over a fixed time interval, this method adapts the separation metric to the distance along gradient field lines to the target isosurface, ensuring quads are large enough to cover the surface but small enough to avoid gaps.

### Gray-Two step Gradient Weighted Projection
A variant that uses a weighted sum of grayscale gradient and Laplacian terms for particle projection onto isosurfaces [S3, unofficial].
*   **Step:** In the early iteration stage, set weight $\alpha$ high and $\beta$ low so the grayscale term dominates, leveraging its quadratic convergence to quickly pull particles to the surface vicinity [S3, unofficial]. As iteration proceeds, gradually increase the weight of the second-order gradient (Laplacian) term, allowing particles to finely adjust to edge positions indicated by zero-crossings of the second-order gradient [S3, unofficial]. Dynamically adjust step size based on gradient magnitude: enlarge step size in regions with small gradients to accelerate convergence; reduce step size in regions with large gradients to ensure accuracy [S3, unofficial]. Repeat until particle positions stabilize [S3, unofficial].
*   **Formula:** The particle position update $\Delta p$ is a weighted sum of the grayscale gradient term $\Delta p_{grayscale}$ and the Laplacian term $\Delta p_{lapdaction}$, with dynamic weights $\alpha$ and $\beta$ [S3, unofficial]:
    $$ \Delta p = \alpha \cdot \Delta p_{grayscale} + \beta \cdot \Delta p_{lapdaction} $$
    where $\Delta p_{grayscale}$ is derived from $-\frac{\nabla^2 f(p)}{\nabla f(p)} \cdot \frac{\|\nabla f(p)\|}{\|\nabla f(p)\|}$ (Note: Source [S3, unofficial] formula (10) appears to define a component, but the text describes the weighted sum in (11)) [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of samples per ray. $N$ varies dynamically based on scene complexity [G].
*   **Memory Complexity:** $O(1)$ per ray (excluding the storage of the scalar field itself) [G].
*   **Measured Performance:** Achieves efficiency gains of 2-3x over uniform sampling without aliasing artifacts in boundary-heavy volumes like CT angiography data [S1].
*   **Strengths:** Excellent detail preservation in boundary-heavy volumes; reduces over-sampling in smooth regions; adapts to local feature sharpness [G].
*   **Limitations:** Requires computation of gradients (additional memory bandwidth and arithmetic); sensitive to noise in the scalar field; requires careful tuning of $t_{min}$, $t_{max}$, and scaling factors to avoid artifacts [G].
*   **When to Use:** Volumes with sharp boundaries and smooth interiors (e.g., medical CT/MRI data, industrial CT) [G].
*   **When Not to Use:** Volumes with high-frequency noise without pre-filtering; scenes where gradient computation is prohibitively expensive relative to the gain [G].

## Background
Gradient-driven sampling is an enhancement to adaptive sampling techniques in volume rendering [S2, unofficial]. It was developed to improve the balance between rendering quality and performance by dynamically varying step sizes along rays [S2, unofficial]. It is primarily implemented within image-order ray casting algorithms, where front-to-back compositing pipelines benefit from skipping low-contribution segments [S1]. The technique is integral to rendering sparse opaque features in medical scans, reducing rendering time by factors of 1.3 to 2.2 in such datasets [S1]. It builds upon the concept of distance-field ray marching and sphere tracing, specifically refining the step rules within adaptive step size control [S1][S2, unofficial].

## Sources
[S1] Volume ray casting — Grokipedia, https://grokipedia.com/page/Volume_ray_casting, fetched 2026-10-26
[S2] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S3] Surface Extraction for Industrial CT Based On Adaptive Particle System, https://doi.org/10.21203/rs.3.rs-9502773/v1, fetched 2026-10-26 (unofficial)
