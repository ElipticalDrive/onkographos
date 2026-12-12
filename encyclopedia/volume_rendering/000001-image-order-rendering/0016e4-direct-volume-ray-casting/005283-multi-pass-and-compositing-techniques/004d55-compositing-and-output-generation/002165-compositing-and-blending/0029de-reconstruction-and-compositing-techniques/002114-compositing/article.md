# Compositing
Also called: Composite ARGB

## Overview
Compositing is the final stage in direct volume ray casting where color and opacity contributions from multiple samples along a viewing ray are combined to form the final pixel color [S1, S3, unofficial]. It determines how sampled values are merged to project semi-transparent 3D data onto a 2D image plane [S3, unofficial].

## How it works
**Inputs:** A sequence of samples $(c_i, \alpha_i)$ encountered along a ray, where $c_i$ is the sample color (RGB) and $\alpha_i$ is the sample opacity (A), sorted front-to-back [G]. A background color $C_{bg}$ [G].
**Outputs:** The final pixel color $C_{final}$ (RGB) [G].

**Data Structures:**
The method maintains an accumulator state $(C_{acc}, T)$, where $C_{acc}$ is the accumulated color (vec3) and $T$ is the accumulated transmittance (float) [G].
- $C_{acc}$: Initialized to $(0, 0, 0)$ [G].
- $T$: Initialized to $1.0$ [G].

**Steps:**
1. Initialize $C_{acc} = (0, 0, 0)$ and $T = 1.0$ [G].
2. For each sample $i$ from front to back:
   a. Calculate the weight of the current sample: $w_i = \alpha_i \cdot T$ [G].
   b. Update accumulated color: $C_{acc} \leftarrow C_{acc} + w_i \cdot c_i$ [G].
   c. Update transmittance: $T \leftarrow T \cdot (1 - \alpha_i)$ [G].
   d. Clamp transmittance to avoid precision errors: $T \leftarrow \max(0.0, T)$ [G].
   e. Check for early ray termination: If $T < \epsilon$ (e.g., $10^{-6}$), break the loop [G].
3. Composite over background: $C_{final} = C_{acc} + T \cdot C_{bg}$ [G].

**Formulas:**
The core update equations for each sample $i$ are:
$$
C_{acc}^{(i)} = C_{acc}^{(i-1)} + (1 - \alpha_{acc}^{(i-1)}) \alpha_i C_i
$$
$$
\alpha_{acc}^{(i)} = \alpha_{acc}^{(i-1)} + (1 - \alpha_{acc}^{(i-1)}) \alpha_i
$$
where $\alpha_{acc}^{(0)} = 0$ and $C_{acc}^{(0)} = 0$ [G]. Using transmittance $T = 1 - \alpha_{acc}$, the iterative form is:
$$
C_{final} \leftarrow C_{final} + c_i \cdot \alpha_i \cdot T
$$
$$
T \leftarrow T \cdot (1 - \alpha_i)
$$
where $T$ represents the accumulated transparency $\prod (1-\alpha_j)$ [G].

**Parameters:**
- $\epsilon$: Early termination threshold. Typical value: $10^{-6}$ [G].

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point errors may cause $T$ to become slightly negative when it should be zero. Clamping $T$ to $[0, 1]$ is recommended [G].
- **Order:** Samples must be sorted front-to-back for the standard alpha blending equation to hold [G]. If samples are not in order, [Ray Compositing and Accumulation](3449-ray-compositing-and-accumulation.md) or sorting is required [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compositing_loop(samples, background_color):
    """
    Standard front-to-back compositing loop shared by the family.
    samples: list of (color: vec3, opacity: float) sorted front-to-back.
    background_color: vec3 for the scene background.
    """
    C_acc = vec3(0.0)
    T = 1.0  # Transmittance initialized to 1.0
    
    for c_i, alpha_i in samples:
        # Compute weight for current sample
        weight = alpha_i * T
        C_acc = C_acc + weight * c_i
        
        # Update transmittance
        T = T * (1.0 - alpha_i)
        
        # Clamp transmittance to avoid precision issues
        T = max(0.0, T)
        
        # Early ray termination
        if T < 1e-6:
            break
            
    # Composite over background
    return C_acc + T * background_color
```

## Subtopics

### [Alpha Compositing Ray Casting](922-alpha-compositing-ray-casting.md)
A direct volume rendering technique that evaluates the volume rendering integral by marching along viewing rays and accumulating color contributions from front to back using the "Over" operator. It solves the problem of projecting semi-transparent 3D data onto a 2D image plane without requiring binary classification, thereby eliminating false positives and false negatives associated with thresholding. Unlike [Ray Compositing and Accumulation](3449-ray-compositing-and-accumulation.md) which may use different weighting schemes, or [Back-to-Front Compositing](2078-back-to-front-compositing.md) which lacks early termination, this method enables **early ray termination** when accumulated opacity reaches unity, significantly optimizing performance for opaque regions.

### [Ray Compositing and Accumulation](3449-ray-compositing-and-accumulation.md)
A hardware-accelerated technique for aggregating color and opacity samples into final pixel values during direct volume ray casting, specifically designed to handle sample streams that are not presented in strict ray order. It solves the dependency problem of front-to-back alpha blending by using dedicated buffering structures (FIFOs and shift registers) to retrieve the correct predecessor value from the previous slice, beam, or cycle based on view direction and geometry. Unlike standard software-based accumulation which requires sorting or strict ordering, this method allows parallel slice-by-slice or beam-by-beam processing while maintaining correct compositing logic.

### [Average Compositing](5286-average-compositing.md)
A volume rendering technique that produces an X-ray-like image by sending a ray through the volume and compositing all found values with the same weight, taking no opacity into account. It differs from Alpha Compositing and Accumulation methods by treating every sample equally regardless of depth or transparency.

### [Raymarch Blending](5322-raymarch-blending.md)
Combines a ray-marched volumetric result with an existing background scene texture using standard alpha compositing. It solves the problem of integrating semi-transparent volumetric data into a pre-rendered scene containing opaque geometry, ensuring correct occlusion where the volume interacts with the solid meshes. Unlike [Alpha Compositing Ray Casting](922-alpha-compositing-ray-casting.md) which typically handles volume-to-volume or volume-to-black blending, this method explicitly blends against a pre-existing framebuffer color.

### [Front-to-Back Alpha Blending](5565-front-to-back-alpha-blending.md)
A direct volume rendering technique that projects volumetric data by compositing samples or textured slices along a viewing ray using alpha blending. It solves the problem of synthesizing a final pixel color from semi-transparent data by accumulating color and opacity contributions from front to back until the ray exits the volume or becomes fully opaque. It is distinguished from back-to-front methods by its correct handling of occlusion and alpha accumulation, which produces accurate results when the rendering order is strictly maintained.

### [Alpha Blending](5750-alpha-blending.md)
The standard compositing operator for blending a foreground color and opacity over a background color and opacity, introduced by Porter and Duff in 1984. It solves the problem of correctly combining semi-transparent contributions along a viewing ray to produce a physically plausible translucent appearance, distinguishing it from non-associative alternatives like the simple painter's equation or intensity-based methods like Maximum Intensity Projection (MIP). Unlike MIP, which promotes the brightest objects and can obscure subtle details, alpha blending provides a realistic representation of translucent objects by linearly combining new layers with existing buffer contents based on scalar alpha values.

### [Front-to-Back Compositing](7859-front-to-back-compositing.md)
A direct volume rendering technique that synthesizes pixel color by accumulating optical contributions from resampling points along a viewing ray, ordered by increasing distance from the observer. It solves the problem of simulating light absorption and emission through semi-transparent media by recursively applying the volume rendering equation, enabling real-time processing and early ray termination when accumulated opacity approaches 1.0. Unlike Back-to-Front compositing, which requires processing all samples and cannot exploit early termination, FTB allows the ray to stop once the remaining transparency drops below a negligible threshold.

### [Order-Independent Volumetric Compositing via Visibility Function](16292-order-independent-volumetric-compositing-via-visibility-func.md)
This method composites semi-transparent volumetric samples in an order-independent manner by employing a visibility function that represents the total transmittance between a sample and the camera. It solves the order-dependent transparency problem in direct volume rendering, enabling correct visibility composition beyond simple Maximum Intensity Projection (MIP) or X-ray representations. Unlike its siblings which often rely on sorting or front-to-back accumulation, this approach refactors the alpha-blending equation to avoid recursion and sorting, allowing light sources to be processed independently of the camera location.

### Point Cloud Compositing
Blits the temporary render texture to the framebuffer for presentation [S4, unofficial]. Performs a depth comparison so point cloud pixels integrate with traditional polygon geometry [S4, unofficial]. This compositing occurs before transparent object rendering because transparent objects do not write to the depth buffer [S4, unofficial].

## Operating characteristics
**Time Complexity:** $O(N)$ per ray, where $N$ is the number of samples [G].
**Memory Complexity:** $O(1)$ per ray for the accumulator state [G].
**Performance:** Highly dependent on the opacity distribution of the volume [G].
**Strengths:** Simple implementation [S1, unofficial].
**Limitations:** Order-dependent (requires front-to-back sorting or hardware support) [G].

## Background
Compositing in volume rendering originates from the fundamental optical model of light transport through participating media [G].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
[S3] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S4] How we render extremely large point clouds — Magnopus, https://www.magnopus.com/blog/how-we-render-extremely-large-point-clouds, fetched 2026-10-26 (unofficial)
