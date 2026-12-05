# Ambient Occlusion via Cone Tracing
Also called: Voxel Cone Tracing Ambient Occlusion

## Overview
Ambient Occlusion (AO) dampens indirect lighting to provide soft shadows in concave spaces, creases, and corners where indirect light has difficulty reaching [S1, unofficial]. This method approximates the AO integral by reusing the cones already traced for diffuse reflection, calculating an occlusion term $\delta$ that accumulates visibility losses along the cone path [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Current cone radius $r$ at each trace step, user-defined decay parameter $\lambda$, and current accumulated occlusion value $\delta$ [S2, unofficial].
*   **Output:** Final ambient occlusion factor $\delta$ [S2, unofficial].

**Data Structures:**
*   $\delta$: Scalar float accumulator for occlusion.
*   $r$: Scalar float representing the cone radius at the current intersection point.
*   $\lambda$: Scalar float controlling decay speed.
*   $\alpha_2$: Scalar float representing the occlusion value at the current step [S2, unofficial].

**Parameters:**
*   $\lambda$: User-defined value controlling how fast the weighting function decays along the traced distance [S2, unofficial]. Typical values: Not given in the sources.

**Algorithm:**
1. Initialize the ambient occlusion accumulator: $\delta \leftarrow 0.0$ [G].
2. For each step $i$ in the cone trace:
   a. Determine the current cone radius $r_i$ [G].
   b. Calculate the weighting function $f(r_i)$:
      $$f(r_i) = \frac{1}{1 + \lambda r_i}$$ [S2, unofficial].
   c. Retrieve the occlusion value $\alpha_{2,i}$ for the current step [S2, unofficial].
   d. Update the accumulated occlusion $\delta$:
      $$\delta \leftarrow \delta + (1 - \delta)\alpha_{2,i}f(r_i)$$ [S2, unofficial].
3. Return $\delta$.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_ambient_occlusion(lambda_val, steps):
    """
    Computes ambient occlusion by accumulating occlusion values along cone steps.
    
    Args:
        lambda_val (float): Decay control parameter.
        steps (list of dict): List of step data, each containing:
            - 'r': float, current cone radius.
            - 'alpha_2': float, occlusion value at this step.
            
    Returns:
        float: The final ambient occlusion factor.
    """
    delta = 0.0
    
    for step in steps:
        r = step['r']
        alpha_2 = step['alpha_2']
        
        # Calculate weighting function
        f_r = 1.0 / (1.0 + lambda_val * r)
        
        # Update accumulated occlusion
        delta = delta + (1.0 - delta) * alpha_2 * f_r
        
    return delta
```

**Edge Cases and Pitfalls:**
*   **Precision:** The multiplicative update $\delta + (1-\delta)\dots$ ensures $\delta$ remains bounded within $[0, 1]$ assuming $\alpha_2 \in [0, 1]$ and $f(r) > 0$ [G].
*   **Decay:** If $\lambda$ is too small, distant geometry contributes significantly, potentially washing out shadows. If $\lambda$ is too large, only very close geometry affects AO, leading to harsh results [G].
*   **Initialization:** $\delta$ must be initialized to $0.0$. Starting with a non-zero value would incorrectly bias the result [G].

## Subtopics

### [Two-Bounce Indirect Illumination](4558-two-bounce-indirect-illumination.md)
Extends AO by tracing secondary bounces. Choose when global illumination accuracy is needed over pure occlusion.

### [Multi-Cone Shading](5176-multi-cone-shading.md)
Uses multiple cones per sample for higher accuracy. Choose when visual quality is prioritized over the efficiency of single-cone reuse.

### [Diffuse Cone Distribution](5677-diffuse-cone-distribution.md)
Focuses on the angular distribution of diffuse cones. Choose when the shape of the diffuse lobe is critical.

### [Specular Cone Tracing](5678-specular-cone-tracing.md)
Traces cones for specular highlights. Choose when specular GI is required.

### [CVCT Cascade Light Sampling & Blending](13876-cvct-cascade-light-sampling-blending.md)
Uses cascades for varying resolutions. Choose for large scenes requiring LOD management.

### [Indirect Diffuse Light and Ambient Occlusion Calculation](22793-indirect-diffuse-light-and-ambient-occlusion-calculation.md)
Combines indirect diffuse and AO. Choose when both effects are needed in a single pass.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of cone steps [G]. Since it reuses diffuse cones, the marginal cost is low compared to full GI [S2, unofficial].
*   **Memory Complexity:** $O(1)$ additional memory per pixel for the accumulator $\delta$ [G].
*   **Strengths:** High performance due to reuse of existing cone traces; provides soft shadows in concavities [S1, unofficial][S2, unofficial].
*   **Limitations:** Approximate; relies on the accuracy of the underlying cone tracing for $\alpha_2$; sensitive to $\lambda$ parameter [G].
*   **When to use:** Real-time applications requiring soft shadows in crevices without the cost of full indirect lighting [G].
*   **When not to use:** When physically accurate indirect lighting is required, or when cone tracing is not already being performed for diffuse/specular GI [G].

## Background
Ambient Occlusion is a technique to approximate how much of the environment's indirect light reaches a point, dampening lighting in crevices and corners [S1, unofficial]. The specific implementation using cone tracing for AO was detailed in the context of Deferred Voxel Shading for Real-Time Global Illumination [S2, unofficial]. It leverages the existing infrastructure of Voxel Cone Tracing, which evaluates light transport in participating media and real-time approximations [G].

## Sources
[S1] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
[S2] Deferred Voxel Shading for Real Time Global Illumination, https://jose-villegas.github.io/post/deferred_voxel_shading/, fetched 2026-10-27 (unofficial)
