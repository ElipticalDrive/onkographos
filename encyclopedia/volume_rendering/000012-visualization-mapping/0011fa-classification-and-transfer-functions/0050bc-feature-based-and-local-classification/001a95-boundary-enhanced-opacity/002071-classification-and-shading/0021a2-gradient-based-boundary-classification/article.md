# Gradient-Based Boundary Classification

Also called: Gradient-Based Surface Classification with Probability, Reflecting Surface Classification, Reflecting Material Classification, Boundary probability classification, Gradient magnitude classification

## Overview
Gradient-Based Boundary Classification is a method to classify voxels as 'reflecting' (surface) or 'ambient' (volume) based on the voxel's data value, the gradient magnitude, and the range of field values for the material, departing from using gradient magnitude in isolation [S1, S2, unofficial][S3]. It solves the problem of distinguishing true material boundaries from internal gradients or noise by estimating the distance to a material boundary using the voxel's data value, gradient magnitude, and inter-voxel spacing [S3]. Unlike earlier work [Lev90a, LL94] that used gradient magnitude in isolation, this method interprets the gradient in the context of the data value and classification parameters [S1, S4, unofficial].

## How it works
**Inputs:**
*   Voxel data value $d$ at location $\bar{q}_0$ [S1, S2, unofficial][S3][S4, unofficial].
*   Gradient vector $\bar{\gamma} = (\gamma_x, \gamma_y, \gamma_z)$ at $\bar{q}_0$ [S1, S2, unofficial][S3][S4, unofficial].
*   Inter-voxel spacing $\bar{\Delta} = (\bar{\Delta}_x, \bar{\Delta}_y, \bar{\Delta}_z)$ [S4, unofficial].
*   Material range limits $b$ (lower) and $a$ (upper) [S1, S2, unofficial][S3][S4, unofficial].
*   Scaling factor: A client-tunable parameter applied to the probability function to fine-tune classification [S1, S2, unofficial][S3][S4, unofficial]. The exact mathematical application of this factor is not given in the sources.

**Outputs:**
*   Boundary probability $P \in [0, 1]$ [S1, S2, unofficial][S3][S4, unofficial].
*   Classification: Reflecting if $P > 0$, Ambient if $P = 0$ [S1, S2, unofficial][S3][S4, unofficial].
*   Final shading: Linear combination of ambient and reflecting colors/opacities weighted by $P$ [S1, S2, unofficial][S3][S4, unofficial].

**Data Structures:**
*   No persistent data structures required for the classification step itself [G].

**Steps:**

1.  **Linear Approximation:** Model the field function $\tilde{f}(\bar{q})$ in the neighborhood of the voxel at $\bar{q}_0$ with data value $d$ and gradient $\bar{\gamma}$ as [S1, S2, unofficial][S3][S4, unofficial]:
    $$ \tilde{f}(\bar{q}) = d + \bar{\gamma} \cdot (\bar{q} - \bar{q}_0) $$

2.  **Calculate Cell-Diagonal Data Shift ($s$):** Compute the maximum possible data change across the voxel's diagonal due to the gradient [S1, S2, unofficial][S3][S4, unofficial]:
    $$ s = \bar{\Delta}_x |\gamma_x| + \bar{\Delta}_y |\gamma_y| + \bar{\Delta}_z |\gamma_z| $$
    This quantity $s$ represents the cell-diagonal data shift [S1, S2, unofficial][S3][S4, unofficial].

3.  **Check Lower Boundary Proximity:** Determine if any of the 26 neighboring voxels could have data below the lower limit $b$ [S1, S2, unofficial][S3][S4, unofficial]. Based on the linear approximation, one of the 26 neighboring voxels has data below $b$ if and only if [S1, S2, unofficial][S3][S4, unofficial]:
    $$ (d - b) < s $$
    If $(d - b) \ge s$, all neighbors are guaranteed to have data $\ge b$ (assuming the linear model holds and no other material boundaries are closer), so the voxel is interior to the material segment relative to the lower bound [S1, S2, unofficial][S3][S4, unofficial].

4.  **Check Upper Boundary Proximity:** Similarly, determine if any neighbor could have data above the upper limit $a$ [S1, S2, unofficial][S3][S4, unofficial]. A neighbor has data above $a$ if and only if [S1, S2, unofficial][S3][S4, unofficial]:
    $$ (a - d) < s $$

5.  **Calculate Boundary Probability ($P$):** Instead of a binary decision, assign a probability of being on the boundary to handle noise and nonlinearity [S1, S2, unofficial][S3][S4, unofficial].
    *   If the voxel is not near either boundary (i.e., $(d - b) \ge s$ AND $(a - d) \ge s$), then $P = 0$ [S3][S4, unofficial].
    *   If the voxel is near the lower boundary ($ (d - b) < s $), calculate the probability based on the distance to the boundary relative to the shift $s$ [S1, S2, unofficial][S3][S4, unofficial]. The probability is 0 when $s < 0.5(d - b)$ and increases linearly to 1 when $s = 1.5(d - b)$ [S1, S2, unofficial][S3][S4, unofficial].
    *   If the voxel is near the upper boundary ($ (a - d) < s $), calculate the probability based on the distance to the upper boundary [S1, S2, unofficial][S3][S4, unofficial]. The probability is 0 when $s < 0.5(a - d)$ and increases linearly to 1 when $s = 1.5(a - d)$ [S1, S2, unofficial][S3][S4, unofficial].
    *   If the voxel is near both boundaries, the probabilities for lower and upper boundaries can be combined, typically by taking the maximum [S1, S2, unofficial][S3][S4, unofficial]. The sources state "When s is near the value of (d - b) or (a - d)...", implying an OR condition for the probability calculation [S1, S2, unofficial][S3][S4, unofficial].
    *   The probability function for a single boundary distance $\delta$ (where $\delta = d-b$ or $\delta = a-d$) is:
        $$ P(\delta) = \begin{cases} 0 & \text{if } s < 0.5 \delta \\ \frac{s - 0.5 \delta}{1.5 \delta - 0.5 \delta} = \frac{s}{\delta} - 0.5 & \text{if } 0.5 \delta \le s \le 1.5 \delta \\ 1 & \text{if } s > 1.5 \delta \end{cases} $$
    *   The final probability $P$ is the maximum of the probabilities for the lower and upper boundaries, or 0 if neither applies [S1, S2, unofficial][S3][S4, unofficial].

6.  **Shading:** Combine ambient color $C_{amb}$ and reflecting color $C_{ref}$ (and opacities $O_{amb}, O_{ref}$) using $P$ [S1, S2, unofficial][S3][S4, unofficial]:
    $$ C_{final} = (1 - P) C_{amb} + P C_{ref} $$
    $$ O_{final} = (1 - P) O_{amb} + P O_{ref} $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gradient_based_boundary_classification(d, gamma, delta, b, a):
    """
    Classify a voxel as reflecting or ambient based on gradient-based boundary probability.
    
    Args:
        d: Voxel data value.
        gamma: Gradient vector (gx, gy, gz).
        delta: Inter-voxel spacing (dx, dy, dz).
        b: Lower limit of material range.
        a: Upper limit of material range.
        
    Returns:
        P: Boundary probability in [0, 1].
    """
    # Step 2: Calculate cell-diagonal data shift s
    s = delta[0] * abs(gamma[0]) + delta[1] * abs(gamma[1]) + delta[2] * abs(gamma[2])
    
    P = 0.0
    
    # Step 3 & 5: Check lower boundary
    dist_lower = d - b
    if dist_lower > 0:
        if s < 0.5 * dist_lower:
            P_lower = 0.0
        elif s > 1.5 * dist_lower:
            P_lower = 1.0
        else:
            P_lower = (s - 0.5 * dist_lower) / (1.5 * dist_lower - 0.5 * dist_lower)
        P = max(P, P_lower)
            
    # Step 4 & 5: Check upper boundary
    dist_upper = a - d
    if dist_upper > 0:
        if s < 0.5 * dist_upper:
            P_upper = 0.0
        elif s > 1.5 * dist_upper:
            P_upper = 1.0
        else:
            P_upper = (s - 0.5 * dist_upper) / (1.5 * dist_upper - 0.5 * dist_upper)
        P = max(P, P_upper)
            
    return P
```

**Edge Cases and Pitfalls:**
*   **High Gradient, Far from Boundary:** A voxel with a high data value (e.g., 130 in a bone example where $b=110$) may have a high gradient magnitude but be far from the boundary [S2, unofficial][S3][S4, unofficial]. In this case, $(d-b)$ is large, so $s < 0.5(d-b)$, resulting in $P=0$ [S2, unofficial][S3][S4, unofficial]. The voxel is classified as ambient, not reflecting, even if the gradient is high [S2, unofficial][S3][S4, unofficial]. This is a key distinction from methods using gradient magnitude in isolation [S1, S4, unofficial].
*   **Noise and Nonlinearity:** The probability function allows for noise in the gradient and nonlinearity of the field function by smoothing the binary decision [S1, S2, unofficial][S3][S4, unofficial].
*   **Scaling Factor:** The scaling factor allows the client to fine-tune the classification [S1, S2, unofficial][S3][S4, unofficial]. The exact mathematical application of this factor is not given in the sources.

## Subtopics

### [Reflected Light Component Lookup](3521-reflected-light-component-lookup.md)
Reflected Light Component Lookup is a shading method that pre-calculates surface responses (diffuse and specular) for combinations of quantized gradient directions and material types, storing them in a lookup table to enable efficient rendering of directional lighting in volume data. It departs from earlier 3D texture map methods by supporting directional lighting effects, which necessitates table recalculation upon volume rotation or light movement. It builds on [Gradient-Based Boundary Classification](2571-gradient-based-boundary-classification.md) by using the classification result (material index) and gradient magnitude to determine shading parameters [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per voxel, involving a few arithmetic operations and comparisons [G].
*   **Memory Complexity:** $O(1)$ per voxel, no additional storage required beyond input data [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales linearly with the number of voxels [G].
*   **Strengths:** Interprets gradient magnitude in the context of data value and classification parameters, not in isolation, departing from earlier work [Lev90a, LL94] [S1, S4, unofficial]. Handles noise and nonlinearity via probability [S1, S2, unofficial][S3][S4, unofficial].
*   **Limitations:** Relies on linear approximation of the field function, which may be inaccurate for highly nonlinear fields [G]. Requires accurate gradient estimation [G].
*   **When to use:** When distinguishing true material boundaries from internal gradients is critical, and directional lighting effects are desired (in conjunction with Reflected Light Component Lookup) [S1, S2, unofficial][S3][S4, unofficial].
*   **When not to use:** When computational resources are extremely limited and simple threshold-based classification is sufficient, or when the field function is highly nonlinear and the linear approximation is invalid [G].

## Background
Gradient-Based Boundary Classification was introduced by Van Gelder and Kim in 1996 in the paper "Direct Volume Rendering with Shading via Three-Dimensional Textures" [S1, S2, unofficial][S3][S4, unofficial]. It departs from earlier work by Levoy [Lev90a] and others [LL94] that used gradient magnitude in isolation for shading [S1, S4, unofficial]. The method is used in the Voltx system for direct volume rendering with shading [S2, unofficial].

## Sources
[S1] NASA Technical Reports Server (NTRS) 19970021689: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970021689, fetched 2026-10-26 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 19970022121: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970022121, fetched 2026-10-26 (unofficial)
[S3] Direct Volume Rendering with Shading via Three- ..., https://www.cg.tuwien.ac.at/~bruckner/ss2004/seminar/A1a/VanGelder1996%20-%20Direct%20Volume%20Rendering%20with%20Shading%20via%20Three-Dimensional%20Textures.pdf, fetched 2026-10-28
[S4] o,,ect Volume Rendering with Shading via Three- ..., https://ntrs.nasa.gov/api/citations/19970021689/downloads/19970021689.pdf?attachment=true, fetched 2026-10-29 (unofficial)
