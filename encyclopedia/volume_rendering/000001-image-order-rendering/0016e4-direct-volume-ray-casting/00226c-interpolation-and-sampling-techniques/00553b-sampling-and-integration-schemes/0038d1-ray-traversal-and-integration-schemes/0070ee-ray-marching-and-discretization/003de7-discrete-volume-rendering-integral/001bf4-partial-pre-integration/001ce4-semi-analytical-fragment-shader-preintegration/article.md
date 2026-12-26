# Semi-Analytical Fragment Shader Preintegration


## Overview
Semi-Analytical Fragment Shader Preintegration is a GPU-based rendering technique that improves the accuracy of discrete volume rendering integrals by adaptively subdividing the ray integration interval based on the local extrema of the underlying scalar and shading polynomials [S1]. The method computes the roots of the derivatives of the signal and shading functions within the fragment's bounding box to define integration sub-intervals, over which preintegration and shading interpolation are applied using front- and back-weighted tables [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray exit point, scalar field coefficients (cubic polynomial $a,b,c,d$), shading coefficients (quadratic polynomial $e,f,g$), and preintegration lookup tables [S1].
*   **Output:** Accumulated color and opacity for the fragment [S1].

**Data Structures:**
*   **Preintegration Table:** A 256 × 256 × 32 RGBA texture where each component is 16-bit floating point [S1]. The dimensions correspond to the scalar values at the start and end of the interval ($s_1, s_2$) and the interval length ($l$) [S1]. Logarithmic table access is used for the length dimension to provide greater precision at small lengths [S1].
*   **Offscreen Buffer:** A 16-bit floating point buffer used for intermediate blending to improve accuracy before copying to the front buffer [S1].

**Polynomial Representation:**
The scalar signal $s(t)$ and shading factor $l(t)$ along the ray parameter $t \in [0, 1]$ are approximated by polynomials:
$$ s(t) = at^3 + bt^2 + ct + d $$
$$ l(t) = et^2 + ft + g $$
where $a,b,c,d$ are cubic coefficients and $e,f,g$ are quadratic coefficients derived from the cell data [S1].

**Algorithm Steps:**
1.  **Find Exit Point:** Compute the ray exit point of the current cell or patch [S1].
2.  **Compute Coefficients:** Calculate $a,b,c,d$ for the scalar signal and $e,f,g$ for the shading factor [S1].
3.  **Initialize Extrema List:** Set $T = \emptyset$ [S1].
4.  **Find Scalar Extrema:**
    *   If $a \neq 0$ and $b \neq 0$: Compute discriminant $\Delta = 4b^2 - 12ac$. Add roots of $s'(t)=0$ to $T$:
        $$ t = \frac{-2b \pm \sqrt{\Delta}}{6a} $$
    *   Else if $a = 0$ and $b \neq 0$: Add root of $s'(t)=0$ to $T$:
        $$ t = \frac{-c}{2b} $$
5.  **Find Shading Extrema:**
    *   If $e \neq 0$: Add root of $l'(t)=0$ to $T$:
        $$ t = \frac{-f}{2e} $$
6.  **Prune and Sort:**
    *   Remove any $t \in T$ such that $t \le 0$ or $t \ge 1$ [S1].
    *   Add boundary points $0$ and $1$ to $T$ [S1].
    *   Sort $T$ in ascending order [S1].
7.  **Adaptive Preintegration:**
    *   For each consecutive pair $(t_1, t_2)$ in $T$:
        *   Reconstruct scalar values $s_1 = s(t_1)$ and $s_2 = s(t_2)$ [S1].
        *   Reconstruct shading values $l_1 = l(t_1)$ and $l_2 = l(t_2)$ [S1].
        *   Compute interval length $l = t_2 - t_1$ [S1].
        *   Fetch front and back preintegration textures at $(s_1, s_2, l)$ [S1].
        *   Combine the fetched values and accumulate color and opacity using standard overcompositing [S1].
    *   The final fragment color and opacity are the result of this accumulation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def semi_analytical_preintegration(a, b, c, d, e, f, g):
    # T stores the sorted integration boundaries
    T = []

    # Find extrema of scalar polynomial s(t) = at^3 + bt^2 + ct + d
    # s'(t) = 3at^2 + 2bt + c = 0
    if a != 0 and b != 0:
        delta = 4 * b**2 - 12 * a * c
        if delta >= 0:
            sqrt_delta = math.sqrt(delta)
            t1 = (-2 * b + sqrt_delta) / (6 * a)
            t2 = (-2 * b - sqrt_delta) / (6 * a)
            T.append(t1)
            T.append(t2)
    elif a == 0 and b != 0:
        # s'(t) = 2bt + c = 0
        t = -c / (2 * b)
        T.append(t)

    # Find extrema of shading polynomial l(t) = et^2 + ft + g
    # l'(t) = 2et + f = 0
    if e != 0:
        t = -f / (2 * e)
        T.append(t)

    # Prune points outside [0, 1]
    T = [t for t in T if not (t <= 0 or t >= 1)]

    # Add boundaries and sort
    T.append(0.0)
    T.append(1.0)
    T.sort()

    # Initialize accumulation variables
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0

    # Iterate over intervals
    for i in range(len(T) - 1):
        t1 = T[i]
        t2 = T[i+1]

        # Reconstruct scalar values using Horner's method
        s1 = d + t1 * (c + t1 * (b + t1 * a))
        s2 = d + t2 * (c + t2 * (b + t2 * a))

        # Reconstruct shading values
        l1 = g + t1 * (f + t1 * e)
        l2 = g + t2 * (f + t2 * e)

        # Compute interval length
        length = t2 - t1

        # Fetch preintegration tables (logarithmic indexing for length handled internally)
        front_val = fetch_preintegration_table(s1, s2, length, 'front')
        back_val = fetch_preintegration_table(s1, s2, length, 'back')

        # Combine front and back contributions
        color_seg, alpha_seg = combine_front_back(front_val, back_val)

        # Standard overcompositing accumulation
        accumulated_color[0] += (1.0 - accumulated_opacity) * color_seg[0] * alpha_seg
        accumulated_color[1] += (1.0 - accumulated_opacity) * color_seg[1] * alpha_seg
        accumulated_color[2] += (1.0 - accumulated_opacity) * color_seg[2] * alpha_seg
        accumulated_opacity += (1.0 - accumulated_opacity) * alpha_seg

    return accumulated_color, accumulated_opacity

def fetch_preintegration_table(s1, s2, l, type):
    # Linear indexing for scalar dimensions
    idx_s1 = int(s1 * 255)
    idx_s2 = int(s2 * 255)
    # Logarithmic indexing for length dimension [G]
    log_idx = int(math.log2(max(l, 1e-6)) * 8.0 + 16.0)
    idx_l = max(0, min(31, log_idx))
    # Standard 3D texture lookup returning RGBA [G]
    return texture_lookup(idx_s1, idx_s2, idx_l, type)

def combine_front_back(front, back):
    # Standard preintegration combination of front and back weights [G]
    return front[:3], front[3] + back[3] - front[3] * back[3]

def texture_lookup(x, y, z, type):
    # Standard 3D array/textural fetch operation returning (R, G, B, A) [G]
    # Implementation depends on GPU texture unit; returns RGBA tuple
    return (0.5, 0.5, 0.5, 0.5)
```

**Edge Cases and Pitfalls:**
*   **Precision:** Small interval lengths require high precision [S1]. The use of 16-bit floating point textures and logarithmic indexing for the length dimension mitigates precision loss at small $l$ [S1].
*   **Degenerate Polynomials:** If $a=0$ and $b=0$, the scalar function is linear, and no extrema exist within the interval (other than boundaries) [S1].
*   **Complex Roots:** If the discriminant $\Delta < 0$, there are no real extrema, and no points are added to $T$ from that polynomial [S1].

## Subtopics

### [Interval Integration for Volumetric Light Scattering](3090-interval-integration-for-volumetric-light-scattering.md)
Interval Integration computes in-scattered radiance by decomposing the ray path into intervals defined by the front and back faces of a light volume, allowing analytical evaluation of the scattering integral for directional lights and numerical or lookup-based evaluation for point and spot lights. It sets itself apart from its parent [Semi-Analytical Fragment Shader Preintegration](1379-semi-analytical-fragment-shader-preintegration.md) by explicitly using the geometric boundaries of the light volume (front/back faces) to define integration limits, rather than relying solely on local extrema of scalar polynomials.

## Operating characteristics
*   **Time Complexity:** The fragment shader performs arithmetic operations proportional to the number of extrema found, and texture fetches proportional to the number of intervals defined by these extrema [S1].
*   **Memory Complexity:** Requires a 256 × 256 × 32 16-bit RGBA texture for the preintegration table [S1].
*   **Performance:** The method is implemented on the GPU using OpenGL [S1]. It uses a 16-bit floating point offscreen buffer for blending accuracy [S1]. Performance measurements are presented in the source but specific frame rates are not detailed in the provided notes [S1].
*   **Strengths:** Perspective-correct sorting of cells is ensured [S1].
*   **Limitations:** Requires computing polynomial coefficients and roots in the fragment shader, which can be computationally intensive if many extrema are present [S1].

## Background
The method was implemented as part of a hybrid CPU-GPU Adaptive Mesh Refinement (AMR) volume rendering system [S1]. The CPU traverses a KD-tree of AMR patches back-to-front, sending indices to the GPU [S1]. The geometry shader instantiates faces, and the fragment shader performs the semi-analytical preintegration [S1]. The approach builds on the concept of Partial Pre-Integration but adapts it for AMR data structures and fragment-shader execution [S1].

## Sources
[S1] High-Quality, Semi-Analytical Volume Rendering for AMR ..., https://people.freedesktop.org/~marcheu/vis09-amr.pdf, fetched 2026-10-26
