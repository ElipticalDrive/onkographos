# Logarithmic Thickness Mapping

Also called: HILO lookup, Logarithmic lookup

## Overview
Logarithmic Thickness Mapping is a coordinate transformation technique used in pre-integrated classification for cell projection to address insufficient lookup table resolution for small geometric features in meshes with high aspect ratios [S1]. It maps the physical thickness of a tetrahedron to a texture coordinate such that small thicknesses receive linear resolution while large thicknesses receive logarithmic resolution, thereby preventing artifacts caused by undersampling thin structures [S1]. It differs from linear thickness mapping by adapting the sampling density to the sensitivity of the lookup table, which requires high resolution for small thickness values and allows coarse resolution for large thickness values where the thickness function remains smooth [S1].

## How it works
**Inputs and Outputs:**
*   Input: Physical thickness $l$ of the tetrahedron (scalar) [S1].
*   Output: Texture coordinate $r$ in the range $[0, 1]$ (scalar) [S1].
*   Parameters: $n_r$ (dimension of the texture along the thickness axis), $l_{\max}$ (maximum expected thickness) [S1].

**Data Structures:**
*   The lookup table is a 3D texture. The dimension corresponding to thickness is $n_r$ [S1]. In the reference implementation, $n_r = 16$ [S1]. The total table size is typically $256 \times 256 \times 16$ [S1].

**Formulas:**
The mapping function $r(l)$ is defined piecewise based on a threshold $\Delta l$:

$$ \Delta l = 2^{-(n_r-2)} l_{\max} $$

$$ r = \frac{\max \left( \log_2 \frac{l}{\Delta l}, 0 \right) + \min \left( \frac{l}{\Delta l}, 1 \right)}{n_r} + \frac{1}{2n_r} $$

Where:
*   $l$ is the thickness [S1].
*   $n_r$ is the texture dimension for thickness [S1].
*   $l_{\max}$ is the maximum thickness [S1].
*   $\Delta l$ is the transition point between linear and logarithmic regions [S1].

**Step-by-Step Implementation:**
1.  Calculate the threshold $\Delta l$ using the formula $\Delta l = 2^{-(n_r-2)} l_{\max}$ [S1].
2.  Compute the normalized thickness ratio $t = l / \Delta l$ [S1].
3.  Compute the logarithmic component: $c_{log} = \max(\log_2(t), 0)$ [S1].
4.  Compute the linear component: $c_{lin} = \min(t, 1)$ [S1].
5.  Sum the components and normalize by $n_r$: $r_{norm} = (c_{log} + c_{lin}) / n_r$ [S1].
6.  Add the offset to center the coordinate within the textel: $r = r_{norm} + \frac{1}{2n_r}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def logarithmic_thickness_mapping(l, n_r, l_max):
    """
    Maps physical thickness l to texture coordinate r.
    
    Args:
        l: Physical thickness of the tetrahedron.
        n_r: Dimension of the texture along the thickness axis (e.g., 16).
        l_max: Maximum expected thickness in the scene.
        
    Returns:
        r: Texture coordinate in [0, 1].
    """
    delta_l = (2.0 ** (-(n_r - 2))) * l_max
    t = l / delta_l
    log_part = max(math.log2(t), 0.0) if t > 0.0 else 0.0
    lin_part = min(t, 1.0)
    r = (log_part + lin_part) / n_r + 1.0 / (2.0 * n_r)
    return r
```

**Edge Cases and Pitfalls:**
*   **Zero Thickness:** When $l=0$, the formula yields $r = \frac{1}{2n_r}$ [S1]. This maps to the center of the 0-th textel, avoiding undefined behavior or incorrect sampling at the boundary [S1].
*   **Small Thickness:** For $l < \Delta l$, the mapping is linear [S1]. This ensures high resolution for small thicknesses where the lookup table requires fine granularity [S1].
*   **Large Thickness:** For $l \ge \Delta l$, the mapping is logarithmic [S1]. This provides coarser resolution for large thicknesses where the thickness function remains smooth, saving texture memory [S1].
*   **Precision:** The implementation requires careful handling of floating-point arithmetic, as colors must be composited with higher accuracy than most graphics adapters offer for frame buffers [S1]. The reference implementation notes that seven arithmetic instructions are sufficient in OpenGL ARB fragment programs [S1].

**Lookup Table Construction:**
The pre-integrated lookup table is computed using an adapted incremental pre-integration method [S1]. It incrementally computes two-dimensional slices of the table for specific thickness values: $l = 0, \Delta l, 2\Delta l, 4\Delta l, 8\Delta l, \dots, 2^{n_r-2}\Delta l$ [S1]. This corresponds to the logarithmic steps in the mapping [S1].

## Operating characteristics
*   **Time Complexity:** The mapping calculation requires seven arithmetic instructions in OpenGL ARB fragment programs [S1].
*   **Memory Complexity:** The lookup table size is determined by $n_r$. In the reference implementation, $n_r=16$, resulting in a $256 \times 256 \times 16$ texture [S1].
*   **Strengths:** Solves the problem of insufficient resolution for small tetrahedra in high-aspect-ratio meshes [S1]. It allows for accurate compositing without requiring prohibitively large 1D lookup textures [S1].
*   **Limitations:** Requires a 3D texture lookup per fragment, adding to the texture lookup overhead [S1]. The accuracy of compositing may still be limited by hardware floating-point support, potentially requiring additional techniques like alpha dithering [S1].
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Logarithmic Thickness Mapping was introduced in the paper "Projecting Tetrahedra without Rendering Artifacts" by Kraus and Ertl [S1]. The paper was presented at the IEEE Visualization 2004 conference [S1]. The method was developed to address artifacts in volume rendering algorithms caused by insufficient accuracy in compositing colors and the limitations of hardware floating-point color buffers [S1]. It builds on [Pre-integrated classification for cell projection](1511-pre-integrated-classification-for-cell-projection.md) [S1].

## Sources
[S1] Projecting Tetrahedra without Rendering Artifacts, http://vis.computer.org/vis2004/dvd/vis/papers/kraus.pdf, fetched 2026-10-27
