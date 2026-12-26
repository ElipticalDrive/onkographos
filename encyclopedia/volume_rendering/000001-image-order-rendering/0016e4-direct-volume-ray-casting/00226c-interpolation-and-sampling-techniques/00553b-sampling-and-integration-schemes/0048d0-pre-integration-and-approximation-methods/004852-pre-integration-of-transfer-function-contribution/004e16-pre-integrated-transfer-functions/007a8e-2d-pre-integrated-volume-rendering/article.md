# 2D Pre-Integrated Volume Rendering

Also called: Multi-Dimensional Transfer Functions

## Overview
2D Pre-Integrated Volume Rendering generalizes pre-integration techniques to handle two scalar fields ($s_1, s_2$) and 2D transfer functions, solving the aliasing artifacts inherent in post-classified rendering when ray segments traverse regions where scalar values change non-monotonically or significantly [S1]. It differs from 1D pre-integration by integrating opacity and color contributions over a rectangular region in the 2D scalar space defined by the front and back samples, rather than along a linear path, ensuring that transparency remains within $[0, 1]$ and colors are changed consistently [S1].

## How it works
**Inputs:**
- Two scalar fields $s_1$ and $s_2$ [S1].
- 2D opacity transfer function $\tau(s_1, s_2)$ [S1].
- 2D color transfer function $c(s_1, s_2)$ [S1].
- Front sample values $(s_{1,f}, s_{2,f})$ [S1].
- Back sample values $(s_{1,b}, s_{2,b})$ [S1].
- Segment length $d$ [S1].

**Outputs:**
- Composite opacity $\alpha$ [S1].
- Composite color $\tilde{C}$ [S1].

**Data Structures:**
The method relies on two pre-computed 2D integral lookup tables (LUTs):
1. **Opacity Integral Table ($T$):** Stores values of $T(s_1, s_2)$ [S1].
2. **Color Integral Table ($K$):** Stores values of $K(s_1, s_2)$ [S1].

**Steps:**

1. **Compute Rectangle Bounds:** Determine the minimum and maximum scalar values for both fields across the segment endpoints [S1]:
   $$
   \begin{aligned}
   s_{1,\min} &= \min(s_{1,f}, s_{1,b}) \\
   s_{1,\max} &= \max(s_{1,f}, s_{1,b}) \\
   s_{2,\min} &= \min(s_{2,f}, s_{2,b}) \\
   s_{2,\max} &= \max(s_{2,f}, s_{2,b})
   \end{aligned}
   $$

2. **Lookup Integral Values:** Retrieve the pre-computed integral values from tables $T$ and $K$ at the four corners of the rectangle defined by the bounds [S1]:
   $$
   \begin{aligned}
   T_{min,min} &= T(s_{1,\min}, s_{2,\min}) \\
   T_{max,min} &= T(s_{1,\max}, s_{2,\min}) \\
   T_{min,max} &= T(s_{1,\min}, s_{2,\max}) \\
   T_{max,max} &= T(s_{1,\max}, s_{2,\max})
   \end{aligned}
   $$
   $$
   \begin{aligned}
   K_{min,min} &= K(s_{1,\min}, s_{2,\min}) \\
   K_{max,min} &= K(s_{1,\max}, s_{2,\min}) \\
   K_{min,max} &= K(s_{1,\min}, s_{2,\max}) \\
   K_{max,max} &= K(s_{1,\max}, s_{2,\max})
   \end{aligned}
   $$

3. **Compute Rectangle Integral Differences:** Calculate the net integral contribution over the rectangular region using the inclusion-exclusion principle (addition/subtraction of corners) [S1]:
   $$
   \Delta T = T_{max,max} - T_{max,min} - T_{min,max} + T_{min,min}
   $$
   $$
   \Delta K = K_{max,max} - K_{max,min} - K_{min,max} + K_{min,min}
   $$

4. **Compute Opacity:** Calculate the composite opacity $\alpha$ using the formula [S1]:
   $$
   \alpha = 1 - \exp\left( \frac{-d}{(s_{1,\max} - s_{1,\min})} \times \frac{1}{(s_{2,\max} - s_{2,\min})} \cdot \Delta T \right)
   $$

5. **Compute Color:** Calculate the composite color $\tilde{C}$ using the weighted average of the color integral [S1]:
   $$
   \tilde{C} = \alpha \times \frac{\Delta K}{\Delta T}
   $$

**Formulas and Definitions:**
The integral functions $T$ and $K$ are defined as [S1]:
$$
T(s_1, s_2) = \int_0^{s_1} \int_0^{s_2} \tau(s'_1, s'_2) \, ds'_2 \, ds'_1
$$
$$
K(s_1, s_2) = \int_0^{s_1} \int_0^{s_2} \tau(s'_1, s'_2) c(s'_1, s'_2) \, ds'_2 \, ds'_1
$$
where $\tau(s_1, s_2)$ is the opacity transfer function and $c(s_1, s_2)$ is the color transfer function [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def preintegrated_2d_volume_rendering(s1_f, s2_f, s1_b, s2_b, d, T_table, K_table, s1_min_val, s1_max_val, s2_min_val, s2_max_val):
    # 1. Compute bounds
    s1_min = min(s1_f, s1_b)
    s1_max = max(s1_f, s1_b)
    s2_min = min(s2_f, s2_b)
    s2_max = max(s2_f, s2_b)

    # [G] Guard against division by zero for degenerate segments
    if s1_max == s1_min or s2_max == s2_min:
        return 0.0, (0.0, 0.0, 0.0)

    # 2. Lookup integral values at corners
    T_min_min = bilinear_lookup(T_table, s1_min, s2_min, s1_min_val, s1_max_val, s2_min_val, s2_max_val)
    T_max_min = bilinear_lookup(T_table, s1_max, s2_min, s1_min_val, s1_max_val, s2_min_val, s2_max_val)
    T_min_max = bilinear_lookup(T_table, s1_min, s2_max, s1_min_val, s1_max_val, s2_min_val, s2_max_val)
    T_max_max = bilinear_lookup(T_table, s1_max, s2_max, s1_min_val, s1_max_val, s2_min_val, s2_max_val)

    K_min_min = bilinear_lookup(K_table, s1_min, s2_min, s1_min_val, s1_max_val, s2_min_val, s2_max_val)
    K_max_min = bilinear_lookup(K_table, s1_max, s2_min, s1_min_val, s1_max_val, s2_min_val, s2_max_val)
    K_min_max = bilinear_lookup(K_table, s1_min, s2_max, s1_min_val, s1_max_val, s2_min_val, s2_max_val)
    K_max_max = bilinear_lookup(K_table, s1_max, s2_max, s1_min_val, s1_max_val, s2_min_val, s2_max_val)

    # 3. Compute differences
    delta_T = T_max_max - T_max_min - T_min_max + T_min_min
    # K stores RGB vectors, so delta_K is computed element-wise
    delta_K = (K_max_max[0] - K_max_min[0] - K_min_max[0] + K_min_min[0],
               K_max_max[1] - K_max_min[1] - K_min_max[1] + K_min_min[1],
               K_max_max[2] - K_max_min[2] - K_min_max[2] + K_min_min[2])

    # 4. Compute opacity
    scalar_range_product = (s1_max - s1_min) * (s2_max - s2_min)
    exponent = (-d / scalar_range_product) * delta_T
    alpha = 1.0 - math.exp(exponent)

    # 5. Compute color
    if delta_T == 0:
        C = (0.0, 0.0, 0.0)
    else:
        color_weight = (delta_K[0] / delta_T, delta_K[1] / delta_T, delta_K[2] / delta_T)
        C = (alpha * color_weight[0], alpha * color_weight[1], alpha * color_weight[2])

    return alpha, C

def bilinear_lookup(table, s1, s2, s1_min, s1_max, s2_min, s2_max):
    # Standard bilinear interpolation [G]
    u = (s1 - s1_min) / (s1_max - s1_min)
    v = (s2 - s2_min) / (s2_max - s2_min)
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    rows = len(table)
    cols = len(table[0])
    i = int(u * (rows - 1))
    j = int(v * (cols - 1))
    i = min(i, rows - 2)
    j = min(j, cols - 2)
    u_frac = u * (rows - 1) - i
    v_frac = v * (cols - 1) - j
    val = (table[i][j] * (1 - u_frac) * (1 - v_frac) +
           table[i+1][j] * u_frac * (1 - v_frac) +
           table[i][j+1] * (1 - u_frac) * v_frac +
           table[i+1][j+1] * u_frac * v_frac)
    return val
```

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Eliminates aliasing artifacts caused by sampling a line through a 2D transfer function. Guarantees that transparency $\alpha$ stays within $[0, 1]$ and colors are changed consistently [S1].
- **Limitations:** Higher-dimensional generalizations are straightforward but the equations become rather cumbersome [S1]. Degenerate cases (zero width in scalar space) require special handling not fully detailed in the source. [G]
- **When to use:** Not given in the sources. [G]

## Background
The method was introduced by Kraus and Ertl in 2008 in the paper "Pre-Integrated Volume Rendering for Multi-Dimensional Transfer Functions" [S1]. It extends the concept of pre-integration to handle the complexity of multi-dimensional data and transfer functions, addressing the severe aliasing issues that arise when integrating along a line in 2D scalar space [S1].

## Sources
[S1] Pre-Integrated Volume Rendering for Multi-Dimensional ..., https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/2008/Pre-Integrated_Volume_Rendering/vg08-kraus.pdf, fetched 2026-10-29
