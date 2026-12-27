# Compute AABB

Also called: 2D Gaussian Bounding Box Computation, Axis-Aligned Bounding Box (AABB) Computation

## Overview
Computes the axis-aligned bounding box (center and half-widths) of a 2D Gaussian splat in pixel space, given its transformation matrix and a cutoff threshold [S1, unofficial][S2, unofficial]. It solves the problem of efficiently determining which rasterization tiles a Gaussian covers by defining the effective extent based on an opacity cutoff, avoiding the wasteful circular bounding boxes of earlier methods [S2, unofficial].

## How it works
**Inputs:**
- $T$: A $3 \times 3$ transformation matrix mapping the 2D Gaussian plane to pixel coordinates [S2, unofficial].
- `cutoff`: A float defining the sigma threshold for the bounding box [S2, unofficial].

**Outputs:**
- `point_image`: A 2D vector $(p_x, p_y)$ representing the center of the bounding box in pixel coordinates [S2, unofficial].
- `extent`: A 2D vector $(h_x, h_y)$ representing the half-widths of the bounding box in pixel coordinates [S2, unofficial].
- `success`: A boolean indicating if the computation was valid (`true`) or if the Gaussian is degenerate (`false`) [S1, unofficial][S2, unofficial].

**Data Structures:**
- $T$: Stored as a $3 \times 3$ matrix, accessed as three column vectors $T[0], T[1], T[2]$ [S2, unofficial].
- Vectors $t, f, p, h_0, h$ are 2D or 3D floating-point vectors [S1, unofficial][S2, unofficial].

**Steps:**
1. Define the vector $t = (c^2, c^2, -1.0)$, where $c$ is the `cutoff` parameter [S1, unofficial][S2, unofficial].
2. Compute the dot product $d = t \cdot (T[2] \circ T[2])$, where $\circ$ denotes element-wise multiplication and $T[2]$ is the third column of $T$ [S1, unofficial][S2, unofficial].
3. Check for degeneracy: If $d == 0.0$, return `false` [S1, unofficial][S2, unofficial]. This indicates the Gaussian plane is parallel to the view direction or singular [S2, unofficial].
4. Compute the vector $f = t / d$ [S1, unofficial][S2, unofficial].
5. Compute the center $p$:
   - $p_x = f \cdot (T[0] \circ T[2])$
   - $p_y = f \cdot (T[1] \circ T[2])$
   - $p = (p_x, p_y)$ [S1, unofficial][S2, unofficial].
6. Compute the intermediate extent squared $h_0$:
   - $h_{0x} = p_x^2 - f \cdot (T[0] \circ T[0])$ [S1, unofficial][S2, unofficial].
   - $h_{0y} = p_y^2 - f \cdot (T[1] \circ T[1])$ [S1, unofficial][S2, unofficial].
   - $h_0 = (h_{0x}, h_{0y})$ [S1, unofficial][S2, unofficial].
7. Compute the final extent $h$:
   - $h = \sqrt{\max(h_0, \epsilon)}$, where $\epsilon = (10^{-4}, 10^{-4})$ [S1, unofficial][S2, unofficial].
8. Set `point_image` = $p$, `extent` = $h$, and return `true` [S1, unofficial][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_aabb(T_cols, cutoff):
    """
    Computes the AABB for a 2D Gaussian splat.
    Args:
        T_cols: List of 3 column vectors [T0, T1, T2], each a tuple of 3 floats.
        cutoff: Cutoff threshold (default 3.0).
    Returns:
        (center, extent, success)
    """
    c_sq = cutoff * cutoff
    t = (c_sq, c_sq, -1.0)
    
    def elem_mul(a, b):
        return (a[0]*b[0], a[1]*b[1], a[2]*b[2])
        
    def dot(a, b):
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
        
    T2 = T_cols[2]
    d = dot(t, elem_mul(T2, T2))
    
    if d == 0.0:
        return (0.0, 0.0), (0.0, 0.0), False
        
    f = (t[0]/d, t[1]/d, t[2]/d)
    
    T0 = T_cols[0]
    T1 = T_cols[1]
    
    p_x = dot(f, elem_mul(T0, T2))
    p_y = dot(f, elem_mul(T1, T2))
    p = (p_x, p_y)
    
    h0_x = p_x**2 - dot(f, elem_mul(T0, T0))
    h0_y = p_y**2 - dot(f, elem_mul(T1, T1))
    
    eps = 1e-4
    h_x = (max(h0_x, eps))**0.5
    h_y = (max(h0_y, eps))**0.5
    h = (h_x, h_y)
    
    return p, h, True
```

**Parameters:**
- `cutoff`: Default 3.0 [S2, unofficial]. In TIGHTBBOX mode, calculated as $\sqrt{\max(9 + 2 \ln(\text{opacity}), 10^{-6})}$ [S2, unofficial].

**Edge Cases and Pitfalls:**
- If $d = 0.0$, the function returns `false` [S1, unofficial][S2, unofficial]. This occurs when the Gaussian plane is parallel to the view direction or the transformation is singular [S2, unofficial].
- Precision issues may result in negative values under the square root for $h_0$ [S1, unofficial][S2, unofficial]. A small epsilon ($10^{-4}$) is used to clamp these values [S1, unofficial][S2, unofficial].

## Subtopics

### [Ellipse Span Computation](25179-ellipse-span-computation.md)
Computes the tile span (bounding box in tile coordinates) for each Gaussian using an ellipse level set intersection method. It differs from its siblings by operating in discrete tile space and handling invalid Gaussians safely to prevent NaN/Inf. Choose it when tile-level rasterization culling is required.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [S2, unofficial]
- **Memory Complexity:** Not given in the sources. [S2, unofficial]
- **Measured Performance:** Not given in the sources. [S2, unofficial]
- **Scaling:** Not given in the sources. [S2, unofficial]
- **Strengths:** Provides a tight bounding box that adapts to the Gaussian's orientation and scale. The use of a cutoff threshold allows for efficient culling of low-opacity Gaussians [S2, unofficial].
- **Limitations:** The bounding box is axis-aligned, which may include some empty space if the Gaussian is rotated. However, it is tighter than the circular bounding box used in original 3DGS [S2, unofficial].
- **When to use:** Not given in the sources. [S2, unofficial]
- **When not to use:** If the Gaussian is degenerate ($d=0$), the method fails and returns false [S1, unofficial][S2, unofficial].

## Background
The method originates from the 3D Gaussian Splatting (3DGS) framework and its derivatives, specifically in the context of differentiable surfel rasterization [S1, unofficial][S2, unofficial]. It was introduced to improve the efficiency of rasterization by replacing the circular bounding box with a tighter axis-aligned bounding box derived from the Gaussian's covariance [S2, unofficial].

## Sources
[S1] XiaoXinyyx/diff_surfel_rasterization, https://github.com/XiaoXinyyx/diff_surfel_rasterization, fetched 2026-11-08 (unofficial)
[S2] Zhaoyibinn/diff-surfel-rasterization_study, https://github.com/Zhaoyibinn/diff-surfel-rasterization_study, fetched 2026-11-08 (unofficial)
