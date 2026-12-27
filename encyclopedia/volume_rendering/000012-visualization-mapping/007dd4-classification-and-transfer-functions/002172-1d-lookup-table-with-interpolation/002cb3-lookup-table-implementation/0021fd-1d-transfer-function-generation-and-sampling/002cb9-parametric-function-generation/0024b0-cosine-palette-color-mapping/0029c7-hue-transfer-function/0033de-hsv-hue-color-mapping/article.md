# HSV Hue Color Mapping

Also called: Scalar to Hue Mapping

## Overview
HSV Hue Color Mapping is a technique for visualizing a scalar field by mapping its values exclusively to the hue channel of the HSV (Hue, Saturation, Value) color model, while keeping saturation and value constant [S1, S2]. This approach solves the problem of lighting interference in color visualization, because lighting affects saturation and value, and mapping data to those channels can distort the perceived data relationship [S1, S2]. By restricting the mapping to hue, the color remains invertible even when lighting is applied, allowing the user to distinguish data values independently of illumination effects [S1, S2]. It is particularly useful for visualizing a second scalar field on an isosurface extracted from a first scalar field, or for encoding vector field properties like direction and magnitude on streamlines [S1, S2].

## How it works
**Inputs:**
- Scalar field values $v$ with range $[v_{min}, v_{max}]$ [S1, S2].
- Target hue range $[H_{min}, H_{max}]$ [S1, S2].
- Constant saturation $S$ and value $V$ [S1, S2].

**Outputs:**
- RGB color values $(R, G, B)$ [G].

**Data Structures:**
- Not given in the sources. The method processes scalar values defined on the geometry of interest, such as tetrahedral meshes, isosurfaces, or streamlines [S1, S2].

**Steps:**
1. **Linear Mapping:** Map the scalar value $v \in [v_{min}, v_{max}]$ to a hue $H \in [H_{min}, H_{max}]$ using a linear function [S1, S2]:
   $$ H = H_{min} + \frac{v - v_{min}}{v_{max} - v_{min}} (H_{max} - H_{min}) $$
   where $H$ is the resulting hue in the target range [S1, S2].
2. **Emphasizing (Optional):** If a specific value $v_d \in [v_{min}, v_{max}]$ needs emphasis, adjust the mapping function to provide a wider color spectrum (larger hue interval) for values close to $v_d$ [S1, S2].
3. **Vector Field Mapping (Optional):** For streamlines, map hue based on flow direction (inflow or outflow) and magnitude [S1].
4. **Color Conversion:** Convert the resulting HSV triplet $(H, S, V)$ to RGB for rendering [G].

**Parameters:**
- $S$ and $V$: Constant values, typically high to ensure visibility, but adjustable for lighting effects [S1, S2].
- $H_{min}, H_{max}$: Define the hue range. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Boundary Conditions:** Ensure $v$ is clamped to $[v_{min}, v_{max}]$ before mapping to avoid out-of-range hues [G].
- **Hue Wrap-around:** If $H_{min} \neq 0$ and $H_{max} \neq 360$, the hue range is a segment of the color wheel. Discontinuities may appear if the mapping crosses the $0/360$ boundary unless handled explicitly [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hsv_hue_mapping(v, v_min, v_max, h_min, h_max, s, v_val):
    """
    Map scalar value v to RGB using HSV hue mapping.
    
    Args:
        v: Scalar value to map.
        v_min: Minimum value of the scalar field.
        v_max: Maximum value of the scalar field.
        h_min: Minimum hue value (degrees).
        h_max: Maximum hue value (degrees).
        s: Constant saturation (0-1).
        v_val: Constant value (0-1).
        
    Returns:
        RGB tuple (R, G, B) with values in [0, 1].
    """
    # Clamp v to [v_min, v_max]
    v_clamped = max(v_min, min(v_max, v))
    
    # Linear mapping to hue
    if v_max == v_min:
        h = h_min
    else:
        h = h_min + (v_clamped - v_min) / (v_max - v_min) * (h_max - h_min)
        
    # Note: The sources describe an "emphasizing" mapping that provides a wider 
    # color spectrum near a target value vd, but do not provide the exact formula [S1, S2].
        
    # Convert HSV to RGB
    r, g, b = hsv_to_rgb(h, s, v_val)
    
    return (r, g, b)

def hsv_to_rgb(h, s, v):
    """
    Convert HSV to RGB.
    H in degrees [0, 360], S and V in [0, 1].
    """
    h = h % 360
    c = v * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = v - c
    
    if 0 <= h < 60:
        r, g, b = c, x, 0
    elif 60 <= h < 120:
        r, g, b = x, c, 0
    elif 120 <= h < 180:
        r, g, b = 0, c, x
    elif 180 <= h < 240:
        r, g, b = 0, x, c
    elif 240 <= h < 300:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x
        
    return (r + m, g + m, b + m)
```

## Subtopics

### Hue-Based Uncertainty Visualization
A technique for visualizing uncertainty in isosurface rendering by mapping the error magnitude to the hue channel of the HSL (or HSV) color space, while keeping saturation and brightness constant [S3]. Low uncertainty is mapped to 144 degrees (green) and high uncertainty to 0 degrees (red) [S3]. This method is faster than texture-based error visualization because it does not double the number of polygons rendered [S3]. On a dual processor 800MHz Mac OS X machine with a GeForce 3 graphics card, it achieved 136.1 FPS for a $32^3$ dataset, 31.5 FPS for a $64^3$ dataset, and 6.5 FPS for a $128^3$ dataset [S3].

## Operating characteristics
- **Performance:** The hue-based method is significantly faster than texture-based error visualization, roughly doubling the frame rate, because it avoids rendering additional polygons [S3].
- **Strengths:** Lighting-invariant color perception; invertible mapping; simple implementation [S1, S2].
- **Limitations:** Limited to scalar fields; hue perception can be non-uniform to human eyes [G].
- **When to Use:** When visualizing a second scalar field on an isosurface extracted from a first scalar field, or when encoding vector field direction and magnitude on streamlines [S1, S2].

## Background
The method was introduced for visualizing two scalar fields simultaneously, where one defines an isosurface and the other is mapped to hue for coloring [S1, S2]. It addresses the limitations of direct RGB mapping where lighting distorts saturation and value [S1, S2]. The technique is applicable to regular and irregular tetrahedral meshes [S1]. It has been used for visualizing vector fields on isosurfaces and for uncertainty visualization in isosurface rendering [S1, S3].

## Sources
[S1] Adaptive Multi-Valued Volume Data Visualization using Data-Dependent Error Metrics, https://doi.org/10.2316/journal.205.2005.2.205-4291, fetched 2026-10-26
[S2] Adaptive Multi-valued Volume Data Visualization Using ..., https://web.cs.ucdavis.edu/~hamann/GrayLinsenHamannJoy2003.pdf, fetched 2026-10-27
[S3] Uncertainty Visualization Methods in Isosurface Rendering, https://doi.org/10.2312/egs.20031054, fetched 2026-10-26
