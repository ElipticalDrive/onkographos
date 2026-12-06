# Linear SDF Blend

Also called: Shape Blending, Linear Interpolation of SDFs

## Overview
Linear SDF Blend creates a morphing transition between two signed distance functions (SDFs) by interpolating their distance values directly. Unlike boolean operators like [SDF Smooth Union](1817-sdf-smooth-union.md) which approximate the union with a specific radius $r$, this method allows for arbitrary interpolation between shapes, controlled by a blend factor. It is distinct from [Smoothstep SDF Blend](#smoothstep-sdf-blend) in that the blend factor is a constant parameter rather than a spatial function of the query point.

## How it works
**Inputs:**
- $d_1$: Signed distance to the first primitive surface.
- $d_2$: Signed distance to the second primitive surface.
- $a$: Blend factor, a scalar in the range $[0, 1]$.

**Outputs:**
- $d_{blend}$: The resulting signed distance value.

**Data Structures:**
- Scalars $d_1, d_2, a, d_{blend}$ are typically 32-bit floats.

**Steps:**
1. Evaluate the signed distance $d_1$ from the query point to the first primitive.
2. Evaluate the signed distance $d_2$ from the query point to the second primitive.
3. Compute the blended distance using the linear interpolation formula:
   $$d_{blend} = a \cdot d_1 + (1 - a) \cdot d_2$$
4. Return $d_{blend}$.

**Parameters:**
- $a$: The blend factor. $a=0$ yields the first shape, $a=1$ yields the second shape. Typical values depend on the animation or morphing requirement.

**Edge Cases and Pitfalls:**
- **Lipschitz Continuity:** As with all combination operators, if the gradients of the two input SDFs differ by more than 30 degrees or if surfaces are parallel and close, the resulting field may violate Lipschitz continuity, causing ray marching artifacts [S1, unofficial][S2, unofficial].
- **Signed Distance Semantics:** Linear blending of signed distances does not strictly preserve the geometric meaning of "distance to surface" in the blended region. The resulting field is an approximation suitable for visual morphing but may not represent a true Euclidean distance field [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_sdf_blend(d1: float, d2: float, a: float) -> float:
    """
    Linearly interpolate between two signed distance values.
    
    Args:
        d1: Distance to the first primitive.
        d2: Distance to the second primitive.
        a: Blend factor in [0, 1].
        
    Returns:
        Blended distance value.
    """
    return a * d1 + (1.0 - a) * d2
```

## Subtopics

### Smoothstep SDF Blend
A variant where the blend factor $s$ is determined by the spatial position of the query point relative to the origin, rather than being a constant. It uses a smoothstep function to create a spatially varying transition zone. The blend factor is calculated as $s = \text{smoothstep}(0.0, 1.0, \|p\|)$, where $p$ is the query point. The distance is interpolated as $d = (1-s) \cdot d_1 + s \cdot d_2$. This method returns a vector containing the distance and a primitive identifier (e.g., `vec2(d, 1)`). The blend region is fixed between distance 0.0 and 1.0 from the origin [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per query point, identical to evaluating a single SDF.
- **Memory Complexity:** $O(1)$, requiring only the storage of the blend factor.
- **Strengths:** Simple to implement; allows for smooth morphing animations between arbitrary shapes.
- **Limitations:** Does not produce a true distance field in the blend region; geometric accuracy is lower than boolean operators like Smooth Union for creating solid combined shapes. Not suitable for physics or collision detection where precise distance metrics are required.

## Background
The technique is described in Alan Zucconi's tutorial on Signed Distance Functions, where it is referred to as "Shape Blending" [S1, unofficial]. It draws a direct analogy to alpha blending in color compositing, applying the same linear interpolation logic to scalar distance values. It is presented as an alternative to exponential smoothing (Smooth Minimum) for blending shapes [S1, unofficial].

## Sources
[S1] Volumetric Rendering: Signed Distance Functions - Alan Zucconi, https://www.alanzucconi.com/2016/07/01/signed-distance-functions/, fetched 2026-10-28 (unofficial)
[S2] 8 – Raymarching: Primitive Blending, http://www.geeks3d.com/20130524/building-worlds-with-distance-functions-in-glsl-raymarching-glslhacker-tutorial-opengl/8/, fetched 2026-10-26 (unofficial)
