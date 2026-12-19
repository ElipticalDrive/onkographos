# Linear SDF Blend

Also called: Shape Blending

## Overview
Linear SDF Blend interpolates between two signed distance functions (SDFs) to create a morphing transition between shapes [S1, unofficial]. It is distinct from [Smoothstep SDF Blend](#smoothstep-sdf-blend) in that the blend factor is a constant parameter rather than a spatial function of the query point [S1, unofficial][S2, unofficial].

## How it works
**Inputs:**
- $d_1$: Signed distance to the first primitive surface.
- $d_2$: Signed distance to the second primitive surface.
- $a$: Blend factor, a scalar in the range $[0, 1]$.

**Outputs:**
- $d_{blend}$: The resulting signed distance value.

**Data Structures:**
- Scalars $d_1, d_2, a, d_{blend}$ are typically 32-bit floats [G].

**Steps:**
1. Evaluate the signed distance $d_1$ from the query point to the first primitive [G].
2. Evaluate the signed distance $d_2$ from the query point to the second primitive [G].
3. Compute the blended distance using the linear interpolation formula:
   $$d_{blend} = a \cdot d_1 + (1 - a) \cdot d_2$$
4. Return $d_{blend}$ [G].

**Parameters:**
- $a$: The blend factor. $a=0$ yields the first shape, $a=1$ yields the second shape [S1, unofficial]. Typical values depend on the animation or morphing requirement [G].

**Edge Cases and Pitfalls:**
- Linear blending of signed distances does not strictly preserve the geometric meaning of "distance to surface" in the blended region [G]. The resulting field is an approximation suitable for visual morphing but may not represent a true Euclidean distance field [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_sdf_blend(d1: float, d2: float, a: float) -> float:
    """Linearly interpolate between two signed distance values."""
    return a * d1 + (1.0 - a) * d2
```

## Subtopics

### Smoothstep SDF Blend
A variant where the blend factor $s$ is determined by the spatial position of the query point relative to the origin, rather than being a constant [S2, unofficial]. It uses a smoothstep function to create a spatially varying transition zone [S2, unofficial]. The blend factor is calculated as $s = \text{smoothstep}(0.0, 1.0, \|p\|)$, where $p$ is the query point [S2, unofficial]. The distance is interpolated as $d = (1-s) \cdot d_1 + s \cdot d_2$ [S2, unofficial]. This method returns a vector containing the distance and a primitive identifier (e.g., `vec2(d, 1)`) [S2, unofficial]. The blend region is fixed between distance 0.0 and 1.0 from the origin [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per query point, identical to evaluating a single SDF [G].
- **Memory Complexity:** $O(1)$, requiring only the storage of the blend factor [G].
- **Strengths:** Simple to implement; allows for smooth morphing animations between arbitrary shapes [G].
- **Limitations:** Does not produce a true distance field in the blend region; geometric accuracy is lower than boolean operators like Smooth Union for creating solid combined shapes [G]. Not suitable for physics or collision detection where precise distance metrics are required [G].

## Background
The technique is described in Alan Zucconi's tutorial on Signed Distance Functions, where it is referred to as "Shape Blending" [S1, unofficial]. It draws a direct analogy to alpha blending in color compositing, applying the same linear interpolation logic to scalar distance values [S1, unofficial].

## Sources
[S1] Volumetric Rendering: Signed Distance Functions - Alan Zucconi, https://www.alanzucconi.com/2016/07/01/signed-distance-functions/, fetched 2026-10-28 (unofficial)
[S2] 8 – Raymarching: Primitive Blending, http://www.geeks3d.com/20130524/building-worlds-with-distance-functions-in-glsl-raymarching-glslhacker-tutorial-opengl/8/, fetched 2026-10-26 (unofficial)
