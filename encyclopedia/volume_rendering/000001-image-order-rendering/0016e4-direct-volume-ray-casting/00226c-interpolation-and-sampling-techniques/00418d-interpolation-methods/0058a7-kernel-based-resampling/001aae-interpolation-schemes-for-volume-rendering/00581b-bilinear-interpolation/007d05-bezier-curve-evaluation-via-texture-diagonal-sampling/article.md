# Bezier Curve Evaluation via Texture Diagonal Sampling

Also called: GPU Texture Sampler Bezier Curve Evaluation

## Overview
This method evaluates points on Bezier curves, surfaces, and volumes by storing control points in a multi-dimensional texture of size 2 on each axis and sampling along the diagonal $(t, t, \dots, t)$ [S1, unofficial]. It leverages the GPU's hardware linear interpolation to perform the hierarchical linear interpolation steps of the De Casteljau algorithm [S1, unofficial]. Unlike standard bilinear interpolation which estimates a value within a grid, this technique maps the recursive structure of polynomial evaluation directly to texture coordinate interpolation, allowing arbitrary polynomial degrees within floating-point limits using a fixed texture size of 2 per axis [S1, unofficial].

## How it works
**Inputs:**
- Control points $P_0, P_1, \dots, P_n$ for a degree $n$ Bezier curve [S1, unofficial].
- Parameter $t \in [0, 1]$ [S1, unofficial].

**Outputs:**
- Point $P(t)$ on the Bezier curve [S1, unofficial].

**Data Structures:**
The control points are stored in a single-channel texture (e.g., Red channel) of size $2 \times 2 \times \dots \times 2$ ($n$ dimensions) [S1, unofficial]. The layout maps the control points to the corners of the hypercube such that sampling along the diagonal yields the correct polynomial evaluation [S1, unofficial].
- **1D Texture (Linear, Degree 1):** Size $2 \times 1$ [S1, unofficial]. Stores $P_0$ at $u=0$ and $P_1$ at $u=1$ [S1, unofficial].
- **2D Texture (Quadratic, Degree 2):** Size $2 \times 2$ [S1, unofficial]. Stores $P_0$ at $(0,0)$, $P_1$ at $(1,0)$ and $(0,1)$, and $P_2$ at $(1,1)$ [S1, unofficial]. Note that $P_1$ is stored in two locations to facilitate the bilinear interpolation structure [S1, unofficial].
- **3D Texture (Cubic, Degree 3):** Size $2 \times 2 \times 2$ [S1, unofficial]. Stores 4 control points [S1, unofficial]. The layout ensures that trilinear interpolation along the diagonal $(t,t,t)$ computes the cubic Bezier point [S1, unofficial].
- **4D Texture (Quartic, Degree 4):** Size $2 \times 2 \times 2 \times 2$ [S1, unofficial]. Stores 5 control points [S1, unofficial]. Implemented as an interpolation between two 3D texture lookups [S1, unofficial].

**Numbered Steps:**
1. Initialize a single-channel texture of size $2^n$ with the control points placed at the appropriate corners of the $n$-dimensional hypercube [S1, unofficial].
2. For a desired curve parameter $t \in [0, 1]$, compute the texture coordinates $(t, t, \dots, t)$ [S1, unofficial].
3. Perform a hardware texture lookup at these coordinates with linear filtering enabled, as the method in hardware is the texture lookup [S1, unofficial].
4. The GPU hardware performs hierarchical linear interpolation across each dimension, which mathematically corresponds to the De Casteljau algorithm [S1, unofficial].

**Formulas:**
The hardware performs linear interpolation between two values $A$ (at $t=0$) and $B$ (at $t=1$) as:
$$ L(t) = (1-t)A + tB $$
For a 2D texture, bilinear interpolation at $(u,v)$ of values $A, B, C, D$ at corners $(0,0), (1,0), (0,1), (1,1)$ is:
$$ P(u,v) = (1-u)(1-v)A + u(1-v)B + (1-u)vC + uvD $$
This interpolates $A \to B$ and $C \to D$ by $u$, then the results by $v$ [S1, unofficial].
Setting $u=v=t$ and requiring the result to match the quadratic Bezier formula $P(t) = (1-t)^2 P_0 + 2t(1-t) P_1 + t^2 P_2$, we identify the texture values:
- $A = P_0$
- $B = P_1$
- $C = P_1$
- $D = P_2$
Substituting these into the bilinear equation yields:
$$ P(t,t) = (1-t)^2 P_0 + 2t(1-t) P_1 + t^2 P_2 $$
This confirms that sampling a 2D texture with control points arranged as $[P_0, P_1; P_1, P_2]$ along the diagonal $(t,t)$ produces the quadratic Bezier curve [S1, unofficial].
For higher dimensions, the process generalizes [S1, unofficial]. An $N$-dimensional texture lookup is defined as the linear interpolation between two $(N-1)$-dimensional texture lookups [S1, unofficial]. Sampling an $N$-dimensional texture of size 2 on each axis along the diagonal $(t, t, \dots, t)$ yields a degree $N$ Bezier curve [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_bezier_texture(control_points, t):
    """
    Evaluates a Bezier curve of degree n using diagonal texture sampling.
    Simulates the hierarchical linear interpolation performed by the GPU hardware.
    control_points: list of n+1 points (vectors/scalars).
    t: float in [0, 1].
    """
    n = len(control_points) - 1
    return hierarchical_sample(control_points, n, t)

def hierarchical_sample(points, dim, t):
    """
    Simulates an N-dimensional texture lookup along the diagonal.
    An N-dimensional lookup interpolates between two (N-1)-dimensional lookups.
    points: list of control points for the current sub-volume.
    dim: current dimension index (0 to n-1).
    t: parameter.
    """
    if dim == 0:
        # Base case: 1D texture lookup is simple linear interpolation
        return (1 - t) * points[0] + t * points[1]
    
    # Split points into two halves for the lower and upper (N-1)-dimensional sub-volumes
    mid = len(points) // 2
    lower_result = hierarchical_sample(points[:mid], dim - 1, t)
    upper_result = hierarchical_sample(points[mid:], dim - 1, t)
    
    # Interpolate between the two sub-volume results along the current dimension
    return (1 - t) * lower_result + t * upper_result
```

**Parameters:**
- Texture Size: $2$ on each axis [S1, unofficial].
- Channels: Single channel (e.g., Red) is sufficient for scalar or vector components processed separately [S1, unofficial].

**Edge Cases and Pitfalls:**
- **4D Texture Support:** 4D textures are not universally supported in standard OpenGL without extensions, though DirectX supports them [S1, unofficial].
- **Visualization:** 4D textures are difficult to visualize as they represent hierarchical interpolation of 3D volumes [S1, unofficial].
- **Precision:** The method supports all polynomials within the limitations of floating-point math [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample, as it relies on a single texture lookup (which internally performs $n$ linear interpolations for degree $n$) [S1, unofficial].
- **Memory Complexity:** $O(2^n)$ for degree $n$ [S1, unofficial]. The texture size is fixed at $2$ per axis, making it cache-friendly [S1, unofficial].
- **Strengths:** Leverages hardware interpolation, computationally inexpensive, flexible, supports all polynomials within floating-point limits [S1, unofficial].
- **Limitations:** Limited by texture dimensionality support (e.g., 4D+ may require extensions or be unsupported) [S1, unofficial].

## Background
This technique is an extension of the author's previous work on using GPU texture sampling for analytical surfaces and volumes [S1, unofficial]. It was published in a blog post in December 2016 [S1, unofficial]. The method connects the hierarchical interpolation of GPU texture samplers to the De Casteljau algorithm for Bezier curves [S1, unofficial].

## Sources
[S1] Evaluating Points on Surfaces and in Volumes Using the GPU Texture Sampler, http://blog.demofox.org/2016/12/16/analyticsurfacesvolumesgpu/, fetched 2026-11-06 (unofficial)
