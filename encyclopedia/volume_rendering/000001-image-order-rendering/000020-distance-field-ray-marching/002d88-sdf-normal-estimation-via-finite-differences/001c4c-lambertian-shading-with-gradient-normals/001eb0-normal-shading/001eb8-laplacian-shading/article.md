# Laplacian Shading


## Overview
Laplacian Shading visualizes the surface Laplacian of a Signed Distance Field (SDF) by normalizing it to $[-1, 1]$, flipping the sign, mapping to $[0, 1]$, and applying gamma correction [S1, unofficial]. It differs from [Normal Shading](1831-normal-shading.md), which visualizes first-order gradient components, by operating on the second-order derivative [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: The surface Laplacian value $\Delta$ at a given point [S1, unofficial].
- Output: A scalar color value in the range $[0, 1]$ [S1, unofficial].

**Data Structures:**
- The Laplacian $\Delta$ is a single scalar value per sample point [G].

**Steps:**
1. Compute the absolute maximum of the Laplacian values over the relevant domain to normalize the range, denoted $M = \max(|\Delta|)$ [S1, unofficial].
2. Normalize the Laplacian to $[-1, 1]$ by dividing by $M$ and negating: $v = -\frac{\Delta}{M}$ [S1, unofficial].
3. Map the range $[-1, 1]$ to $[0, 1]$ using the linear transformation: $u = \frac{v + 1}{2}$ [S1, unofficial].
4. Apply gamma correction with an exponent of $1/2.33$ to enhance contrast [S1, unofficial].
5. Clamp the final result to $[0, 1]$ [S1, unofficial].

**Formula:**
The visualization value $L_{vis}$ is calculated as:
$$ L_{vis} = \left( \frac{-\frac{\Delta}{\max(|\Delta|)} + 1}{2} \right)^{1/2.33} $$
The result is clamped to $[0, 1]$ [S1, unofficial].

**Parameters:**
- Gamma exponent: $1/2.33 \approx 0.429$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def laplacian_shading(surface_laplacian: float, max_abs_laplacian: float) -> float:
    normalized = -surface_laplacian / max_abs_laplacian
    mapped = (normalized + 1.0) / 2.0
    clamped = max(0.0, min(1.0, mapped))
    gamma = 1.0 / 2.33
    return clamped ** gamma
```

**Edge Cases and Pitfalls:**
- If $\max(|\Delta|)$ is zero, division by zero occurs; a small epsilon or fallback value should be used [G].
- The sign flip ensures positive Laplacians map to lower values and negative Laplacians map to higher values in the final $[0, 1]$ range [S1, unofficial].

## Subtopics

### General Gradient Shading
A shading method that uses the pre-image as input data to compute various gradient operators over depth coordinates using image processing hardware [S2].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample for the shading calculation itself, assuming the Laplacian and its maximum are pre-computed [G].
- **Memory Complexity:** $O(1)$ additional memory for the shading calculation [G].
- **Strengths:** Highlights geometric details and curvature changes that normal shading might miss; differentiable implementation allows optimization of scene parameters [S1, unofficial].
- **Limitations:** Requires computation of second-order derivatives, which can be noisy; the normalization step requires a global or local maximum, which may need additional passes or tracking [G].

## Background
Laplacian Shading is part of a collection of geometrically motivated shaders for ray marching on SDFs, implemented in a PyTorch-based repository [S1, unofficial]. The implementation is fully differentiable, allowing backpropagation through the rendering process to optimize scene parameters [S1, unofficial]. The repository also includes a constructive geometry system for building complex SDFs and an interactive first-person control system [S1, unofficial].

## Sources
[S1] kyle-rosa/ray_marching, https://github.com/kyle-rosa/ray_marching, fetched 2026-10-26 (unofficial)
[S2] Hardware Support for the Display and Manipulation of Binary Voxel Models, https://doi.org/10.2312/eggh/eggh88/103-117, fetched 2026-10-26
