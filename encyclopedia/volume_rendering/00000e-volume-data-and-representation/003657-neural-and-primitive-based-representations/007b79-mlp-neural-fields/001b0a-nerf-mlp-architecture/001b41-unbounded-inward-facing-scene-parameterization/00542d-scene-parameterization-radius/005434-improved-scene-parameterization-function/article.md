# Improved Scene Parameterization Function
Also called: Bounded scene parameterization

## Overview
The Improved Scene Parameterization Function constrains long-range street view sequences into a bounded range before position encoding, avoiding the heavy range compression of close objects inherent in Normalized Device Coordinates (NDC) [S1, unofficial]. It sets apart from its parent [Scene Parameterization Radius](15160-scene-parameterization-radius.md) by explicitly defining a piecewise contraction function tailored for handling complicated ego-car motions and challenging camera settings where standard NDC fails [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: 3D point coordinates $\mathbf{x} \in \mathbb{R}^3$ and a radius parameter $r$ [S1, unofficial].
- Output: Transformed coordinates $\mathbf{x}' \in \mathbb{R}^3$ [S1, unofficial].

**Data Structures:**
- The method applies directly to coordinate vectors without auxiliary data structures [G].

**Parameters:**
- $r$: Radius parameter deciding the mapping boundary. Typical value: 3, used for background street scenes [S1, unofficial].

**Steps:**
1. Compute the Euclidean norm $\|\mathbf{x}\|$ of the input point [G].
2. Apply the piecewise mapping function $f(\mathbf{x})$ based on the threshold $r$: if $\|\mathbf{x}\| \le r$, scale linearly as $\mathbf{x}' = \mathbf{x}/r$; if $\|\mathbf{x}\| > r$, scale inversely with distance as $\mathbf{x}' = (2-r)\mathbf{x}/\|\mathbf{x}\|$ [S1, unofficial].
3. Pass the resulting $\mathbf{x}'$ to the position encoding module [S1, unofficial].
4. Use frustum sampling from Mip-NeRF, sampling along rays evenly in a log scale to allocate more points near the near plane [S1, unofficial].

**Formula:**
The transformation function is defined as [S1, unofficial]:
$$
f(\mathbf{x}) = 
\begin{cases} 
\frac{\mathbf{x}}{r}, & \text{if } \|\mathbf{x}\| \le r \\
\frac{(2-r)\mathbf{x}}{\|\mathbf{x}\|}, & \text{otherwise}
\end{cases}
$$

**Edge Cases and Pitfalls:**
- The mapping is independent of far bounds, which avoids heavy range compression of close objects [S1, unofficial].
- Standard NDC fails in scenes with complicated ego-car motions and challenging camera settings [S1, unofficial].
- The function is undefined at $\mathbf{x}=\mathbf{0}$ due to division by the norm; implementations typically clamp or return a zero vector [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def improved_scene_parameterization(x, r):
    """
    Applies the improved scene parameterization function.
    
    Args:
        x: List or tuple of 3 floats [x, y, z] representing the 3D point.
        r: Float, radius parameter for the mapping boundary.
        
    Returns:
        List of 3 floats representing the transformed point x'.
    """
    norm_x = math.sqrt(x[0]**2 + x[1]**2 + x[2]**2)
    
    if norm_x == 0:
        return [0.0, 0.0, 0.0]

    if norm_x <= r:
        inv_r = 1.0 / r
        return [x[0] * inv_r, x[1] * inv_r, x[2] * inv_r]
    else:
        factor = (2.0 - r) / norm_x
        return [x[0] * factor, x[1] * factor, x[2] * factor]
```

## Subtopics

### [Parameterized Occupancy Fields](21203-parameterized-occupancy-fields.md)
A coordinate transformation method contracting infinite 3D space into a bounded occupancy field for LiDAR-free 3D occupancy prediction. It differs by explicitly defining piecewise contraction with adjustable ROI proportions and derivative continuity constraints for 3D voxel grid generation, rather than just position encoding for neural fields.

## Operating characteristics
- **Strengths:** Avoids heavy range compression of close objects, providing more details in rendering close objects controlled by $r$ [S1, unofficial]. It is robust against complicated ego-car motions and challenging camera settings where NDC fails [S1, unofficial].
- **Limitations:** Not given in the sources.
- **When to use:** Suitable for unbounded street view sequences with significant ego-motion and varying camera settings [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
The method was introduced in S-NeRF: Neural Radiance Fields for Street Views [S1, unofficial]. It improves upon the scene parameterization function used in Barron et al. (2022) and addresses the failures of Normalized Device Coordinates (NDC) in specific street view contexts [S1, unofficial].

## Sources
[S1] S-NeRF: Neural Radiance Fields for Street Views, https://doi.org/10.48550/arxiv.2303.00749, fetched 2026-10-29 (unofficial)
