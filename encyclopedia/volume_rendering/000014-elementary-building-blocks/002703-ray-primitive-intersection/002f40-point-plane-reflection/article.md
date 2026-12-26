# Point-Plane Reflection

Also called: Reflect Point Across Plane, Space Reflection

## Overview
Point-Plane Reflection computes the mirror image of a point $\mathbf{p}$ across a plane defined by a normal vector $\mathbf{n}$ and a scalar offset $c$ [S1, unofficial]. It solves the geometric problem of spatial symmetry by modifying the point in place and returning the sign of the distance to the plane [S1, unofficial]. It is distinguished from sibling methods like [Implicit Surface and SDF Intersection](2795-implicit-surface-and-sdf-intersection.md) by its deterministic, closed-form nature and lack of iterative search, and from [Mirror](14093-mirror.md) by operating on single points rather than volumetric data [G].

## How it works
**Inputs and Outputs**
- Input: Point $\mathbf{p}$ (3D vector), Plane normal $\mathbf{n}$ (normalized 3D vector), Plane offset $c$ (scalar) [S1, unofficial].
- Output: Modified $\mathbf{p}$ (reflected if behind plane), sign of the signed distance $t$ [S1, unofficial].

**Data Structures**
- $\mathbf{p}$: `float3` or equivalent [G].
- $\mathbf{n}$: `float3`, assumed normalized ($\|\mathbf{n}\| = 1$) [G].
- $c$: `float` [G].

**Steps**
1. Compute the signed distance $t$ from $\mathbf{p}$ to the plane:
   $$t = \mathbf{p} \cdot \mathbf{n} + c$$
2. If $t < 0$ (point is behind the plane relative to the normal), reflect $\mathbf{p}$ in place:
   $$\mathbf{p} \leftarrow \mathbf{p} - 2t\mathbf{n}$$
3. Return $\text{sign}(t)$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def point_plane_reflection(p: Vector3, n: Vector3, c: float) -> float:
    """
    Reflects point p across the plane defined by normal n and offset c.
    Assumes n is normalized.
    Returns the sign of the signed distance t.
    """
    # Compute signed distance
    t = dot(p, n) + c
    
    # Reflect if behind the plane
    if t < 0.0:
        p = p - 2.0 * t * n
        
    return 1.0 if t >= 0.0 else -1.0
```

**Parameters**
- $\mathbf{n}$: Must be normalized. If $\|\mathbf{n}\| \neq 1$, the distance $t$ is scaled, leading to incorrect reflection magnitude [G].
- $c$: The distance from the origin to the plane along the normal [G].

**Edge Cases and Pitfalls**
- **Unnormalized Normal**: If $\|\mathbf{n}\| \neq 1$, the distance $t$ is scaled, leading to incorrect reflection magnitude [G].
- **Precision**: For points very close to the plane ($t \approx 0$), floating-point errors may cause jitter if the reflection is applied unnecessarily. The condition $t < 0$ handles this, but strict equality checks are discouraged [G].
- **In-place Modification**: The method modifies $\mathbf{p}$ directly. If the original point is needed, it must be copied before calling [G].

## Subtopics

### [Image Method for Specular Reflection](7354-image-method-for-specular-reflection.md)
Uses point-plane reflection to find specular hit points on planar surfaces by mirroring the receiver. Deterministic and closed-form, unlike iterative angle search methods.

### [Mirror](14093-mirror.md)
Extends point-plane reflection to volumetric data, copying material values across a reflection plane to exploit symmetry in structures like the human body.

## Operating characteristics
- **Time Complexity**: $O(1)$. Constant number of arithmetic operations (dot product, multiplication, addition, conditional) [G].
- **Memory Complexity**: $O(1)$. No additional memory allocation required [G].
- **Strengths**: Extremely fast, numerically stable for normalized inputs, no iteration required [G].
- **Limitations**: Only works for planar surfaces. Cannot handle curved or complex geometries directly [G].
- **When to use**: When symmetry across a plane is needed, or as a building block for specular reflection calculations on planar mirrors [G].
- **When not to use**: For non-planar surfaces or when the original point must be preserved without copying [G].

## Background
The method is a fundamental geometric primitive used in computer graphics for symmetry operations and specular reflection calculations [G].

## Sources
[S1] tdhooper/glsl-marching-cubes, https://github.com/tdhooper/glsl-marching-cubes, fetched 2026-10-26 (unofficial)
