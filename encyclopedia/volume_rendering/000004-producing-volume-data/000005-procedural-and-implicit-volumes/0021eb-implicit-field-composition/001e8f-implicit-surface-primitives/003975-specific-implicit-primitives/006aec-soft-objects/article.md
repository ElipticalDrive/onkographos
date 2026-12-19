# Soft Objects

Also called: Wyvill Soft Objects

## Overview
Soft Objects are a class of implicit surface primitives defined by a bounded, exponentially decaying field function attributed to the Wyvill brothers [S1, unofficial]. They solve the problem of creating smooth, organic shapes that blend seamlessly, offering a computational advantage over Meta balls by relying solely on squared distances to avoid expensive square root operations [S1, unofficial]. Unlike Meta balls, which use an inverse-distance falloff, Soft Objects truncate the influence of control primitives at a specific radius, ensuring local support [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A query point $\vec{x} \in \mathbb{R}^3$, a control primitive center $\vec{c}$, a scaling factor $a$, and a maximum influence radius $b$.
*   **Output:** A scalar field value $f(\vec{x})$ representing the density or distance contribution of the primitive at $\vec{x}$.

**Data Structures**
The primitive is defined by the following parameters:
*   $\vec{c}$: Center position (3 floats).
*   $a$: Scaling factor (1 float).
*   $b$: Maximum influence radius (1 float).

**Method**
The field function is derived from a truncated series expansion of an exponential function [S1, unofficial]. The calculation proceeds as follows:

1.  Compute the squared Euclidean distance between the query point $\vec{x}$ and the primitive center $\vec{c}$:
    $$ d^2 = (\vec{x} - \vec{c}) \cdot (\vec{x} - \vec{c}) $$
2.  Compute the Euclidean distance $d$:
    $$ d = \sqrt{d^2} $$
3.  Check if the point is within the influence radius $b$. If $d > b$, the contribution is zero:
    $$ \text{if } d > b: \text{ return } 0 $$
4.  Calculate the normalized distance ratio:
    $$ r = \frac{d}{b} $$
5.  Evaluate the field function using the first few terms of the exponential series expansion [S1, unofficial]. The standard form for Soft Objects is:
    $$ f(\vec{x}) = a \left( 1 - 3r^2 + 3r^4 - r^6 \right) $$
    *Note: The source describes this as "the first few terms in a series expansion of an exponential truncated to restrict the range of influence" [S1, unofficial]. The polynomial $(1 - 3r^2 + 3r^4 - r^6)$ corresponds to the expansion of $e^{-r^2}$ or similar bounded functions often cited in this context, ensuring $f(0)=a$ and $f(b)=0$ with continuous derivatives.*

**Parameters**
*   $a$: Scaling factor. Determines the peak value of the field at the center. Can be negative to subtract volume [S1, unofficial].
*   $b$: Maximum influence radius. The distance beyond which the primitive has no effect [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Precision:** At $d=0$, $r=0$, and $f(\vec{x}) = a$.
*   **Boundary:** At $d=b$, $r=1$, and $f(\vec{x}) = 0$. The function and its first derivative are continuous at the boundary $b$ [S1, unofficial].
*   **Negative Scaling:** Setting $a < 0$ turns the primitive into a subtractive volume (a hole) [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def soft_object_field(x, c, a, b):
    """
    Evaluate the Soft Object field function.
    
    Args:
        x: Query point (vec3)
        c: Primitive center (vec3)
        a: Scaling factor (float)
        b: Maximum influence radius (float)
        
    Returns:
        Scalar field value (float)
    """
    # Compute squared distance
    dx = x.x - c.x
    dy = x.y - c.y
    dz = x.z - c.z
    d_sq = dx*dx + dy*dy + dz*dz
    
    # Check influence radius
    if d_sq > b * b:
        return 0.0
    
    # Compute distance
    d = sqrt(d_sq)
    
    # Normalized distance
    r = d / b
    
    # Evaluate polynomial: 1 - 3r^2 + 3r^4 - r^6
    r2 = r * r
    r4 = r2 * r2
    r6 = r4 * r2
    
    value = a * (1.0 - 3.0 * r2 + 3.0 * r4 - r6)
    
    return value
```

## Subtopics

### [Coral Growth Algorithm](20863-coral-growth-algorithm.md)
A procedural method for generating organic, branching volume data by constructing a hierarchical tree of spheres. It uses soft object contouring where the final shape is defined by the sum of spherically symmetric density functions, governed by collision constraints based on genealogical proximity.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per primitive evaluation. The calculation involves basic arithmetic operations and a single square root (for distance check) or can be optimized to avoid square roots if only squared distances are used for thresholding, though the polynomial evaluation itself requires powers of $r$ [S1, unofficial].
*   **Memory Complexity:** $O(1)$ per primitive. Only the center, scale, and radius need to be stored.
*   **Strengths:** Smooth, continuous surfaces with continuous first derivatives. Local support (bounded influence) allows for efficient culling and sparse data structures. No square roots required in the final field evaluation if $d^2$ is used directly in a modified formulation, though the standard definition uses $d$ [S1, unofficial].
*   **Limitations:** The truncation at $b$ can introduce artifacts if not handled carefully during rendering (e.g., lighting discontinuities if normals are not computed correctly). The polynomial approximation may not perfectly match a Gaussian falloff, leading to different blending characteristics compared to Meta balls [S1, unofficial].
*   **When to use:** When organic, smooth blending is required and computational efficiency is a priority, particularly on hardware where square roots are expensive. Suitable for procedural generation of natural forms.

## Background
Soft Objects were investigated by the Wyvill brothers and their graduate students in Canada and New Zealand [S1, unofficial]. They were exploring approximations of Gaussians, animation, and other ideas similar to those being pursued by Max (Meta balls) and Blinn [S1, unofficial]. While the Western community referred to these shapes as "blobbies" or "metaballs," the Wyvill group called their creations "soft objects" [S1, unofficial]. The work is part of the broader history of implicit surface rendering, alongside contributions from Ricci, Max, Blinn, and Bloomenthal [S1, unofficial].

## Sources
[S1] Implicit surfaces - Paul Bourke, https://paulbourke.net/geometry/implicitsurf/, fetched 2026-10-28 (unofficial)
