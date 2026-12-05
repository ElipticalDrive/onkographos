# Backprojection via Shepard's Interpolation

Also called: Scale Field Construction, Wendland Polynomial Interpolation

## Overview
This method constructs a continuous scale field $S(\mathbf{x})$ from a discrete set of Laplacian of Gaussian (LoG) extrema by interpolating representative scales using basis functions, enabling smooth size-based transfer functions in volume rendering [S1, unofficial]. It distinguishes itself from local descriptors that decrease away from extrema by providing a continuous representation, and from simple maximum blending by allowing weighted averaging, though it requires a visibility test to prevent scale bleeding from large features into small embedded ones [S1, unofficial].

## How it works
**Inputs:** A discrete set of LoG extrema $N = \{(\mathbf{x}_i, t_i)\}$, where $\mathbf{x}_i$ is the spatial position and $t_i$ is the representative scale at that location, and a support parameter multiplier $k$ (typically 1) [S1, unofficial].
**Outputs:** A continuous scalar field $S(\mathbf{x})$ representing the interpolated scale at any point $\mathbf{x}$ in the volume [S1, unofficial].

**Data Structures:**
*   $N$: List of tuples $(\mathbf{x}_i, t_i)$ with $\mathbf{x}_i \in \mathbb{R}^3$ and $t_i \in \mathbb{R}^+$ [S1, unofficial].

**Parameters:**
*   $k$: Multiplier for local support, typically $1$ [S1, unofficial].
*   $h_i$: Local support radius for extremum $i$, defined as $h_i = k \cdot t_i$ [S1, unofficial].

**Formulas:**
The scale field is computed using Shepard's interpolation:
$$ S(\mathbf{x}) = \sum_{\mathbf{x}_i \in N} \Theta(\|\mathbf{x} - \mathbf{x}_i\|) t_i $$
where $\Theta(d)$ is the basis function [S1, unofficial]. The method uses the fourth-degree Wendland polynomial with compact support:
$$ \Theta(d) = \left( \left[ 1 - \frac{d}{h} \right]_0^1 \right)^4 \left( 4\frac{d}{h} + 1 \right) $$
Here, $[u]_0^1$ is the clamping function $\max(0, \min(1, u))$ [S1, unofficial]. The parameter $h$ controls the local support; increasing $h$ increases overlap and smoothness but reduces distinction between different scales [S1, unofficial].

**Alternative Blending:**
To prioritize larger features and avoid smoothing away scale variation, the maximum operator can be used instead of summation:
$$ S(\mathbf{x}) = \max_{\mathbf{x}_i \in N} \{ \Theta(\|\mathbf{x} - \mathbf{x}_i\|) t_i \} $$
This variant is useful when large features must dominate the scale assignment [S1, unofficial].

**Pitfalls and Edge Cases:**
*   **Scale Bleeding:** A small feature embedded within the support radius of a large feature may inherit the large scale due to the weighted sum [S1, unofficial]. This is mitigated by a visibility test that modulates the weight $\Theta$ based on occlusion [S1, unofficial].
*   **Precision:** The clamping function $[ \cdot ]_0^1$ ensures $\Theta(d) = 0$ for $d \ge h$, providing compact support and computational efficiency [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clamp(value, min_val, max_val):
    """Clamps value between min_val and max_val."""
    if value < min_val:
        return min_val
    if value > max_val:
        return max_val
    return value

def wendland_basis(d, h):
    """
    Computes the fourth-degree Wendland polynomial basis function.
    d: distance from the extremum.
    h: local support radius.
    """
    if h <= 0:
        return 0.0
    ratio = d / h
    clamped = clamp(1.0 - ratio, 0.0, 1.0)
    return (clamped ** 4) * (4.0 * ratio + 1.0)

def distance(p1, p2):
    """Euclidean distance between two 3D points."""
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)**0.5

def backproject_shepard(extrema, query_point, k=1.0, use_max=False):
    """
    Computes the interpolated scale S(x) at query_point.
    extrema: List of tuples (x_i, t_i).
    query_point: The 3D position x where scale is evaluated.
    k: Multiplier for support radius.
    use_max: If True, use maximum blending; otherwise, use weighted sum.
    """
    if use_max:
        max_val = -float('inf')
        for (x_i, t_i) in extrema:
            dist = distance(query_point, x_i)
            h = k * t_i
            weight = wendland_basis(dist, h)
            val = weight * t_i
            if val > max_val:
                max_val = val
        return max_val if max_val != -float('inf') else 0.0
    else:
        total_scale = 0.0
        for (x_i, t_i) in extrema:
            dist = distance(query_point, x_i)
            h = k * t_i
            weight = wendland_basis(dist, h)
            # Visibility test modulates weight based on occlusion; 
            # implementation details not provided in sources [S1, unofficial].
            total_scale += weight * t_i
        return total_scale
```

## Subtopics

### [Scale-space Backprojection with Visibility Test](21330-scale-space-backprojection-with-visibility-test.md)
Constructs a continuous scale field from LoG extrema using Shepard interpolation but adds a visibility test to modulate weights, preventing small features from inheriting scales from larger occluding blobs. Choose this when accurate scale representation for embedded structures is critical.

## Operating characteristics
*   **Time Complexity:** $O(N)$ per query point, where $N$ is the number of extrema [G].
*   **Memory Complexity:** $O(N)$ to store the discrete extrema list [G].
*   **Performance:** The method can be implemented in the GPU using hardware-supported blending methods [S1, unofficial].
*   **Strengths:** Provides a continuous representation of size and allows for smooth transfer functions [S1, unofficial].
*   **Limitations:** Prone to scale bleeding without additional visibility tests [S1, unofficial].
*   **When to use:** When a smooth, continuous scale field is needed for size-based transfer functions [G].
*   **When not to use:** When compact support without overlap is required, or when occlusion-aware scale assignment is critical without auxiliary tests [G].

## Background
Originated in the work of Correa and Ma on Size-based Transfer Functions [S1, unofficial]. The method was developed to provide a continuous representation of scale for volume exploration, addressing the limitation that local descriptors (maximum response of normalized LoG) decrease for voxels away from the LoG extrema [S1, unofficial]. It builds on scattered data interpolation techniques, specifically selecting the Wendland polynomial for its compact support properties [S1, unofficial].

## Sources
[S1] Size-based Transfer Functions: A New Volume Exploration Technique, https://www.researchgate.net/publication/23456199_Size-based_Transfer_Functions_A_New_Volume_Exploration_Technique, fetched 2026-10-30 (unofficial)
