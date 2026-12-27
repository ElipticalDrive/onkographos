# Implicit Surface Taxonomy

Also called: Lipschitz Scalar Fields, SDF Classification

## Overview
This taxonomy categorizes implicit surface models into four distinct types based on their mathematical properties: Distance Field, Pseudo Signed Distance Field, Conservative Distance Field, and Lipschitz Scalar Field [S1]. It distinguishes these types to determine which implicit operators (such as Boolean combinations or inflation) can be applied without introducing geometric artifacts or discontinuities [S1].

## How it works
The taxonomy classifies a scalar field function $f(\mathbf{p})$ based on its relationship to the true Euclidean signed distance $d(\mathbf{p})$ and the magnitude of its gradient $\|\nabla f\|$ [S1].

### Data Structures and Properties
The classification is defined by the following constraints:

1.  **Distance Field**:
    *   Condition: $f(\mathbf{p}) = d(\mathbf{p})$ [S1].
    *   Properties: Exact Euclidean distance. Satisfies the eikonal equation $\|\nabla f\| = 1$ wherever the gradient is well-defined [S1].

2.  **Pseudo Signed Distance Field**:
    *   Condition: Piecewise differentiable function satisfying the eikonal property $\|\nabla f\| = 1$ wherever the gradient is well-defined [S1].
    *   Properties: Often arises from geometric editing or Boolean operations on exact SDFs. May lack continuity or exact distance values [S1].

3.  **Conservative Distance Field**:
    *   Condition: $|f(\mathbf{p})| \le |d(\mathbf{p})|$ [S1].
    *   Properties: The field value is a lower bound on the true distance. It does not need to be continuous and may exhibit unexpected high gradients in certain regions [S1].

4.  **Lipschitz Scalar Field**:
    *   Condition: Satisfies the Lipschitz property with constant 1, implying $\|\nabla f\| \le 1$ [S1].
    *   Properties: Continuous and has a bounded gradient. Lipschitz scalar fields possess stronger properties than conservative functions, specifically continuity and bounded gradients [S1].

### Operator Compatibility and Pitfalls
The choice of field type dictates which implicit operators can be safely applied in a construction tree [S1].

*   **Sphere Tracing**: The original algorithm was proposed for Lipschitz scalar fields and remains applicable to conservative distance fields [S1].
*   **Smooth Boolean Operators**: These operators require the input functions to be Lipschitz or at least continuous [S1]. Applying smooth Boolean operators to discontinuous conservative distance fields may produce fields that are not continuous and fail to consistently define an implicit surface [S1].
*   **General Implicit Operators**: Most implicit operators require a true signed distance field to function correctly [S1]. Feeding them with a pseudo signed distance or a conservative field may introduce artifacts [S1].
*   **Inflation Operator**: The inflate operator, defined as $I(\epsilon) = f(\epsilon) - k$, is impacted by the degradation of surface quality in non-exact fields [S1]. Applying this operator to conservative or pseudo fields results in visible artifacts compared to exact distance fields [S1].

### Pseudocode for Classification Check
The following pseudocode implements the classification conditions and gradient checks defined in the taxonomy.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gradient(f, p, eps=1e-6):
    """Numerical gradient of scalar field f at point p."""
    px, py, pz = p
    dx = (f(px + eps, py, pz) - f(px - eps, py, pz)) / (2 * eps)
    dy = (f(px, py + eps, pz) - f(px, py - eps, pz)) / (2 * eps)
    dz = (f(px, py, pz + eps) - f(px, py, pz - eps)) / (2 * eps)
    return (dx, dy, dz)

def magnitude(v):
    """Euclidean norm of a 3D vector."""
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def classify_field(f, p, true_distance=None, eps=1e-6):
    """Classifies field f at point p according to the taxonomy [S1]."""
    val = f(p)
    grad = gradient(f, p, eps)
    grad_mag = magnitude(grad)

    # Check exact distance property
    if true_distance is not None:
        d = true_distance(p)
        if abs(val - d) < 1e-5:
            return "Distance Field"

    # Check conservative property: |f| <= |d|
    if true_distance is not None:
        d = true_distance(p)
        if abs(val) <= abs(d) + 1e-5:
            # Distinguish Conservative vs Lipschitz by gradient bound
            if grad_mag <= 1.0 + 1e-5:
                return "Lipschitz Scalar Field"
            else:
                return "Conservative Distance Field"

    # If no ground truth, rely on gradient properties
    # Pseudo SDF: ||grad f|| = 1
    # Lipschitz: ||grad f|| <= 1
    if abs(grad_mag - 1.0) < 1e-5:
        return "Pseudo Signed Distance Field"
    elif grad_mag <= 1.0 + 1e-5:
        return "Lipschitz Scalar Field"
    else:
        return "Unknown"
```

## Operating characteristics
*   **Artifact Risk**: Using Conservative or Pseudo fields simplifies construction but risks artifacts when using smooth Boolean operators or inflation [S1].
*   **Rendering Compatibility**: Sphere tracing works with Conservative and Lipschitz fields, but smooth blending requires Lipschitz continuity [S1].

## Background
The taxonomy was introduced in [MSLJ23] and completed with the inclusion of Lipschitz scalar fields, referencing foundational work by [KB89] and [Har96] [S1]. The classification highlights the trade-offs in implicit modeling trees, where internal nodes combine values from sub-trees [S1].

## Sources
[S1] Accelerating Signed Distance Functions, https://doi.org/10.1111/cgf.70258, fetched 2026-10-26
