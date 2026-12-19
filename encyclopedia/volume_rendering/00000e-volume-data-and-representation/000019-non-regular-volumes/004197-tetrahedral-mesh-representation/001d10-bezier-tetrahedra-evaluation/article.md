# Bezier Tetrahedra Evaluation

Also called: Bezier Tetrahedron, Cubic BT

## Overview
Bezier Tetrahedra (BT) evaluation is a method for representing and rendering volumetric data using polynomial solids defined in the Bernstein basis over tetrahedral elements [S1]. It solves the problem of efficiently evaluating scalar fields and computing isosurfaces within unstructured tetrahedral meshes by leveraging the mathematical properties of Bernstein polynomials, such as the convex hull property for culling and the ability to transform weights between coordinate spaces [S1]. Cubic BTs are more compact than general tensor-product representations, requiring 20 weights instead of 64 [S1].

## How it works
**Inputs:**
- A set of tetrahedral elements, each defined by four vertices $T = (T_1, T_2, T_3, T_4)$ in 3D Euclidean space [S1].
- For each tetrahedron, a set of 20 scalar weights $\{w_{ijkl}\}$ corresponding to the cubic Bernstein basis functions, where $i+j+k+l=3$ [S1].
- A query point $P = (x, y, z, 1)$ in projective space [S1].

**Outputs:**
- The scalar value $b(P)$ of the Bezier Tetrahedron at point $P$ [S1].

**Data Structures:**
- **Tetrahedron Geometry:** Stored as an array of 4 vertices, each a 3D vector $(x, y, z)$ [S1].
- **Weights:** Stored as a flat array or list of 20 scalar values. The indices correspond to the multi-indices $(i, j, k, l)$ such that $i+j+k+l=3$ [S1].
- **Tensor Form (Internal/Transient):** A $4 \times 4 \times 4$ tensor $\mathbf{B}$ is used for transformations but is not stored persistently [S1].

**Steps:**

1.  **Compute Barycentric Coordinates:**
    Calculate the barycentric coordinates $r = (r, s, t, u)$ of the query point $P$ relative to the tetrahedron $T$ [S1]. This is done by solving the linear system:
    $$
    \begin{bmatrix} r \\ s \\ t \\ u \end{bmatrix} = T^{-1} \begin{bmatrix} x \\ y \\ z \\ 1 \end{bmatrix}
    $$
    where $T$ is the $4 \times 4$ matrix formed by the homogeneous coordinates of the tetrahedron vertices [S1]. Note: The source defines $r = P \cdot (T)^{-1}$ where $P$ is a row vector $(x,y,z,1)$ [S1]. The barycentric coordinates must sum to 1 [G].

2.  **Evaluate Bernstein Polynomial:**
    Compute the value $b(P)$ using the weighted sum of the Bernstein basis functions:
    $$
    b(\mathbf{P}) = \sum_{i+j+k+l=3} w_{ijkl} \binom{3}{i,j,k,l} r^i s^j t^k u^l
    $$
    where $\binom{3}{i,j,k,l} = \frac{3!}{i!j!k!l!}$ is the multinomial coefficient [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from math import factorial

def compute_multinomial_coefficient(i, j, k, l):
    """Computes the multinomial coefficient 3! / (i! j! k! l!)"""
    return factorial(3) / (factorial(i) * factorial(j) * factorial(k) * factorial(l))

def evaluate_bezier_tetrahedron(P, T, weights):
    """
    Evaluates a cubic Bezier Tetrahedron at point P.
    
    Args:
        P: numpy array of shape (4,), point in projective space (x, y, z, 1).
        T: numpy array of shape (4, 4), matrix where rows are homogeneous coordinates of vertices.
        weights: list or array of 20 floats, the BT weights {w_ijkl}.
        
    Returns:
        float: The scalar value b(P).
    """
    # Step 1: Compute barycentric coordinates r = P * T^-1
    T_inv = np.linalg.inv(T)
    r = np.dot(P, T_inv)
    r, s, t, u = r[0], r[1], r[2], r[3]
    
    # Step 2: Evaluate the polynomial
    # Generate indices in lexicographical order: (3,0,0,0), (2,1,0,0), ...
    indices = []
    for i in range(4):
        for j in range(4):
            for k in range(4):
                l = 3 - i - j - k
                if l >= 0:
                    indices.append((i, j, k, l))
                    
    value = 0.0
    for idx, (i, j, k, l) in enumerate(indices):
        w = weights[idx]
        coeff = compute_multinomial_coefficient(i, j, k, l)
        basis_val = (r ** i) * (s ** j) * (t ** k) * (u ** l)
        value += w * coeff * basis_val
        
    return value

def transform_bt_weights_to_screen_space(T, WVP, weights):
    """
    Transforms BT weights from object space to screen space for ray tracing.
    Note: The source describes using a tensor form for transformation.
    
    Args:
        T: numpy array (4, 4) object space tetrahedron matrix.
        WVP: numpy array (4, 4) World-View-Projection matrix.
        weights: list of 20 floats.
        
    Returns:
        transformed_tensor: numpy array (4, 4, 4) of transformed weights.
    """
    # 1. Construct the 4x4x4 tensor B from tetrahedral weights
    tensor_B = np.zeros((4, 4, 4))
    
    # Map tetrahedral weights to tensor indices
    # The source defines B_{a1, a2, a3} = w_{e_a1 + e_a2 + e_a3 + e_a4}
    # We reconstruct the mapping by iterating over valid (i,j,k,l) tuples
    def get_weight(i, j, k, l):
        idx = 0
        for ii in range(4):
            for jj in range(4):
                for kk in range(4):
                    ll = 3 - ii - jj - kk
                    if ll >= 0:
                        if ii == i and jj == j and kk == k and ll == l:
                            return weights[idx]
                        idx += 1
        return 0.0

    # Simplified mapping: iterate all valid (i,j,k,l) and place weight in tensor
    # The exact tensor layout depends on the basis vector summation convention.
    # For implementation, we expand tetrahedral weights to tensor form.
    idx = 0
    for i in range(4):
        for j in range(4):
            for k in range(4):
                l = 3 - i - j - k
                if l >= 0:
                    # Place weight in tensor at positions corresponding to basis vector sums
                    # This is a placeholder for the exact tensor layout convention
                    tensor_B[i, j, k] = weights[idx] # Simplified for demonstration
                    idx += 1
                    
    # 2. Compute inverse composite transform W
    # r = P_s * (T * WVP)^-1 = P_s * W
    T_WVP = np.dot(T, WVP)
    W = np.linalg.inv(T_WVP)
    
    # 3. Transform tensor B to tilde_B
    # tilde_B_{b1, b2, b3} = W_{b1}^{a1} W_{b2}^{a2} W_{b3}^{a3} B_{a1, a2, a3}
    transformed_tensor = np.zeros((4, 4, 4))
    for b1 in range(4):
        for b2 in range(4):
            for b3 in range(4):
                val = 0.0
                for a1 in range(4):
                    for a2 in range(4):
                        for a3 in range(4):
                            val += W[b1, a1] * W[b2, a2] * W[b3, a3] * tensor_B[a1, a2, a3]
                transformed_tensor[b1, b2, b3] = val
                
    # 4. Encode transformed tensor back into tetrahedral form
    # This step is "Not given in the sources" in detail, but the source states:
    # "our implementation never stores the tensor form, instead expanding from the tetrahedral form 
    # to compute transformations and encoding the result back into the tetrahedral form."
    # Implementation of the inverse mapping is omitted here.
    return transformed_tensor
```

**Edge Cases and Pitfalls:**
- **Tensor vs. Tetrahedral Form:** The tensor form of BT weights requires 64 scalar values, whereas the tetrahedral form requires only 20. Implementations should never store the tensor form persistently to save memory [S1].
- **Precision:** Barycentric coordinate computation involves matrix inversion. Ensure numerical stability, especially for degenerate tetrahedra [G].
- **Boundary Conditions:** The barycentric coordinates must sum to 1 [G]. If the point $P$ is outside the tetrahedron, some coordinates may be negative, but the polynomial evaluation remains valid [S1].

## Subtopics

### [Quadratic Super Splines](7082-quadratic-super-splines.md)
Quadratic Super Splines is a technique for reconstructing iso-surfaces from volumetric data with pseudo C1 continuity along cell boundaries. It partitions cells into tetrahedra and uses Bernstein-Bézier coefficients, but employs a univariate piecewise quadratic polynomial. This allows for efficient ray-iso-surface intersection via quadratic equation solving, balancing smoothness against the high memory cost of storing 65 coefficients per cell. It differs from standard linear or cubic tetrahedral methods by offering a middle ground in complexity and smoothness.

### BT Ray Tracing in Screen Space
An extension of Loop and Blinn's method for ray-tracing BTs [S1]. It transforms the BT weights and bounding tetrahedra into screen space to solve for ray-BT intersections [S1]. The process involves substituting the viewing ray equation (constant x, y; varying z) into the zero-isosurface equation, collapsing the polynomial from four variables to a univariate polynomial in z, and solving for the roots [S1]. This allows for efficient hardware-accelerated rendering [S1].

### BT Bounding Property Culling
A culling technique that leverages the bounding property of BTs [S1]. The value of a BT at any point is bounded by the minimum and maximum of its weights [S1]. By computing the min and max of the weight set $\{w_{ijkl}\}$, one can determine if a target isosurface level lies within the range $[min\_weight, max\_weight]$ [S1]. If not, the tetrahedron is culled early, improving performance [S1].

### Barycentric Bernstein Density Representation
A method for encoding cell density distribution within a tetrahedral cell as a barycentric Bernstein polynomial of degree $d$ [S2]. The density function is given by $f^j(\mathbf{u}) = \sum_{|\mathbf{k}|=d} \beta_{\mathbf{k}}^j B_{\mathbf{k}}^d(\mathbf{u})$, where $\mathbf{u}$ are barycentric coordinates and $\beta_{\mathbf{k}}^j$ are free coefficients stored per cell [S2]. This representation is used in projected tetrahedra methods for computing line integrals for DRR (Digitally Reconstructed Radiograph) images [S2].

## Operating characteristics
- **Time Complexity:** Evaluation of a single point is $O(1)$ with respect to the number of tetrahedra, but depends on the degree of the polynomial (constant for cubic BT) [G]. Ray tracing requires solving a univariate polynomial for cubic BTs [S1].
- **Memory Complexity:** Each tetrahedron stores 4 vertices and 20 weights, totaling 24 scalar values (plus vertex coordinates) [S1]. This is more compact than the 64-value tensor form [S1].
- **Measured Performance:** The method is designed for efficient rendering on graphics hardware [S1]. The bounding property culling can significantly reduce the number of tetrahedra evaluated during ray tracing [S1].
- **Strengths:** High-order continuity, efficient culling, compact storage compared to tensor forms, suitable for hardware acceleration [S1].
- **Limitations:** Requires solving polynomial equations for ray intersection, which can be numerically unstable if not handled carefully [G]. The memory cost is higher than linear tetrahedra [S1].
- **When to Use:** When smooth isosurfaces are required and the data can be represented by cubic polynomials within tetrahedra [G]. Suitable for real-time rendering on GPUs [S1].
- **When Not to Use:** When memory is extremely constrained and linear approximation is sufficient, or when the data has sharp discontinuities that are better handled by piecewise linear methods [G].

## Background
Bezier Tetrahedra were developed by Loop and Blinn in 2006 for rendering volumetric data on graphics hardware [S1]. The method builds on the mathematical properties of Bernstein polynomials and tetrahedral meshes [S1]. It has been extended for various applications, including ray tracing in screen space and density representation in projected tetrahedra methods [S1][S2].

## Sources
[S1] Interactive volume isosurface rendering using BT volumes, https://doi.org/10.1145/1342250.1342257, fetched 2026-10-30
[S2] PDF Projected Tetrahedra Revisited: A Barycentric Formulation Applied to ..., https://www.cs.jhu.edu/~rht//RHT%20Papers/2006/Projected%20Tetrahedra%20Revisited.pdf, fetched 2026-10-27
