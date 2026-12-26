# Multilinear Interpolation

Also called: Higher-Dimensional Trilinear Interpolation, Tensor Product Linear Interpolation, Tensor-product interpolation, n-dimensional linear interpolation

## Overview
Multilinear interpolation generalizes trilinear interpolation to $n$ dimensions, estimating function values within an $n$-dimensional hypercube defined by $2^n$ grid points at its vertices [S1]. It constructs the approximation via the tensor product of univariate linear interpolations across each dimension [S1]. Unlike [3D Trilinear Interpolation](2613-3d-trilinear-interpolation.md), which is limited to three spatial dimensions, this method applies the same weighted-sum logic to arbitrary dimensions, though it suffers from exponential complexity growth [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A query point $\mathbf{x}_{world} = (x_{world,1}, \dots, x_{world,n})$ in arbitrary coordinate space; grid bounds $\mathbf{b}_{min}$ and $\mathbf{b}_{max}$ defining the hypercube; and a set of function values $f(\sigma)$ at the $2^n$ vertices $\sigma$ of the hypercube, where $\sigma$ is a binary index vector $(\sigma_1, \dots, \sigma_n)$ with $\sigma_i \in \{0, 1\}$ [S1].
*   **Output:** The interpolated scalar value $f(\mathbf{x})$ [S1].

**Data Structures:**
The method requires access to the $2^n$ vertex values [S1]. In implementation, these are typically stored in a flat array of size $2^n$ and accessed via bitwise indexing [G]. For a vertex index $\sigma$, the value is retrieved as $f(\sigma_1, \dots, \sigma_n)$ [G].

**Algorithm:**
The value is computed as a weighted sum of the vertex values [S1]. For each of the $2^n$ vertices, a weight is calculated as the product of linear weights in each dimension [S1].

1.  Normalize the query point to the unit hypercube: $x_i \leftarrow (x_{world,i} - b_{min,i}) / (b_{max,i} - b_{min,i})$ for each dimension $i$ [G].
2.  Initialize `result` to 0.0 [S1].
3.  Iterate through all integer combinations `sigma_int` from 0 to $2^n - 1$ [S1].
4.  For each `sigma_int`:
    a. Initialize `vertex_weight` to 1.0 [G].
    b. For each dimension $i$ from 0 to $n-1$:
       i. Extract the $i$-th bit $\sigma_i = (\text{sigma\_int} \gg i) \& 1$ [G].
       ii. Compute the linear weight $w_i = 1 - x_i$ if $\sigma_i = 0$, else $w_i = x_i$ [S1].
       iii. Update `vertex_weight` by multiplying with $w_i$ [G].
    c. Retrieve the function value $f(\sigma)$ at the vertex defined by indices $\sigma$ [S1].
    d. Add $f(\sigma) \times \text{vertex\_weight}$ to `result` [G].
5.  Return `result` [S1].

**Formula:**
The general formulation for multilinear interpolation of a function $f(\mathbf{x})$ is:

$$ f(\mathbf{x}) = \sum_{\sigma \in \{0,1\}^n} f(\sigma) \prod_{i=1}^n w_i(\sigma_i) $$

Where:
*   $\mathbf{x} = (x_1, \dots, x_n)$ is the query point in the unit hypercube [S1].
*   $\sigma = (\sigma_1, \dots, \sigma_n)$ iterates over all binary indices $\{0,1\}^n$ [S1].
*   $f(\sigma)$ is the function value at the vertex $\sigma$ [S1].
*   $w_i(\sigma_i)$ is the linear weight in dimension $i$: $w_i(0) = 1 - x_i$ and $w_i(1) = x_i$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multilinear_interpolation(x_world, grid_min, grid_max, vertex_values):
    """
    Performs multilinear interpolation for a point x_world within a grid hypercube.
    
    Args:
        x_world: List or array of n floats representing the query point in grid/world coordinates.
        grid_min: List or array of n floats representing the minimum bounds of the hypercube.
        grid_max: List or array of n floats representing the maximum bounds of the hypercube.
        vertex_values: List or array of 2^n floats, indexed by the integer representation 
                       of the binary vertex indices. Index k corresponds to the binary 
                       representation of k.
    
    Returns:
        The interpolated scalar value.
    """
    n = len(x_world)
    num_vertices = 1 << n  # 2^n
    result = 0.0
    
    # Normalize coordinates to unit hypercube [0, 1] per dimension [G]
    x = [(x_world[i] - grid_min[i]) / (grid_max[i] - grid_min[i]) for i in range(n)]
    
    for sigma_int in range(num_vertices):
        vertex_weight = 1.0
        
        for i in range(n):
            sigma_i = (sigma_int >> i) & 1
            
            if sigma_i == 0:
                w_i = 1.0 - x[i]
            else:
                w_i = x[i]
                
            vertex_weight *= w_i
            
        result += vertex_values[sigma_int] * vertex_weight
        
    return result
```

**Edge Cases and Pitfalls:**
*   **Curse of Dimensionality:** Storage and computation scale as $2^n$ [S1]. For $n > 5$ or $6$, full grid evaluation becomes prohibitive [S1].
*   **Domain Validity:** The formula assumes the query point is strictly within the unit hypercube $[0,1]^n$ [S1]. Standard multilinear interpolation is undefined outside this range [G]. Software libraries such as SciPy's `interpn` function extend this with linear extrapolation by default [S1].
*   **Coordinate Normalization:** If the query point is provided in world or grid coordinates, it must be normalized to $[0,1]$ per dimension before evaluation [G].
*   **Degenerate Bounds:** If any dimension has $b_{max,i} = b_{min,i}$, division by zero occurs during normalization [G].

**Subtopics:**
*   [Sparse Grid Multilinear Interpolation](link): Uses hierarchical bases to reduce the number of required grid points from exponential to near-polynomial scaling, mitigating the curse of dimensionality for smooth functions [S1].
*   [Tensor Product Approximation](link): A broader class of methods using tensor products of basis functions; multilinear interpolation is the specific case using linear basis functions [S1].

## Operating characteristics
*   **Time Complexity:** $O(2^n)$ per query point, as it requires iterating over all $2^n$ vertices of the hypercube [S1].
*   **Memory Complexity:** $O(2^n)$ to store the vertex values for a single hypercube [S1].
*   **Strengths:** Exact reproduction of linear functions; simple tensor-product structure; generalizable to any dimension $n$ [S1].
*   **Limitations:** Exponential scaling makes it impractical for $n \gtrsim 6$ on dense grids [S1].
*   **When to use:** Applications requiring linear accuracy in low-dimensional spaces, such as gravitational waveform modeling from numerical relativity simulations and value function estimation in reinforcement learning [S1].
*   **When not to use:** High-dimensional spaces ($n > 6$) without sparsification techniques [S1].

## Background
Multilinear interpolation is a generalization of trilinear interpolation, extending the tensor-product approach to $n$ dimensions [S1]. It is rooted in finite element methods and structural analysis, where similar basis functions (e.g., $N_i(\xi,\eta,\zeta) = \frac{1}{8}(1 \pm \xi)(1 \pm \eta)(1 \pm \zeta)$) are used to map distorted geometries to reference cubes [S1]. In modern computing, it is used in gravitational waveform modeling from numerical relativity simulations for constructing reduced-order models across black hole merger parameter spaces [S1]. It is also employed in machine learning for value function estimation in reinforcement learning on discretized state-action spaces [S1]. Standard libraries like SciPy provide implementations via `interpn` for regular or rectilinear grids [S1].

## Sources
[S1] trilinear interpolation, https://grokipedia.com/page/Trilinear_interpolation, fetched 2026-10-26
