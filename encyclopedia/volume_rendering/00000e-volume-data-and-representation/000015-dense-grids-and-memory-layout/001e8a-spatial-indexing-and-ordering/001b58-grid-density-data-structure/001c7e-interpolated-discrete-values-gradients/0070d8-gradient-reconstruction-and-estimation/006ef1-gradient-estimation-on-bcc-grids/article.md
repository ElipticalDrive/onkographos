# Gradient Estimation on BCC Grids

Also called: Gradient reconstruction schemes

## Overview
This method provides two algorithms for approximating the gradient of a scalar field sampled on a Body-Centered Cubic (BCC) grid to support volume rendering applications [S1, unofficial]. It addresses the problem of computing accurate surface normals from discrete BCC samples by comparing direct central differences against averaged edge differences, with the direct approach preferred for its negligible accuracy loss and lower computational cost [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Scalar field values $f(\mathbf{v}_i)$ at BCC grid positions $\mathbf{v}_i$ [S1, unofficial].
- Output: Estimated gradient vector $\nabla f(\mathbf{v})$ at a query point, typically a grid point [S1, unofficial].

**Data Structures:**
The BCC grid consists of a primary cubic lattice and a secondary lattice point at the center of each cube [G]. Values are stored in a flat array or hash map indexed by integer lattice coordinates, with BCC offset logic applied during neighbor lookup [G]. The indexing scheme allows for efficient extraction of xy-slices where $z$ is constant [S1, unofficial].

**Numbered Steps:**
1. Compute actual function values at BCC grid positions using analytical functions to avoid sampling errors [S1, unofficial].
2. Apply either Method 1 or Method 2 to reconstruct the gradient [S1, unofficial].
3. Compute the difference between the reconstructed normals and analytically computed normals [S1, unofficial].
4. Record the magnitude error and angular error [S1, unofficial].
5. Compare the results against central differences and linear filtering on regular rectilinear grids [S1, unofficial].

**Formulas:**
- Method 1: Computes the gradient using central differences directly at the grid point itself [S1, unofficial]. It corresponds to Equation 22 in the source text [S1, unofficial].
- Method 2: Computes the gradient by averaging all central differences calculated at the vertices of the cube edges surrounding the sampling point [S1, unofficial]. It corresponds to Equation 23 in the source text [S1, unofficial].

**Parameters:**
- Grid spacing $h$: distance between adjacent grid points along the principal axes [S1, unofficial].
- Error visualization thresholds: For the spherical function, an angular error of 15 degrees and an amplitude error of 30% corresponds to white (255) [S1, unofficial]. For the Sinc function, 30 degrees and 60% correspond to white (255) [S1, unofficial]. For the simplified Marschner-Lobb function, 5 degrees and 10% correspond to white (255) [S1, unofficial].

**Edge Cases and Pitfalls:**
Method 2 involves expensive operations due to the averaging of central differences at multiple cube edge vertices [S1, unofficial]. The source concludes that the performance gain is not justified, as there are no large differences in accuracy between Method 1 and Method 2 [S1, unofficial].

**Pseudocode:**
The following pseudocode implements Method 1 using a standard central difference kernel along the principal axes [S1, unofficial]. Method 2 is omitted as the source deems it unjustified [S1, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def estimate_gradient_bcc(values, query_point, grid_spacing):
    """
    Estimates gradient at a BCC grid point using central differences along principal axes.
    
    Args:
        values: dict mapping (x, y, z) tuples to scalar field values f(v).
        query_point: tuple (x, y, z) of the grid point where gradient is estimated.
        grid_spacing: float h, distance between adjacent grid points along axes.
        
    Returns:
        tuple (grad_x, grad_y, grad_z) representing the estimated gradient.
    """
    grad = [0.0, 0.0, 0.0]
    for dim in range(3):
        pos_plus = list(query_point)
        pos_minus = list(query_point)
        pos_plus[dim] += grid_spacing
        pos_minus[dim] -= grid_spacing
        val_plus = values.get(tuple(pos_plus))
        val_minus = values.get(tuple(pos_minus))
        if val_plus is not None and val_minus is not None:
            grad[dim] = (val_plus - val_minus) / (2.0 * grid_spacing)
    return tuple(grad)
```

## Operating characteristics
**Time and Memory Complexity:**
Method 1 is computationally efficient, comparable to standard central differences on Cartesian grids [S1, unofficial]. Method 2 is more expensive due to the averaging of edge vertices [S1, unofficial].

**Measured Performance:**
The methods were evaluated against central differences and linear filtering on regular rectilinear grids [S1, unofficial]. The results showed that both BCC methods are quite comparable to Cartesian central differencing and linear interpolation [S1, unofficial].

**Strengths and Limitations:**
Strengths include no significant quality loss compared to Cartesian grids [S1, unofficial]. Limitations include Method 2 being unnecessarily complex and offering negligible accuracy benefit over Method 1 [S1, unofficial].

**When to Use:**
Use Method 1 for gradient estimation on BCC grids in volume rendering [S1, unofficial]. Avoid Method 2 due to lack of accuracy benefit [S1, unofficial].

## Background
**Origin:**
The method was evaluated in the context of volume rendering on Body-Centered Cubic (BCC) grids, comparing them to Cartesian grids [S1, unofficial].

**History and Development:**
The evaluation used three analytical functions: spherical with linear falloff, Sinc, and simplified Marschner-Lobb [S1, unofficial]. The study concluded that BCC grids do not introduce significant gradient errors compared to regular grids, supporting their use in volume rendering [S1, unofficial].

**Where it is Used:**
Volume rendering applications utilizing BCC grid data structures [S1, unofficial].

## Sources
[S1] Results, https://www.cg.tuwien.ac.at/research/vis/VolVis/BccGrids/ORVS/html/node5.htm, fetched 2026-10-28 (unofficial)
