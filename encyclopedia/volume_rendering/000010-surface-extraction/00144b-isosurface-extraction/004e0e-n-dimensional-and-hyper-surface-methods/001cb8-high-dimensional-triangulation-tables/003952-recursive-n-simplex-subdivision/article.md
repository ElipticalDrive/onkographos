# Recursive n-simplex subdivision

Also called: Splitting n-dimensional cells into n-simplexes

## Overview
Recursive n-simplex subdivision is an isosurface extraction method for scalar fields in $n$ dimensions ($n > 3$) that decomposes hypercubic cells into $n$-simplexes to facilitate triangulation [S1, unofficial]. It addresses the computational complexity of generating surfaces in high-dimensional spaces where standard marching cubes lookup tables become prohibitively large [S1, unofficial].

## How it works
**Inputs and Outputs:**
* **Inputs:** An $n$-dimensional scalar field defined on a regular grid [S1, unofficial].
* **Outputs:** A set of $(n-1)$-simplexes representing the isosurface [S1, unofficial].

**Data Structures:**
The method operates on $n$-dimensional hypercubic cells, each decomposed into $n$-simplexes via centroid connection [S1, unofficial]. Vertices are stored as $n$-tuples of floating-point coordinates [G]. Field values are stored in an $n$-dimensional array indexed by integer grid coordinates [G]. Simplexes are represented as lists of $n+1$ vertex coordinates [G].

**Numbered Steps:**
1. **Cell Decomposition:** For each $n$-dimensional hypercubic cell in the grid, apply a recursive technique to split the cell into $n$-simplexes [S1, unofficial].
2. **Surface Computation:** Compute the isosurface intersections within each $n$-simplex [S1, unofficial]. The resulting surfaces exist in four dimensions [S1, unofficial].
3. **Dimensionality Reduction:** Display the resulting high-dimensional surfaces using one of two techniques: stereographic projection [S1, unofficial] or slicing to reduce dimensionality [S1, unofficial].

**Formulas:**
* Centroid of a hypercubic cell with vertices $\mathbf{v}_0, \dots, \mathbf{v}_{2^n-1}$:
  $$\mathbf{c} = \frac{1}{2^n} \sum_{i=0}^{2^n-1} \mathbf{v}_i$$
* Intersection point $\mathbf{p}$ on an edge between vertices $\mathbf{p}_a$ and $\mathbf{p}_b$ with field values $f_a$ and $f_b$, crossing isovalue $f$:
  $$t = \frac{f - f_a}{f_b - f_a}, \quad \mathbf{p} = \mathbf{p}_a + t(\mathbf{p}_b - \mathbf{p}_a)$$
* Each $(n-1)$-simplex is formed by connecting all intersection points found on the edges of the parent $n$-simplex [G].

**Parameters:**
* $n$: Dimensionality of the input field (typically 4 for cited implementations) [S1, unofficial].
* isovalue: Threshold scalar value for surface extraction.

**Edge Cases and Pitfalls:**
* The centroid division technique used to break cells into simplexes is suboptimal [S1, unofficial].
* It can be improved by using lookup tables similar to those used in marching cubes [S1, unofficial].
* An unavoidable consequence of increasing dimensionality is an increase in the complexity of storage and computation [S1, unofficial].
* Degenerate cases (e.g., field values exactly equal to the isovalue at vertices) require epsilon tolerance or topological handling to avoid zero-length edges [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def recursive_n_simplex_subdivision(field, isovalue):
    """Extract isosurface from an n-dimensional scalar field using recursive centroid subdivision."""
    n = len(field.shape)
    surfaces = []
    # Iterate over all n-dimensional hypercubic cells in the grid [G]
    for origin in _grid_indices(field.shape):
        # Get 2^n vertices of the current cell
        vertices = []
        for i in range(1 << n):
            v = list(origin)
            for d in range(n):
                v[d] += (i >> d) & 1
            vertices.append(v)

        # Evaluate field at vertices
        vals = [field[tuple(v)] for v in vertices]

        # Compute centroid [G]
        centroid = [sum(v[d] for v in vertices) / len(vertices) for d in range(n)]

        # Split hypercube into n! simplexes via centroid [G]
        # The exact centroid-based decomposition algorithm is not specified in the sources [G].
        # Standard implementations use a fixed triangulation of the hypercube boundary.
        simplexes = _decompose_hypercube(vertices, centroid)

        for simplex in simplexes:
            simplex_vals = [field[tuple(v)] for v in simplex]
            # Find isosurface intersections on simplex edges
            intersections = []
            for i in range(n + 1):
                for j in range(i + 1, n + 1):
                    if (simplex_vals[i] - isovalue) * (simplex_vals[j] - isovalue) < 0:
                        t = (isovalue - simplex_vals[i]) / (simplex_vals[j] - simplex_vals[i])
                        pt = [simplex[i][d] + t * (simplex[j][d] - simplex[i][d]) for d in range(n)]
                        intersections.append(pt)
            # Form (n-1)-simplex from intersections
            if len(intersections) >= 2:
                surfaces.append(intersections)
    return surfaces

def _grid_indices(shape):
    """Generate all valid cell origins for an n-dimensional grid [G]."""
    if not shape:
        yield ()
        return
    for i in range(shape[0] - 1):
        for rest in _grid_indices(shape[1:]):
            yield (i,) + rest

def _decompose_hypercube(vertices, centroid):
    """Placeholder for the unspecified centroid decomposition algorithm [G]."""
    # The sources do not specify the exact decomposition steps.
    # A standard approach connects the centroid to vertices ordered by a fixed triangulation.
    return []
```

## Subtopics

### [Wavelet Representation of Contour Sets](21995-wavelet-representation-of-contour-sets.md)
Represents scalar field contours as a hierarchy of meshes using subdivision surfaces and wavelets. Unlike standard wavelet schemes that quantize field values on a regular grid, this approach compresses a parametrization of the scalar field induced by its contours, preserving prescribed contour topology at every resolution level.

## Operating characteristics
* **Complexity:** Increasing the dimensionality of the input field leads to an increase in the complexity of its storage and computation [S1, unofficial].
* **Performance:** The centroid division technique is suboptimal [S1, unofficial]. Measured performance on specific hardware and resolutions is Not given in the sources [G].
* **Strengths:** Allows for the computation of surfaces in four dimensions and beyond [S1, unofficial].
* **Limitations:** The method produces surfaces in 4D which require stereographic projection or slicing for display [S1, unofficial]. The subdivision technique is noted as suboptimal compared to lookup-table methods [S1, unofficial].
* **Usage:** Used to compute swept volumes of time-varying data from electromagnetic field simulations, allowing display as animations [S1, unofficial].

## Background
An early example of computing surfaces in more than three dimensions was considered by Weigle and Banks [74] using a recursive technique to split n-dimensional cells into n-simplexes [S1, unofficial]. The technique was used in [75] to compute swept volumes of time-varying data generated from electromagnetic field simulations [S1, unofficial]. Extending marching cubes into the fourth dimension and beyond was further explored by Bhaniramka et al. [76], who found that the lookup table required 222 separate configurations after removing symmetrical configurations [S1, unofficial].

## Sources
[S1] Chapter Topological Visualisation Techniques for Volume Multifield Data, https://archive.org/details/oapen-20.500.12657-49310, fetched 2026-10-27 (unofficial)
