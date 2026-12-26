# BT Volume Construction

Also called: BT Volume Approximation via Least Squares

## Overview
A method to approximate an arbitrary scalar-valued volumetric function as a BT Volume using a least-squares fit [S1]. It differs from direct discretization by projecting the target function onto the polynomial basis of the BT Volume, ensuring $C^0$ continuity across tetrahedral boundaries [S1]. It serves as the primary generation technique for the data consumed by [BT Volume Isosurface Rendering](1427-bt-volume-isosurface-rendering.md) [S1].

## How it works
**Inputs:**
1. Target scalar field $f(\mathbf{x})$ defined on a domain $\Omega$ [S1].
2. A tetrahedral grid $\mathcal{T}$ (mapping $\kappa$) covering $\Omega$ [S1]. The grid voxels must overlap with the domain of the target function [S1].
3. A reconstruction filter $R(\mathbf{x})$ (optional, for the filter-based approach) [S1].

**Outputs:**
A BT Volume representation defined by vertex values and polynomial coefficients for each tetrahedron in $\mathcal{T}$ [S1].

**Data Structures:**
* **Tetrahedral Grid:** A set of tetrahedra $T_i$ [S1]. Each tetrahedron is defined by 4 vertices [G].
* **BT Volume:** For each tetrahedron $T_i$, a set of polynomial coefficients (weights) defining the Bezier Tetrahedron [S1]. The values are stored at each vertex [S1].

**Steps:**

1. **Grid Creation:** Create a tetrahedral grid $\mathcal{T}$ that surrounds the entire target function domain [S1]. The resolution (number of tetrahedra) determines the approximation quality [S1].
    * *Note:* The specific mapping $\kappa$ determines the expressive power [S1].

2. **Sampling:** For each tetrahedron $T_i \in \mathcal{T}$:
    * Determine a set of sample points $\{\mathbf{p}_j\}$ distributed evenly in the barycentric coordinates of $T_i$ [S1].
    * Transform each barycentric point $\mathbf{p}_j$ into Euclidean space $\mathbf{x}_j$ [S1].
    * Evaluate the target function $f(\mathbf{x}_j)$ at each $\mathbf{x}_j$ [S1].

3. **Fitting (Least-Squares):**
    * Perform a least-squares fit to determine the optimal weights (vertex values) for all BTs in the volume simultaneously [S1].
    * The simultaneous fit ensures $C^0$ continuity across tetrahedral boundaries [S1].
    * *Boundary Clamping:* Artificially clamp all boundary values to zero before applying any subsequent filter convolution [S1].

4. **Filter Convolution (Optional/Advanced):**
    * If the goal is to represent the result of convolving an arbitrary scalar rectilinear volume with a reconstruction filter $R$:
        1. Generate a BT Volume approximation of the filter $R$ itself using the least-squares method above [S1].
        2. Pre-convolve the filter BT Volume with the arbitrary scalar rectilinear volume [S1].
        3. Apply the convolution equation formulation to produce a final BT Volume that equals the reconstructed data [S1].
    * This requires that the filter BT Volume shares a similar $\kappa$ function as the resulting BT Volume [S1].

**Parameters:**
* **Mapping $\kappa$:** Determines approximation quality [S1]. Key properties are: 1) Number of tetrahedra in the mapping, and 2) Spatial distribution of tetrahedra in the domain [S1]. More tetrahedra allow higher frequencies [S1].
* **Sample Density:** Number of sample points per tetrahedron [S1]. Not explicitly quantified in sources, but "distributed evenly" is specified [S1].

**Pitfalls:**
* **Continuity:** The least-squares approximation does not enforce $C^1$ continuity [S1].
* **Precision:** Graphics hardware precision issues may cause a few pixels to incorrectly miss the isosurface being rendered [S1].
* **Optimal Grid:** Determining the optimal $\kappa$ for a particular volume (balance of rendering cost vs. expressive power) is an open research problem [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_bt_volume(target_function, domain, tetrahedral_grid, samples_per_tet):
    # 1. Grid Creation: tetrahedral_grid is provided.
    # Ensure grid voxels overlap with the reconstructed volume voxels [S1].
    # Scaling is determined by the number of voxels used in the approximation [S1].

    # 2. Sampling & 3. Fitting
    # Collect equations for least-squares fit across all tetrahedra simultaneously [S1].
    A = []
    b = []

    for tet in tetrahedral_grid:
        v0, v1, v2, v3 = tet.vertices  # General geometric fact [G]
        # Determine sample points distributed evenly in barycentric coordinates [S1]
        barycentric_samples = _generate_barycentric_samples(samples_per_tet)

        for bary in barycentric_samples:
            # Transform to Euclidean space [S1]
            x = bary[0] * v0 + bary[1] * v1 + bary[2] * v2 + bary[3] * v3
            # Evaluate target function [S1]
            f_val = target_function(x)

            # Compute basis function values for the Bezier Tetrahedron [G]
            # Exact polynomial degree and basis functions are not specified in the sources.
            basis = _evaluate_bezier_basis(bary)

            A.append(basis)
            b.append(f_val)

    # Solve least-squares fit on all BTs at once to ensure C0 continuity [S1]
    # Normal equations: (A^T A) W = A^T b
    ATA = _matrix_multiply(_transpose(A), A)
    ATb = _matrix_multiply(_transpose(A), b)
    # Solve for W using a standard least-squares solver [G]
    # Implementation omitted as it is a standard linear algebra step [G]
    W = _solve_linear_system(ATA, ATb)

    # 4. Boundary Clamping: Artificially clamp all boundary values to zero before using a filter [S1]
    boundary_vertices = _find_boundary_vertices(tetrahedral_grid)
    for v in boundary_vertices:
        W[v] = 0.0

    return W

def construct_filter_bt_volume(filter_function, domain, tetrahedral_grid, samples_per_tet):
    # Generate a BT Volume approximation of the filter using the least-squares method [S1]
    return construct_bt_volume(filter_function, domain, tetrahedral_grid, samples_per_tet)

def pre_convolve_filter_bt(filter_bt_weights, scalar_volume, grid):
    # Pre-convolve the filter BT Volume with an arbitrary scalar rectilinear volume [S1]
    # Apply the convolution equation formulation to produce a final BT Volume that equals the reconstructed data [S1]
    # The exact convolution equation formulation is not provided in the sources. [G]
    pass

def _generate_barycentric_samples(n):
    # Generates points uniformly distributed in the barycentric domain [G]
    samples = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            for k in range(n + 1 - i - j):
                samples.append([i, j, k] / n)
    return samples

def _evaluate_bezier_basis(bary):
    # Evaluates the polynomial basis functions for the given barycentric coordinates [G]
    # Exact polynomial degree is not specified in the sources.
    return [1.0, 1.0, 1.0, 1.0]  # Dummy basis for structure [G]

def _find_boundary_vertices(grid):
    # Identifies vertices belonging to only one tetrahedron [G]
    counts = {}
    for tet in grid:
        for v in tet.vertices:
            counts[v] = counts.get(v, 0) + 1
    return [v for v, c in counts.items() if c == 1]

def _transpose(M): return [list(row) for row in zip(*M)]
def _matrix_multiply(A, B):
    # Standard matrix multiplication [G]
    return [[sum(a * b for a, b in zip(row_a, col_b)) for col_b in zip(*B)] for row_a in A]
def _solve_linear_system(A, b):
    # Solves Ax = b using standard numerical methods [G]
    # Implementation omitted as it is a standard linear algebra step [G]
    return b
```

## Operating characteristics
* **Complexity:** Not explicitly given in the sources. The method performs a least-squares fit on all BTs at once [S1].
* **Performance:** The method is a pre-processing step. The resulting BT Volume allows for efficient rendering via local ray-intersection equations on the graphics card [S1].
* **Strengths:**
    * Provides a continuous $C^0$ representation of arbitrary scalar fields [S1].
    * Allows the use of BT Volumes as reconstruction filters, enabling efficient convolution [S1].
* **Limitations:**
    * Does not enforce $C^1$ continuity [S1].
    * Graphics hardware precision issues can cause rendering artifacts (missed isosurfaces) [S1].
    * Determining the optimal tetrahedral grid ($\kappa$) is an open problem [S1].

## Background
* **Origin:** Introduced in "Interactive volume isosurface rendering using BT volumes" (2008) [S1].
* **Development:** The method was developed as part of a broader framework for rendering BT Volumes, which are polynomial solids defined on tetrahedral grids with special regularity requirements [S1].
* **Usage:** Used to generate BT Volume data from arbitrary scalar fields or to create BT Volume representations of reconstruction filters for convolution [S1].

## Sources
[S1] Interactive volume isosurface rendering using BT volumes, https://doi.org/10.1145/1342250.1342257, fetched 2026-10-30
