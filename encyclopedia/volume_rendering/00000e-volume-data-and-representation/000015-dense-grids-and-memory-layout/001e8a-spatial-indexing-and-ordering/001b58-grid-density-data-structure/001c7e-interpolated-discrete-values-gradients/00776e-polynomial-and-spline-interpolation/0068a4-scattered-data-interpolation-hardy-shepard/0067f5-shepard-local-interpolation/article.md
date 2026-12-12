# Shepard Local Interpolation
## Overview
Shepard Local Interpolation is a scattered data interpolation method that estimates volume values at grid points by weighting nearby sample points using inverse distance squared, utilizing a K-D tree to efficiently find the $k$ nearest neighbors [S1, unofficial]. It builds on the shared principles of [Polynomial and Spline Interpolation](11104-polynomial-and-spline-interpolation.md), which map a continuous query point $\mathbf{p}$ to a discrete support set and compute the interpolated value as a weighted sum of basis functions [G].

## How it works
**Inputs:**
- A set of scattered sample points $\mathcal{S} = \{(\mathbf{p}_i, v_i)\}$, where $\mathbf{p}_i \in \mathbb{R}^3$ are coordinates and $v_i$ are scalar values [S1, unofficial].
- A target volume grid defined by dimensions $(D_x, D_y, D_z)$ [S1, unofficial].
- An integer $k$, the number of nearest neighbors to consider [S1, unofficial].

**Outputs:**
- A volume grid `ret` of size $(D_x, D_y, D_z)$ containing interpolated values [S1, unofficial].

**Data Structures:**
- A K-D tree constructed from the sample points $\mathcal{S}$ to support efficient $k$-nearest neighbor queries [G].
- A 3D array `ret` initialized to zeros [S1, unofficial].

**Algorithm Steps:**
1. Initialize the result volume `ret` of size $(D_x, D_y, D_z)$ with zeros [S1, unofficial].
2. For each grid point $\mathbf{g}$ in the volume grid:
    a. Query the K-D tree for the $k$ nearest neighbors of $\mathbf{g}$, obtaining indices `inds` [S1, unofficial].
    b. Retrieve the data values $v_j$ and coordinates $\mathbf{p}_j$ for these $k$ neighbors into arrays `vals` [S1, unofficial].
    c. Initialize `numerator` and `denominator` to $0.0$ [S1, unofficial].
    d. For each neighbor $j$ in `vals`:
        i. Calculate the squared Euclidean distance $d_j^2$ between the grid point $\mathbf{g}$ and the neighbor's coordinate $\mathbf{p}_j$:
           $$d_j^2 = (g_x - p_{j,x})^2 + (g_y - p_{j,y})^2 + (g_z - p_{j,z})^2$$
        ii. Calculate the weight $w_j = 1 / d_j^2$ [S1, unofficial].
        iii. Accumulate `numerator` by adding $v_j \cdot w_j$ [S1, unofficial].
        iv. Accumulate `denominator` by adding $w_j$ [S1, unofficial].
    e. If `denominator` is not $0.0$, set `ret[g]` to `numerator` / `denominator`; otherwise, set `ret[g]` to `numerator` / $1.0$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def shepard_local_interpolation(samples, grid_shape, k):
    """
    samples: list of tuples (point, value) where point is (x, y, z)
    grid_shape: tuple (dim_x, dim_y, dim_z)
    k: number of nearest neighbors
    """
    points = [s[0] for s in samples]
    values = [s[1] for s in samples]
    ret = [[[0.0 for _ in range(grid_shape[2])] for _ in range(grid_shape[1])] for _ in range(grid_shape[0])]
    
    # Construct K-D tree from points (standard algorithm, not detailed in sources) [G]
    tree = KDTree(points)
    
    for x in range(grid_shape[0]):
        for y in range(grid_shape[1]):
            for z in range(grid_shape[2]):
                grid_point = (x, y, z)
                
                # Query k nearest neighbors using a K-D tree [G]
                neighbor_indices = tree.query(grid_point, k=k)
                neighbor_values = [values[i] for i in neighbor_indices]
                neighbor_points = [points[i] for i in neighbor_indices]
                
                numerator = 0.0
                denominator = 0.0
                
                for i in range(k):
                    dist_sq = (grid_point[0] - neighbor_points[i][0])**2 + \
                              (grid_point[1] - neighbor_points[i][1])**2 + \
                              (grid_point[2] - neighbor_points[i][2])**2
                    weight = 1.0 / dist_sq
                    numerator += neighbor_values[i] * weight
                    denominator += weight
                
                if denominator != 0.0:
                    ret[x][y][z] = numerator / denominator
                else:
                    ret[x][y][z] = numerator / 1.0
    return ret
```

**Parameters:**
- $k$: Number of nearest neighbors. Typical values are not specified in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- If a grid point coincides exactly with a sample point, the squared distance becomes zero, leading to division by zero. The method handles this by checking `denominator != 0.0`; if the denominator is zero, it assigns `numerator/1.0` instead [S1, unofficial].
- Precision issues may arise if distances are very small or very large, though specific mitigation strategies are not detailed in the sources [S1, unofficial].

## Subtopics

### Shepard Global Interpolation
A scattered data interpolation method that estimates volume values at grid points by weighting all sample points using inverse distance squared, without using a K-D tree or neighbor limit [S1, unofficial]. It differs from the local variant by considering the entire dataset for each interpolation, which is computationally more expensive but ensures global consistency [S1, unofficial]. Implementation details include initializing `ret` with zeros, copying sample point data to corresponding grid positions, and accumulating numerator and denominator by iterating over all sample points for each grid point [S1, unofficial]. Note: The source implementation contains a potential bug or specific indexing assumption `self.random_Points[point[0]]` which is copied as is [S1, unofficial].

## Operating characteristics
**Time Complexity:**
- Not given in the sources [S1, unofficial].

**Memory Complexity:**
- Not given in the sources [S1, unofficial].

**Measured Performance:**
- Not given in the sources [S1, unofficial].

**Scaling:**
- Not given in the sources [S1, unofficial].

**Strengths and Limitations:**
- Not given in the sources [S1, unofficial].

**When to Use:**
- Not given in the sources [S1, unofficial].

## Background
Shepard Local Interpolation originates from the repository [jarusified/WebGL-Volume-rendering] [S1, unofficial]. The method is used in the context of WebGL volume rendering to estimate volume values at grid points from scattered sample data [S1, unofficial].

## Sources
[S1] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
