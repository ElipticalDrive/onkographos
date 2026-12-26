# Brute-Force QEF Solver

Also called: Grid Search QEF Solver, Iterative Approximation via Grid Search

## Overview
A method for solving the Quadratic Error Function (QEF) by performing a brute-force grid search over the unit cube $[0,1]^3$ to find the point with the minimum squared distance to a set of planes, rather than using a closed-form linear algebra solution [S1, unofficial].

## How it works
**Inputs:**
- `data`: A structure containing:
  - `positions`: An array of $N$ 3D vectors representing points on the planes [S1, unofficial].
  - `normals`: An array of $N$ 3D vectors representing the normals of the planes [S1, unofficial].
  - `error`: A float initialized to positive infinity [S1, unofficial].
  - `point`: A 3D vector storing the best candidate found [S1, unofficial].
- `steps`: Integer specifying the number of divisions along each axis of the search grid. Default is 8 [S1, unofficial].

**Outputs:**
- `data.point`: The 3D vector $(x,y,z)$ within $[0,1]^3$ that minimizes the QEF [S1, unofficial].
- `data.error`: The minimum squared error value found [S1, unofficial].

**Data Structures:**
The input data is typically accumulated per voxel [G]. The `positions` and `normals` arrays store the Hermite data (zero-crossing positions and surface normals) for all edges intersecting the voxel [S2]. The search space is discretized into a uniform grid [S1, unofficial].

**Steps:**
1. Initialize `data.error` to positive infinity [S1, unofficial].
2. Calculate the grid increment: $\Delta = 1.0 / \text{steps}$ [S1, unofficial].
3. Iterate $x$ from $0.0$ to $1.0$ inclusive, with step size $\Delta$ [S1, unofficial].
4. For each $x$, iterate $y$ from $0.0$ to $1.0$ inclusive, with step size $\Delta$ [S1, unofficial].
5. For each $y$, iterate $z$ from $0.0$ to $1.0$ inclusive, with step size $\Delta$ [S1, unofficial].
6. Construct candidate point $P = (x, y, z)$ [S1, unofficial].
7. Calculate the QEF error for $P$:
   - Initialize `current_error` to 0 [G].
   - For each plane $i$ from $0$ to $N-1$:
     - Calculate the signed distance from $P$ to the plane defined by normal $n_i$ and point $p_i$: $d_i = n_i \cdot (P - p_i)$ [S1, unofficial].
     - Add the squared distance to the total: `current_error` += $d_i^2$ [S1, unofficial].
8. If `current_error` < `data.error`:
   - Update `data.point` = $P$ [S1, unofficial].
   - Update `data.error` = `current_error` [S1, unofficial].
9. Return `data` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __sub__(self, other):
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)
    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z

def solve_brute_force_qef(positions, normals, steps=8):
    """
    Solves QEF by grid search over [0,1]^3.
    
    Args:
        positions: List of Vector3, points on the planes.
        normals: List of Vector3, normals of the planes.
        steps: Integer, grid resolution per axis.
        
    Returns:
        best_point: Vector3, the point minimizing QEF.
        min_error: Float, the minimum squared error.
    """
    num_planes = len(positions)
    increment = 1.0 / steps
    min_error = float('inf')
    best_point = Vector3(0.0, 0.0, 0.0)

    # Grid search over unit cube [0,1]^3 inclusive
    for i in range(steps + 1):
        x = i * increment
        for j in range(steps + 1):
            y = j * increment
            for k in range(steps + 1):
                z = k * increment
                
                # Construct candidate point
                candidate = Vector3(x, y, z)
                
                # Calculate QEF error
                current_error = 0.0
                for idx in range(num_planes):
                    # Vector from plane point to candidate
                    diff = candidate - positions[idx]
                    # Signed distance: n . (P - p_i)
                    dist = normals[idx].dot(diff)
                    current_error += dist * dist
                
                # Update minimum
                if current_error < min_error:
                    min_error = current_error
                    best_point = candidate

    return best_point, min_error
```

**Parameters:**
- `steps`: Controls the resolution of the search. Default value is 8 [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundaries:** The search is strictly confined to $[0,1]^3$. If the QEF solver computes a point outside the voxel cell, the solution falls back to the mass point (average of intersection positions) [S2].

## Subtopics

### QEF Solver with Least Squares Approximation
A method to determine a single point approximating the isosurface by solving a linear system of intersecting planes derived from Hermite data (Zero Crossing positions and normals) [S2]. It is used when the number of intersecting planes is insufficient for a unique intersection (underdetermined system) [S2]. It sets itself apart by using algebraic least squares rather than enumeration [G]. The linear system for finding intersection point $x$ of three planes (defined by points $P_i$ and normals $n_i$) is: $n_1 \cdot (x - P_1) = 0$, $n_2 \cdot (x - P_2) = 0$, $n_3 \cdot (x - P_3) = 0$ [S2]. The exact intersection point is approximated using the equation: $E(x) = x - n_i \cdot P_i$ [S2]. The obtained point minimizes the distances to all involved planes [S2]. Pitfalls include underdetermined systems (only 1 or 2 planes) where the intersection is a line, not a point, requiring a least squares fallback [S2]. If the computed point lies outside the voxel cell, it falls back to the mass point (average of intersection positions) [S2].

### Grid Search for Parameter Estimation
Brute-force search over a grid of $\sigma$ and $q$ values to find the pair that minimizes the loss function (sum of squared residuals) [S3, unofficial]. It is used in parameter fitting contexts rather than vertex placement [G]. It validates inputs: `intensity.size() >= 2`, `ds > 0`, `sigma_count >= 1`, `q_count >= 1`, `sigma_min >= 0`, `q_min >= 0`, `sigma_min <= sigma_max`, `q_min <= q_max` [S3, unofficial]. If invalid, it returns empty results [S3, unofficial]. It loops $i$ from $0$ to `sigma_count` - 1, calculating $\sigma$: if `sigma_count == 1`, $\sigma = \sigma_{min}$; else $\sigma = \sigma_{min} + (\sigma_{max} - \sigma_{min}) \cdot i / (\text{sigma\_count} - 1)$ [S3, unofficial]. Similarly for $j$ and $q$ [S3, unofficial]. It calculates `loss` using `constant_model_loss(intensity, ds, sigma, q)` and stores it in `loss_map[i * q_count + j]` [S3, unofficial]. If `loss` < `best_loss`, it updates `best_loss`, `sigma`, and `q` [S3, unofficial]. It sets `valid = true` if `best_loss` is finite [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(\text{steps}^3 \cdot N)$, where $N$ is the number of planes and `steps` is the grid resolution [G].
- **Memory Complexity:** $O(1)$ auxiliary space [G].
- **Measured Performance:** Not given in the sources.
- **Scaling:** Cubic with respect to grid resolution, linear with respect to the number of planes [G].
- **Strengths:** Guaranteed to find the global minimum within the discretized grid; no risk of local minima or divergence; simple to implement [G].
- **Limitations:** Computationally expensive compared to closed-form solvers; accuracy is limited by grid resolution [G].
- **When to use:** When robustness is prioritized over speed, or when the voxel space is small [G].
- **When not to use:** For real-time rendering with high-resolution grids or large numbers of intersecting planes, where the $O(\text{steps}^3)$ cost becomes prohibitive [G].

## Background
Used in Dual Contouring surface extraction implementations that utilize Octrees for sparse voxel representation [S1, unofficial]. The method provides a simple, deterministic way to place vertices without relying on the mathematical properties of the QEF matrix [G].

## Sources
[S1] Alan-Baylis/DualContouring-3, https://github.com/Alan-Baylis/DualContouring-3, fetched 2026-10-26 (unofficial)
[S2] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S3] wyh1309/hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
