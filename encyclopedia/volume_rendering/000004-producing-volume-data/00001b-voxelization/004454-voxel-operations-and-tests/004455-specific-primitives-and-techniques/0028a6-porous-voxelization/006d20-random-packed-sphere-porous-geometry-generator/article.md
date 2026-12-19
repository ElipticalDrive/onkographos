# Random Packed-Sphere Porous Geometry Generator


## Overview
This method generates voxelized representations of porous media by packing spheres into a volume, either with fixed radii or variable radii to match a target porosity [S1, unofficial]. It differs from standard binary voxelization by incorporating a distance-rejection check for sphere placement and a subsequent grid-averaging step to smooth discrete sphere boundaries [S1, unofficial]. It builds on [Porous Voxelization](4361-porous-voxelization.md) by providing a specific geometric primitive (spheres) and placement algorithm [S1, unofficial].

## How it works
**Inputs:**
- Domain dimensions ($L_x, L_y, L_z$) in voxels [S1, unofficial].
- Voxel size ($\Delta x$) [S1, unofficial].
- Method selection (1: Constant Size, 2: Variable Size) [S1, unofficial].
- For Method 1: Number of spheres ($N$), fixed radius ($R$) [S1, unofficial].
- For Method 2: Radius range $[r_{min}, r_{max}]$, overlap range $[o_{min}, o_{max}]$, target solid volume fraction ($\phi_{target}$) [S1, unofficial].

**Outputs:**
- Voxel grid: 3D array where value 0 represents solid (inside sphere) and value 1 represents pore space [S1, unofficial].
- Metadata: List of sphere centers and radii [S1, unofficial].
- File: Legacy VTK `STRUCTURED_POINTS` volume format [S1, unofficial].

**Data Structures:**
- `Grid`: 3D array of integers, size $L_x \times L_y \times L_z$ [S1, unofficial].
- `Spheres`: List of tuples `(x, y, z, r)` [S1, unofficial].
- `C`: Distance-rejection array used in Method 1 [S1, unofficial].

**Steps:**
1. Initialize `Grid` to 1 (pore space) [S1, unofficial].
2. Place spheres according to the selected method [S1, unofficial].
3. Voxelize each sphere by marking voxels whose centers fall within the sphere radius as 0 (solid) [S1, unofficial].
4. Apply grid averaging to smooth boundaries [S1, unofficial].
5. Export `Grid` and sphere metadata [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

def sphere_volume(r):
    return (4.0 / 3.0) * math.pi * r ** 3

def generate_porous_geometry(Lx, Ly, Lz, dx, method, params):
    Grid = [[1] * Lz for _ in range(Ly * Lx)]  # 1 = pore space
    Spheres = []
    C = []  # Distance-rejection array for Method 1

    if method == 1:
        N, R = params
        while len(Spheres) < N:
            center = (random.uniform(0, Lx), random.uniform(0, Ly), random.uniform(0, Lz))
            valid = True
            for existing in C:
                if distance(center, existing) < 2 * R:
                    valid = False
                    break
            if valid:
                Spheres.append((center[0], center[1], center[2], R))
                C.append(center)
    elif method == 2:
        r_min, r_max, o_min, o_max, phi_target = params
        current_solid_volume = 0.0
        total_domain_volume = Lx * Ly * Lz
        while True:
            r = random.uniform(r_min, r_max)
            center = (random.uniform(0, Lx), random.uniform(0, Ly), random.uniform(0, Lz))
            # Overlap metric unspecified in sources [S1, unofficial]
            overlap = 0.0  # Placeholder for unspecified overlap calculation
            if o_min <= overlap <= o_max:
                Spheres.append((center[0], center[1], center[2], r))
                current_solid_volume += sphere_volume(r) - overlap
                if current_solid_volume / total_domain_volume >= phi_target:
                    break

    # Voxelization
    for (cx, cy, cz, r) in Spheres:
        for i in range(max(0, int(cx - r)), min(Lx, int(cx + r) + 1)):
            for j in range(max(0, int(cy - r)), min(Ly, int(cy + r) + 1)):
                for k in range(max(0, int(cz - r)), min(Lz, int(cz + r) + 1)):
                    voxel_center = ((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx)
                    if distance(voxel_center, (cx, cy, cz)) <= r:
                        Grid[j * Lx + i][k] = 0  # 0 = solid

    # Grid Averaging
    # Smoothing kernel/iterations unspecified in sources [S1, unofficial]
    # Grid = apply_smoothing_filter(Grid)

    return Grid, Spheres
```

**Parameters:**
- Voxel Convention: 0 = solid, 1 = pore [S1, unofficial].
- Build Command: `gfortran -O2 -o porous_geometry porous_geometry.f90 && ./porous_geometry` [S1, unofficial].
- Typical values: Not given in the sources.

**Edge Cases:**
- **Method 1:** If $N$ is too large for the domain, placement may fail to converge [S1, unofficial].
- **Method 2:** If target porosity is too low, the loop may run indefinitely [S1, unofficial].
- **Precision:** Floating-point precision in distance calculations may cause slight overlaps or gaps [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Method 1 is $O(N^2)$ due to pairwise distance checks against array `C` [S1, unofficial]. Method 2 is unbounded in the worst case, depending on target porosity [S1, unofficial].
- **Memory Complexity:** $O(L_x L_y L_z)$ for the grid, plus $O(N)$ for sphere metadata [S1, unofficial].
- **Measured performance:** Not given in the sources.
- **Strengths:** Generates realistic porous structures; supports variable porosity [S1, unofficial].
- **Limitations:** Slow for large $N$; grid averaging may blur fine details [S1, unofficial].
- **When to use:** When simulating flow through porous media with spherical grains [S1, unofficial].
- **When not to use:** When exact sphere positions are required without smoothing [S1, unofficial].

## Background
This method is implemented in a Fortran-based algorithm described in a GitHub pull request [S1, unofficial]. It is designed for volume rendering and simulation of porous geometries [S1, unofficial]. The output is compatible with ParaView and VisIt [S1, unofficial].

## Sources
[S1] Add Fortran generator for random packed-sphere porous geometry, https://github.com/AMMU1986/AMMAN/pull/144, fetched 2026-10-27 (unofficial)
