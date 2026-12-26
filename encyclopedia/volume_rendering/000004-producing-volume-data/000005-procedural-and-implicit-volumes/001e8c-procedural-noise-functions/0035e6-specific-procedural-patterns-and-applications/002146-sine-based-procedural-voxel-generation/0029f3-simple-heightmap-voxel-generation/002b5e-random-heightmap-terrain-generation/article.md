# Random Heightmap Terrain Generation

Also called: Random Terrain Grid

## Overview
Random Heightmap Terrain Generation creates a voxel terrain mesh by assigning independent random heights to vertices on a 2D grid, outputting triangle vertices for each unit square [S1, unofficial].

## How it works
**Inputs:** `xWidth` (width of the terrain grid in world units), `zWidth` (depth of the terrain grid in world units), `xDetail` (number of segments along the X axis), `zDetail` (number of segments along the Z axis), and `height` (maximum absolute height of random vertices) [S1, unofficial].

**Outputs:** A list of faces, where each face is an object containing vertex indices `A`, `B`, `C` and normal components `NX`, `NY`, `NZ` [S1, unofficial].

**Data Structures:** `vertices` is an array of size `(xDetail + 1) * (zDetail + 1)` storing 3D positions [S1, unofficial]. `faces` is an array storing face objects [S1, unofficial]. `xVerts` is defined as `xDetail + 1` [G].

**Steps:**
1. Initialize the `vertices` array with size `(xDetail + 1) * (zDetail + 1)` [S1, unofficial].
2. Iterate over grid indices `iZ` from `0` to `zDetail` and `iX` from `0` to `xDetail` [S1, unofficial]:
   a. Calculate the linear index: `currIndex = (iZ * xVerts) + iX` [S1, unofficial].
   b. Calculate world coordinates: `tempX = (iX / xDetail) * xWidth - (xWidth / 2)` and `tempZ = (iZ / zDetail) * zWidth - (zWidth / 2)` [S1, unofficial].
   c. Calculate height: `tempY = height * (2 * (random() - 0.5))` [S1, unofficial].
   d. Store vertex at `vertices[currIndex] = (tempX, tempY, tempZ)` [S1, unofficial].
3. Iterate over grid cells `iZ` from `0` to `zDetail - 1` and `iX` from `0` to `xDetail - 1` [S1, unofficial]:
   a. Calculate the index of the top-left vertex: `currIndex = (iZ * xVerts) + iX` [S1, unofficial].
   b. Define the upper triangle vertex indices: `A = currIndex`, `B = currIndex + 1`, `C = currIndex + xVerts + 1` [S1, unofficial].
   c. Define the lower triangle vertex indices: `A = currIndex`, `B = currIndex + xVerts`, `C = currIndex + xVerts + 1` [S1, unofficial].
   d. Retrieve vertex coordinates for A, B, C from the `vertices` array [G].
   e. Compute face normal using the cross product of edge vectors `U = B - A` and `V = C - A` [S1, unofficial].
   f. Normalize the normal to get `NX`, `NY`, `NZ` [G].
   g. Store the face object with indices A, B, C and normal components NX, NY, NZ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def generate_random_heightmap(xWidth, zWidth, xDetail, zDetail, height):
    xVerts = xDetail + 1
    zVerts = zDetail + 1
    vertices = [None] * (xVerts * zVerts)
    faces = []

    # Step 2: Initialize vertices with random heights
    for iZ in range(zVerts):
        for iX in range(xVerts):
            currIndex = (iZ * xVerts) + iX
            tempX = (iX / xDetail) * xWidth - (xWidth / 2)
            tempZ = (iZ / zDetail) * zWidth - (zWidth / 2)
            tempY = height * (2 * (random.random() - 0.5))
            vertices[currIndex] = (tempX, tempY, tempZ)

    # Step 3: Generate faces
    for iZ in range(zDetail):
        for iX in range(xDetail):
            currIndex = (iZ * xVerts) + iX
            stride = xVerts

            # Upper triangle
            idxA = currIndex
            idxB = currIndex + 1
            idxC = currIndex + stride + 1
            A = vertices[idxA]
            B = vertices[idxB]
            C = vertices[idxC]
            U = (B[0] - A[0], B[1] - A[1], B[2] - A[2])
            V = (C[0] - A[0], C[1] - A[1], C[2] - A[2])
            NX = U[1] * V[2] - U[2] * V[1]
            NY = U[2] * V[0] - U[0] * V[2]
            NZ = U[0] * V[1] - U[1] * V[0]
            length = math.sqrt(NX * NX + NY * NY + NZ * NZ)
            if length > 0:
                NX /= length
                NY /= length
                NZ /= length
            faces.append({'A': idxA, 'B': idxB, 'C': idxC, 'NX': NX, 'NY': NY, 'NZ': NZ})

            # Lower triangle
            idxA = currIndex
            idxB = currIndex + stride
            idxC = currIndex + stride + 1
            A = vertices[idxA]
            B = vertices[idxB]
            C = vertices[idxC]
            U = (B[0] - A[0], B[1] - A[1], B[2] - A[2])
            V = (C[0] - A[0], C[1] - A[1], C[2] - A[2])
            NX = U[1] * V[2] - U[2] * V[1]
            NY = U[2] * V[0] - U[0] * V[2]
            NZ = U[0] * V[1] - U[1] * V[0]
            length = math.sqrt(NX * NX + NY * NY + NZ * NZ)
            if length > 0:
                NX /= length
                NY /= length
                NZ /= length
            faces.append({'A': idxA, 'B': idxB, 'C': idxC, 'NX': NX, 'NY': NY, 'NZ': NZ})

    return faces
```

**Edge Cases and Pitfalls:**
- **Zero Normal Length:** If three vertices are collinear, the cross product yields a zero vector [G]. The pseudocode handles this by checking `length > 0` before normalizing [G].
- **Boundary Conditions:** The grid indices must strictly respect the bounds `0` to `xDetail` and `0` to `zDetail` to avoid out-of-bounds array access [S1, unofficial].
- **Random Seed:** For reproducible results, the random number generator should be seeded [G].

## Subtopics

### [Midpoint Displacement Fractal](16935-midpoint-displacement-fractal.md)
Midpoint Displacement Fractal generates a 2D noise grid using recursive midpoint displacement to create a fractal terrain or noise map. It differs from its parent, Random Heightmap Terrain Generation, by imposing spatial correlation through recursive averaging and roughening, rather than assigning independent random heights to all vertices.

### Irregular Structured Grid Generation
Irregular Structured Grid Generation creates benchmark meshes from regular grids by applying random deviations to vertex positions to control irregularity and aspect ratio [S2]. Vertex positions are defined as $\mathbf{x}_{ijk} = (i + r_x(\delta), j + r_y(\delta), k + r_z(\delta))\mathbf{h}$ for $i, j, k \in \{1, \dots, N\}$, where $\mathbf{h}$ is the discretization distance ($1/N$) and $r_x(a), r_y(a), r_z(a)$ are random number generators in the interval $[0, a]$ with irregularity factor $\delta$ [S2]. To model highly irregular elements with small aspect ratios, the $z$ dimension is scaled down by a decreasing factor, generating elements with large angles as the shape approaches a plane [S2]. Tested grid sizes $N$ are $\{8, 16, 24, 32, 40, 48, 56, 64\}$ and irregularity factors $\delta$ are $\{0.0, 0.125, 0.25, 0.375, 0.5\}$ [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Extremely simple to implement; computationally inexpensive; generates varied terrain quickly [G].
- **Limitations:** The resulting terrain is jagged and lacks natural spatial correlation (white noise); not suitable for realistic terrain without post-processing or smoothing [G].
- **When to use:** Prototyping, simple block-based games, or as a base layer for more complex noise functions [G].
- **When not to use:** When realistic, smooth, or correlated terrain features are required [G].

## Background
This method is described in the context of a voxel generation algorithm that uses `Math.random()` to assign random heights to vertices [S1, unofficial].

## Sources
[S1] mayakeele/bad-minecraft, https://github.com/mayakeele/bad-minecraft, fetched 2026-10-27 (unofficial)
[S2] A Comparison of Gradient Estimation Methods for Volume Rendering on Unstructured Meshes, https://www.computer.org/csdl/journal/tg/2011/03/ttg2011030305/13rRUx0xPi5, fetched 2026-11-01
