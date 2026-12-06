# Marching Cubes with Narrow-Band Filtering
Also called: MeshReconstruction::MarchCube
## Overview
A method to reconstruct a triangle mesh from a signed distance function (SDF) by evaluating the SDF on a grid of cubes, filtering cubes based on distance to the surface (narrow-band), and applying the Marching Cubes algorithm to intersected cubes [S1, unofficial]. It differs from standard Marching Cubes by skipping cubes that are too far from the iso-surface, significantly reducing the number of processed cells [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: A signed distance function $SDF(\mathbf{p})$, a bounding domain $Rect3$ defined by minimum corner $\mathbf{min}$ and size vector $\mathbf{size}$, and an iso-level (default 0) [S1, unofficial].
- Output: A triangle mesh containing vertices and indices [S1, unofficial].

**Data Structures:**
- `Rect3`: Contains `min` (Vec3) and `size` (Vec3) [S1, unofficial].
- `Cube`: Stores the 8 vertex positions (`pos[8]`) and 8 SDF values (`sdf[8]`) [S1, unofficial].
- `Edge`: Struct with `edgeFlag` (12-bit integer, powers of 2 from 1 to 2048) and `vert0`, `vert1` (integers 0-7) [S1, unofficial].
- Lookup Table: `signConfigToIntersectedEdges[256]` maps 8-bit vertex sign configurations to a 12-bit bitmask of intersected edges [S1, unofficial].

**Constants and Parameters:**
- `NumCubes`: Integer constant, default 50 [S1, unofficial].
- `cubeSize`: Calculated as $\mathbf{size} \times (1.0 / \text{NumCubes})$ [S1, unofficial].
- `HalfCubeDiag`: $\|\mathbf{cubeSize}\| / 2.0$ [S1, unofficial].
- `HalfCubeSize`: $\mathbf{cubeSize} \times 0.5$ [S1, unofficial].
- `isoLevel`: The SDF value defining the surface, default 0 [S1, unofficial].
- `sdfGrad`: Optional gradient function for vertex normals; if null, numerical approximation is used [S1, unofficial].
- `Eps`: Precision constant, $10^{-5}$ [S1, unofficial].

**Steps:**
1. Calculate grid dimensions:
   $$ \text{NumX} = \lceil \text{domain.size.x} / \text{cubeSize.x} \rceil $$
   $$ \text{NumY} = \lceil \text{domain.size.y} / \text{cubeSize.y} \rceil $$
   $$ \text{NumZ} = \lceil \text{domain.size.z} / \text{cubeSize.z} \rceil $$
2. Iterate over grid indices $ix, iy, iz$ from $0$ to $\text{NumX}-1$, etc.
3. Calculate cube minimum corner:
   $$ \mathbf{min} = \text{domain.min} + \{ ix \cdot \text{cubeSize.x}, iy \cdot \text{cubeSize.y}, iz \cdot \text{cubeSize.z} \} $$
4. Calculate cube center:
   $$ \mathbf{cubeCenter} = \mathbf{min} + \text{HalfCubeSize} $$
5. Calculate distance to iso-surface:
   $$ \text{dist} = |SDF(\mathbf{cubeCenter}) - \text{isoLevel}| $$
6. **Narrow-Band Filter**: If $\text{dist} > \text{HalfCubeDiag}$, the cube is too far from the surface to intersect it. Continue to the next cube [S1, unofficial].
7. Construct a `Cube` object:
   - Sample $SDF$ at the 8 vertices of the cube to populate `sdf[8]`.
   - Store vertex positions in `pos[8]`.
8. Call `cube.Intersect(isoLevel)`:
   - Determine the sign configuration (8-bit integer) based on the sign of $SDF(\mathbf{v}_i) - \text{isoLevel}$ for each vertex $i$.
   - Use `signConfigToIntersectedEdges` to identify intersected edges.
   - For each intersected edge, calculate the intersection point using linear interpolation.
9. Call `Triangulate(intersect, sdfGrad, mesh)`:
   - Generate triangles from the intersection points.
   - Add triangles to the mesh.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def MarchingCubesNarrowBand(SDF, domain, isoLevel=0.0, NumCubes=50):
    # 1. Calculate grid dimensions
    cubeSize = domain.size * (1.0 / NumCubes)
    NumX = ceil(domain.size.x / cubeSize.x)
    NumY = ceil(domain.size.y / cubeSize.y)
    NumZ = ceil(domain.size.z / cubeSize.z)
    
    # 2. Calculate geometric constants
    HalfCubeDiag = norm(cubeSize) / 2.0
    HalfCubeSize = cubeSize * 0.5
    
    mesh = Mesh()
    
    # 3. Iterate over grid
    for ix in range(NumX):
        for iy in range(NumY):
            for iz in range(NumZ):
                # 4. Calculate cube minimum corner
                min_corner = domain.min + Vec3(ix * cubeSize.x, iy * cubeSize.y, iz * cubeSize.z)
                
                # 5. Calculate cube center and distance
                cubeCenter = min_corner + HalfCubeSize
                dist = abs(SDF(cubeCenter) - isoLevel)
                
                # 6. Narrow-band filter
                if dist > HalfCubeDiag:
                    continue
                
                # 7. Construct Cube and sample SDF
                cube = Cube()
                cube.pos = [min_corner + Vec3(x * cubeSize.x, y * cubeSize.y, z * cubeSize.z) 
                            for x in [0, 1] for y in [0, 1] for z in [0, 1]]
                cube.sdf = [SDF(p) for p in cube.pos]
                
                # 8. Intersect
                intersect = cube.Intersect(isoLevel)
                
                # 9. Triangulate
                Triangulate(intersect, cube.sdfGrad, mesh)
                
    return mesh

class Cube:
    def __init__(self):
        self.pos = [Vec3() for _ in range(8)]
        self.sdf = [0.0 for _ in range(8)]
        self.sdfGrad = [Vec3() for _ in range(8)] # [G] Gradient calculation not detailed in source, assumed available or approximated

    def Intersect(self, isoLevel):
        # Determine sign configuration
        config = 0
        for i in range(8):
            if self.sdf[i] > isoLevel:
                config |= (1 << i)
        
        # Get intersected edges bitmask
        edgeMask = signConfigToIntersectedEdges[config]
        
        intersect = []
        for edgeIdx in range(12):
            if edgeMask & (1 << edgeIdx):
                edge = edges[edgeIdx]
                # Linear interpolation
                v1 = self.sdf[edge.vert0]
                v2 = self.sdf[edge.vert1]
                p1 = self.pos[edge.vert0]
                p2 = self.pos[edge.vert1]
                
                Eps = 1e-5
                if abs(isoLevel - v1) < Eps:
                    intersect.append(p1)
                elif abs(isoLevel - v2) < Eps:
                    intersect.append(p2)
                elif abs(v1 - v2) < Eps:
                    intersect.append(p1)
                else:
                    mu = (isoLevel - v1) / (v2 - v1)
                    intersect.append(p1 + (p2 - p1) * mu)
        
        return intersect

# Lookup tables defined in source [S1, unofficial]
signConfigToIntersectedEdges = [ ... ] # 256 entries
edges = [ ... ] # 12 Edge structs
```

**Edge Cases and Pitfalls:**
- If $|SDF(\mathbf{v}_i) - \text{isoLevel}| < \text{Eps}$, the vertex is considered on the surface [S1, unofficial].
- If $|SDF(\mathbf{v}_1) - SDF(\mathbf{v}_2)| < \text{Eps}$, linear interpolation is undefined; the source returns $\mathbf{p}_1$ [S1, unofficial].
- Narrow-band filtering relies on the SDF being a true distance function; if not, the `HalfCubeDiag` threshold may be inaccurate [S1, unofficial].

## Subtopics

### [SDF to PLY Conversion](2343-sdf-to-ply-conversion.md)
Converts SDF data directly to PLY format without intermediate mesh generation.

### [Two-Step Surface Reconstruction Method](7364-two-step-surface-reconstruction-method.md)
Uses a coarse-to-fine approach for surface reconstruction.

### [Local Hull-Based Surface Construction](11865-local-hull-based-surface-construction.md)
Constructs local convex hulls for surface approximation.

### [Interpolant Induced by Marching Cases](14184-interpolant-induced-by-marching-cases.md)
Uses higher-order interpolants based on Marching Cubes cases.

## Operating characteristics
- **Time Complexity**: Proportional to the number of cubes in the narrow band, which is significantly less than the total number of cubes in the domain for smooth surfaces [S1, unofficial].
- **Memory Complexity**: Proportional to the number of vertices in the narrow band [S1, unofficial].
- **Performance**: Fast due to precomputed lookup tables and narrow-band filtering [S1, unofficial].
- **Strengths**: Efficient for SDFs where the surface is localized; reduces unnecessary computations [S1, unofficial].
- **Limitations**: Requires a valid SDF; narrow-band threshold must be chosen carefully to avoid missing parts of the surface [S1, unofficial].

## Background
The method is part of the `MeshReconstruction` library by Magnus2 [S1, unofficial]. It builds on the classic Marching Cubes algorithm [S1, unofficial]. The library is self-contained, requires C++14, and is licensed under MIT [S1, unofficial].

## Sources
[S1] Magnus2/MeshReconstruction, https://github.com/Magnus2/MeshReconstruction, fetched 2026-10-26 (unofficial)
