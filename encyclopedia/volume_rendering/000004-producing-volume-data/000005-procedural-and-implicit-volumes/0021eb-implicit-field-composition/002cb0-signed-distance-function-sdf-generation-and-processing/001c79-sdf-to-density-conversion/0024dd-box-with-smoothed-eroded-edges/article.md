# Box with Smoothed/Eroded Edges

Also called: FunctionMakeBox

## Overview
This method converts a Signed Distance Function (SDF) value into a volumetric density for a box primitive, applying a sigmoid-based erosion at the boundaries to soften the edges and adding Perlin noise to roughen the surface [S1, unofficial]. It differs from standard box primitives by explicitly handling the transition from solid to empty space via a smooth falloff rather than a hard cutoff, and it introduces surface detail through noise, distinguishing it from the plain [SDF to Density Conversion](1282-sdf-to-density-conversion.md) which typically applies a uniform sigmoid to the raw distance [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** `InDensity` (float, the base density or SDF-derived value), `P` (FVector or tuple, the 3D point in world space), `InBox` (FBox or tuple of tuples, the bounding box of the primitive) [S1, unofficial].
*   **Output:** `R` (float, the final computed density clamped to [0, 1]) [S1, unofficial].

**Data Structures:**
*   `FBox`: A bounding box defined by minimum and maximum extents (`Min`, `Max`) [S1, unofficial].
*   `FVector`: A 3D vector with components `X`, `Y`, `Z` [S1, unofficial].

**Parameters:**
*   `E = 50`: Box expansion and erosion margin in world units [S1, unofficial].
*   `D = 100`: Sigmoid steepness parameter controlling the smoothness of the eroded edge [S1, unofficial].
*   `NoisePositionScale = 0.005f`: Spatial frequency multiplier for Perlin noise [S1, unofficial].
*   `NoiseValueScale = 0.1`: Amplitude multiplier for Perlin noise for X and Y axes [S1, unofficial].
*   `NoiseValueScaleZ = 0.05`: Amplitude multiplier for Perlin noise for the Z-axis [S1, unofficial].

**Steps:**
1.  **Early Exit:** If `InDensity < 0.5f`, return `InDensity` immediately [S1, unofficial].
2.  **Expand Box:** Define the expanded box boundaries by adding `E` to the maximum extents and subtracting `E` from the minimum extents of `InBox` [S1, unofficial].
3.  **Check Intersection:** Determine if point `P` lies within the expanded box [S1, unofficial]. If `P` is outside the expanded box, the density contribution from this primitive is zero [S1, unofficial]. If inside, initialize `R = 0` [S1, unofficial].
4.  **Compute Axis Falloffs:** For each axis (X, Y, Z), if `P` is within `E` units of the box face, compute a sigmoid density falloff and add Perlin noise [S1, unofficial].
5.  **Combine:** Add the noise to the axis falloff sum [S1, unofficial].
6.  **Clamp:** Clamp the final density `R` to [0, 1] [S1, unofficial].

**Formula:**
$$ D_{axis} = \frac{1}{1 + e^{(C_{face} - P_{coord}) / D}} $$
where $D=100$, $C_{face}$ is the expanded box boundary coordinate, and $P_{coord}$ is the point coordinate along that axis [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def FunctionMakeBox(InDensity, P, InBox, E=50.0, D=100.0, NoisePosScale=0.005, NoiseValScale=0.1):
    # Step 1: Early exit for interior points
    if InDensity < 0.5:
        return InDensity

    # Step 2: Define expanded boundaries (P and InBox expected as tuples/lists: (x,y,z) and ((min_x,min_y,min_z), (max_x,max_y,max_z)))
    InBox_min = InBox[0]
    InBox_max = InBox[1]
    P_x, P_y, P_z = P[0], P[1], P[2]
    
    BoundXP = InBox_max[0] + E
    BoundXN = InBox_min[0] - E
    BoundYP = InBox_max[1] + E
    BoundYN = InBox_min[1] - E
    BoundZP = InBox_max[2] + E
    BoundZN = InBox_min[2] - E

    # Step 3: Check intersection with expanded box
    if not (BoundXN <= P_x <= BoundXP and
            BoundYN <= P_y <= BoundYP and
            BoundZN <= P_z <= BoundZP):
        return 0.0

    R = 0.0

    # Step 4: Compute sigmoid falloff for each axis
    # Formula: D_axis = 1 / (1 + exp((C_face - P_coord) / D))
    def sigmoid_falloff(C_face, P_coord, D):
        return 1.0 / (1.0 + math.exp((C_face - P_coord) / D))

    # X axis
    DensityXP = sigmoid_falloff(BoundXP, P_x, D)
    DensityXN = sigmoid_falloff(BoundXN, P_x, D)
    DensityX = DensityXP + DensityXN

    # Y axis
    DensityYP = sigmoid_falloff(BoundYP, P_y, D)
    DensityYN = sigmoid_falloff(BoundYN, P_y, D)
    DensityY = DensityYP + DensityYN

    # Z axis
    DensityZP = sigmoid_falloff(BoundZP, P_z, D)
    DensityZN = sigmoid_falloff(BoundZN, P_z, D)
    DensityZ = DensityZP + DensityZN

    TotalDensity = DensityX + DensityY + DensityZ

    # Step 5: Add Noise
    N = perlin_noise_3d(P, NoisePosScale, NoiseValScale)

    # Step 6: Combine
    R = TotalDensity + N

    # Step 7: Clamp
    return max(0.0, min(1.0, R))

def perlin_noise_3d(P, pos_scale, val_scale):
    # Standard 3D Perlin noise implementation [G]
    # Scales input coordinates, computes gradient dot products, and interpolates
    # using a quintic curve to produce a smooth pseudo-random value.
    # Returns value scaled by val_scale.
    def fade(t): return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    def lerp(t, a, b): return a + t * (b - a)
    def grad(hash, x, y, z):
        h = hash & 15
        u = x if h < 8 else y
        v = y if h < 4 else (x if h == 12 or h == 14 else z)
        return (u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)
    
    x, y, z = P[0] * pos_scale, P[1] * pos_scale, P[2] * pos_scale
    X, Y, Z = int(math.floor(x)) & 255, int(math.floor(y)) & 255, int(math.floor(z)) & 255
    x -= math.floor(x); y -= math.floor(y); z -= math.floor(z)
    u = fade(x); v = fade(y); w = fade(z)
    
    A = (X + 1) & 255; AA = (A + Y) & 255; AAA = (AA + Z) & 255
    AB = (A + Y + 1) & 255; AAB = (AA + 1 + Z) & 255
    B = (X + 1) & 255; BA = (B + Y) & 255; BAA = (BA + Z) & 255
    BB = (B + Y + 1) & 255; BAB = (BA + 1 + Z) & 255
    
    # Permutation table lookup [G]
    def perm(i): return (i * 16807 + 7) % 256 
    
    p000 = grad(perm(AAA), x, y, z)
    p100 = grad(perm(BAA), x - 1, y, z)
    p010 = grad(perm(AAB), x, y - 1, z)
    p110 = grad(perm(BAB), x - 1, y - 1, z)
    p001 = grad(perm(AAA), x, y, z - 1)
    p101 = grad(perm(BAA), x - 1, y, z - 1)
    p011 = grad(perm(AAB), x, y - 1, z - 1)
    p111 = grad(perm(BAB), x - 1, y - 1, z - 1)
    
    n000 = lerp(w, lerp(v, lerp(u, p000, p100), lerp(u, p010, p110)), lerp(v, lerp(u, p001, p101), lerp(u, p011, p111)))
    return n000 * val_scale
```

**Edge Cases and Pitfalls:**
*   **Precision:** The sigmoid function approaches asymptotes near the expanded boundaries; floating-point precision may cause density to saturate prematurely if `D` is very small [S1, unofficial].
*   **Boundaries:** Points exactly on the expanded boundary coordinates yield a density of 0.5 before noise addition [S1, unofficial].
*   **Noise Scaling:** The Z-axis uses a different amplitude multiplier (`0.05`) than X/Y (`0.1`), which must be accounted for if axis-specific noise is required [S1, unofficial].

## Subtopics

### [Safe Edge Fade](8295-safe-edge-fade.md)
Safe Edge Fade is a boundary condition technique that applies a continuous smoothing function to fade volume density to zero at the edges of a bounding box, preventing the appearance of rectangular blank bands or hard discontinuities. It ensures that the outermost voxels are strictly zero while maintaining continuous attenuation across the transition zone. It is chosen when the volume data is clipped by a bounding box and visual artifacts at the clip plane are undesirable. See [Safe Edge Fade](8295-safe-edge-fade.md).

### Vertical Cylinder with Smoothed Edges
Computes density for a vertical cylinder, applying a sigmoid-based radial erosion and Perlin noise to the cylinder walls [S1, unofficial]. It differs from the box by using radial distance $R = \sqrt{P.X^2 + P.Y^2}$ from the cylinder axis and checking the Z-axis against `Top` and `Bottom` bounds [S1, unofficial]. The formula is $D_{cyl} = \frac{1}{1 + e^{(R_{target} - R_{dist}) / 100}} + N$ where $R_{target}$ is the cylinder radius, $R_{dist}$ is the radial distance from the axis, and $N$ is Perlin noise [S1, unofficial]. Parameters include $E=50$ for margins and specific noise scales [S1, unofficial].

### SDF Primitive Voxelization
Evaluates the distance field for a primitive and places voxels inside the shape [S2, unofficial]. It supports an optional callback `func` to override voxel properties and a `flipNormals` flag to update adjacent voxel normals when empty material is placed [S2, unofficial]. A key pitfall is that shapes generated via distance fields may lose precision or round down when scaled to low-resolution voxel maps (e.g., a 5-voxel tall cylinder may render as 4 voxels tall) [S2, unofficial].

### Rounded Corner Normal Interpolation
Computes smooth normals for rounded voxel corners by blending a local rounded normal with the base face normal using UV coordinates and edge roundness data [S3, unofficial]. It activates if `uSmoothEdgeRadius > 0.0` [S3, unofficial]. It computes `uv = fract(vModelUv)`, determines `edgeRoundness` using a threshold `maxSmoothEdgeRadius` (0.25), and blends the normal using `localNormal` derived from the rounded corner geometry [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The method originates from the UE4VoxelTerrain project, specifically within the `UCudaTerrainGeneratorComponent` class, which implements procedural voxel generation for Unreal Engine 4 [S1, unofficial]. The function `FunctionMakeBox` is part of a suite of primitive generators including `FunctionMakeCaveLayer` and `FunctionMakeVerticalCylinder` [S1, unofficial]. The approach of using sigmoid erosion and Perlin noise for voxel primitives bridges the gap between procedural mathematical shapes and organic-looking voxel art [S1, unofficial].

## Sources
[S1] bw2012/UE4VoxelTerrain, https://github.com/bw2012/UE4VoxelTerrain, fetched 2026-10-26 (unofficial)
[S2] frozein/DoonEngine, https://github.com/frozein/DoonEngine, fetched 2026-10-26 (unofficial)
[S3] aresrpg/aresrpg-engine, https://github.com/aresrpg/aresrpg-engine, fetched 2026-10-27 (unofficial)
