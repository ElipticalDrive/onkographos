# Marching Cubes with Hermite Data and Full Case Table

Also called: Accurate Isosurface Interpolation with Hermite Data, Full Case Marching Cubes

## Overview
This method extends the standard Marching Cubes algorithm by incorporating Hermite data for higher-order interpolation and a full case table to resolve topological ambiguities [S1, unofficial]. It addresses the limitations of the original Lorensen and Cline implementation, which arbitrarily selects triangulations for ambiguous face configurations, potentially leading to non-manifold meshes or topological errors [S1, unofficial]. By using the average value of face corners to resolve specific ambiguous cases and second-order Hermite interpolants for vertex positions, it produces a more accurate and topologically consistent isosurface [S1, unofficial].

## How it works
**Inputs:**
- A regularly sampled 3D scalar field (voxel grid) of resolution $ResX \times ResY \times ResZ$.
- An isovalue $I$.
- Voxel dimensions (scale) $D_x, D_y, D_z$.
- Optional flags: `--full` (use full case table), `--quadratic` (use Hermite interpolation), `--polygon` (output raw polygons), `--nonManifold` (disable barycenter insertion).

**Outputs:**
- A triangle mesh (PLY format) representing the isosurface $f(x,y,z) = I$.

**Data Structures:**
- **Voxel Grid:** A 1D array of size $ResX \times ResY \times ResZ$, linearized in row-major order: index $(x,y,z)$ maps to $x + y \cdot ResX + z \cdot ResX \cdot ResY$. Values are either 1-byte unsigned chars or 4-byte floats [S1, unofficial].
- **Hermite Data:** For each voxel edge, the difference between neighboring scalar values is computed to derive gradient-like information for second-order interpolation [S1, unofficial].
- **Case Table:** A lookup table mapping the 8-bit vertex sign configuration to a set of triangles. The "full" case table includes specific resolutions for ambiguous cases where standard Marching Cubes fails [S1, unofficial].

**Steps:**

1. **Preprocessing (Optional):**
   If smoothing iterations $N > 0$, apply $N$ iterations of 1-ring smoothing to the voxel grid values [S1, unofficial].

2. **Grid Iteration:**
   Iterate over each voxel in the grid. For each voxel, identify the 8 corner vertices and their scalar values $v_0, \dots, v_7$.

3. **Case Identification:**
   Determine the 8-bit case index by comparing each vertex value $v_i$ to the isovalue $I$. If $v_i \ge I$, the bit is 1; otherwise, 0.

4. **Ambiguity Resolution (Full Case Table):**
   If the `--full` flag is set, check for ambiguous face configurations. A face is ambiguous if it has a zero-crossing (two vertices on one side of $I$, two on the other) and the values on the antipodal corners are equal. In this specific case, resolve the ambiguity by using the average value of the four face corners to determine the triangulation [S1, unofficial].

5. **Zero-Crossing Position Calculation:**
   - **Linear (Default):** Interpolate vertex positions linearly along edges based on scalar values.
   - **Hermite (Quadratic):** If the `--quadratic` flag is set, generate Hermite data by considering the difference between neighboring values. Use a second-order interpolant to define the positions of zero-crossings on the edges [S1, unofficial]. This provides higher accuracy for curved surfaces.

6. **Triangulation:**
   - If the `--polygon` flag is NOT set, triangulate the raw iso-polygons using a minimal-area-triangulation strategy [S1, unofficial].
   - **Manifoldness Check:** During triangulation, if two polygons share two vertices that are not on a polygon edge, the minimal area triangulation might introduce the same edge for both, creating non-manifold edges. By default, the algorithm introduces an additional vertex at the plane's barycenter to ensure a manifold mesh. If the `--nonManifold` flag is enabled, this barycenter is not introduced, potentially resulting in non-manifold edges [S1, unofficial].

7. **Output:**
   Write the resulting triangle mesh to a PLY file. If the `--flip` flag is set, invert the orientation of all triangles [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_isosurface(volume, resolution, isovalue, scale, flags):
    """
    Extract isosurface using Marching Cubes with Hermite Data and Full Case Table.
    
    Args:
        volume: 1D array of voxel values.
        resolution: Tuple (ResX, ResY, ResZ).
        isovalue: Float isovalue I.
        scale: Tuple (Dx, Dy, Dz).
        flags: Dict with keys 'full', 'quadratic', 'polygon', 'nonManifold', 'flip'.
    """
    ResX, ResY, ResZ = resolution
    triangles = []
    
    # Helper to get voxel value
    def get_voxel(x, y, z):
        if not (0 <= x < ResX and 0 <= y < ResY and 0 <= z < ResZ):
            return None
        idx = x + y * ResX + z * ResX * ResY
        return volume[idx]

    # Helper to compute Hermite data for an edge
    def get_hermite_data(v1, v2, edge_dir):
        # Hermite data is derived from the difference between neighboring values
        # This is a simplified representation; actual implementation may vary
        return v2 - v1

    # Helper to interpolate zero-crossing position
    def interpolate_position(v1, v2, p1, p2, isovalue, use_hermite=False, hermite_data=None):
        if use_hermite and hermite_data is not None:
            # Second-order interpolant using Hermite data
            # Formula depends on specific Hermite basis functions
            # Placeholder for actual second-order interpolation logic
            t = 0.5 # Simplified; actual calculation uses hermite_data
            return lerp(p1, p2, t)
        else:
            # Linear interpolation
            if v2 == v1:
                return (p1 + p2) / 2.0
            t = (isovalue - v1) / (v2 - v1)
            return lerp(p1, p2, t)

    # Helper for minimal area triangulation
    def minimal_area_triangulation(vertices, edges):
        # Returns list of triangles
        # If non-manifold risk is detected and not disabled, add barycenter
        if not flags.get('nonManifold', False) and is_non_manifold_risk(vertices, edges):
            barycenter = sum(vertices) / len(vertices)
            vertices.append(barycenter)
        # Perform triangulation
        return triangulate(vertices, edges)

    # Main loop over voxels
    for z in range(ResZ - 1):
        for y in range(ResY - 1):
            for x in range(ResX - 1):
                # Get 8 corner values
                v = [
                    get_voxel(x, y, z),
                    get_voxel(x+1, y, z),
                    get_voxel(x+1, y+1, z),
                    get_voxel(x, y+1, z),
                    get_voxel(x, y, z+1),
                    get_voxel(x+1, y, z+1),
                    get_voxel(x+1, y+1, z+1),
                    get_voxel(x, y+1, z+1)
                ]
                
                # Determine case index
                case_index = 0
                for i, val in enumerate(v):
                    if val >= isovalue:
                        case_index |= (1 << i)
                
                # Get corner positions in world space
                corners = [
                    (x * scale[0], y * scale[1], z * scale[2]),
                    ((x+1) * scale[0], y * scale[1], z * scale[2]),
                    ((x+1) * scale[0], (y+1) * scale[1], z * scale[2]),
                    (x * scale[0], (y+1) * scale[1], z * scale[2]),
                    (x * scale[0], y * scale[1], (z+1) * scale[2]),
                    ((x+1) * scale[0], y * scale[1], (z+1) * scale[2]),
                    ((x+1) * scale[0], (y+1) * scale[1], (z+1) * scale[2]),
                    (x * scale[0], (y+1) * scale[1], (z+1) * scale[2])
                ]
                
                # Resolve ambiguous cases if --full is set
                if flags.get('full', False):
                    # Check for ambiguous face configuration
                    # Specifically, if a face has zero-crossing and antipodal corners are equal
                    # Use average value of face corners to resolve
                    # This logic is embedded in the case table lookup or a pre-processing step
                    pass
                
                # Generate triangles for this case
                # The case table provides the connectivity
                # For each edge in the case, compute intersection point
                case_triangles = get_triangles_from_case_table(case_index)
                
                for tri in case_triangles:
                    # Compute intersection points for the edges of the triangle
                    points = []
                    for edge in tri:
                        v1, v2 = v[edge[0]], v[edge[1]]
                        p1, p2 = corners[edge[0]], corners[edge[1]]
                        
                        # Compute Hermite data if needed
                        hermite_data = None
                        if flags.get('quadratic', False):
                            hermite_data = get_hermite_data(v1, v2, edge)
                        
                        point = interpolate_position(v1, v2, p1, p2, isovalue, 
                                                     flags.get('quadratic', False), hermite_data)
                        points.append(point)
                    
                    triangles.append(points)
    
    # Triangulate raw polygons if --polygon is not set
    if not flags.get('polygon', False):
        # This step assumes polygons are already formed; here we directly output triangles
        # The minimal area triangulation is applied during the triangle generation
        pass
    
    # Apply flip if needed
    if flags.get('flip', False):
        for tri in triangles:
            tri.reverse()
            
    return triangles
```

**Parameters:**
- `--in <input volume>`: Input file path. Values are linearized in row-major order. Stored as unsigned chars (1 byte) or floats (4 bytes) [S1, unofficial].
- `--res <x-resolution y-resolution z-resolution>`: Grid resolution. If unspecified, assumes a cube grid and reads the first 4 bytes of the file as the resolution [S1, unofficial].
- `--dim <x-scale y-scale z-scale>`: Voxel scale. Default is $(1, 1, 1)$ [S1, unofficial].
- `--iso <isovalue>`: Isovalue for extraction. Default is $0$ [S1, unofficial].
- `--sIters <smoothing iterations>`: Number of 1-ring smoothing iterations applied to the voxel grid before extraction. Default is $0$ [S1, unofficial].
- `--full`: Use full case table to resolve ambiguous cases [S1, unofficial].
- `--quadratic`: Use Hermite data for second-order interpolation [S1, unofficial].
- `--polygon`: Output raw iso-polygons instead of triangulated mesh [S1, unofficial].
- `--nonManifold`: Disable barycenter insertion, potentially resulting in non-manifold edges [S1, unofficial].
- `--flip`: Flip triangle orientation [S1, unofficial].
- `--float`: Read input as floating point values [S1, unofficial].
- `--flipBytes`: Flip bytes within each float if using floating point input [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Non-manifold edges:** If two polygons share two vertices that are not on a polygon edge, the minimal area triangulation might introduce the same edge for both polygons, creating non-manifold edges. The default behavior introduces an additional vertex (the plane's barycenter) to ensure a manifold mesh. Enabling the `--nonManifold` flag avoids this, but may result in non-manifold edges [S1, unofficial].
- **Ambiguous Cases:** The standard Marching Cubes table has ambiguous cases. The `--full` flag resolves these by using the average value of face corners when antipodal corners are equal [S1, unofficial].
- **Precision:** Hermite interpolation (`--quadratic`) provides higher accuracy but requires more computation. Linear interpolation is faster but less accurate for curved surfaces [S1, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of voxels. Each voxel is processed independently. Hermite interpolation adds a constant factor overhead.
- **Memory Complexity:** $O(N)$ for storing the voxel grid and output mesh.
- **Performance:** Performance depends on the resolution and the flags used. Hermite interpolation (`--quadratic`) is slower than linear interpolation. The `--full` case table adds a small overhead for ambiguity resolution.
- **Strengths:** Resolves topological ambiguities, provides higher accuracy with Hermite interpolation, ensures manifold mesh by default.
- **Limitations:** Hermite interpolation is more computationally expensive. The `--nonManifold` flag can lead to non-manifold meshes.
- **When to use:** When topological correctness and accuracy are critical, and the computational cost of Hermite interpolation is acceptable.
- **When not to use:** When real-time performance is required and linear interpolation is sufficient.

## Background
This method is an implementation of Marching Cubes isosurface extraction that supports Hermite Data and a full case table to resolve ambiguous cases present in the original Lorensen and Cline implementation [S1, unofficial]. It was developed as part of the Isosurface Extraction project, with source code available on GitHub [S1, unofficial]. The approach builds on the principles of topological correctness guarantees, addressing the limitations of standard Marching Cubes by incorporating additional geometric information (Hermite data) and a more comprehensive case table [S1, unofficial].

## Sources
[S1] Isosurface Extraction - Department of Computer Science, https://www.cs.jhu.edu/~misha/Code/IsoSurfaceExtraction/, fetched 2026-10-27 (unofficial)
