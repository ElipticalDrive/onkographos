# Normal-based Contextual Shading

Also called: Chen et al. shading, Contextual Shading

## Overview
Normal-based Contextual Shading is an object-space shading technique applied to isosurfaces to estimate surface normals based on the local pattern of surface voxels, providing superior visual quality compared to image-space depth-gradient shading [S1, unofficial][S2, unofficial]. It sets itself apart from its parent [Deferred Shading for Isosurfaces](867-deferred-shading-for-isosurfaces.md) by using a discrete, lookup-table-based approach derived from cuberille topology rather than continuous gradient or Hessian computations [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A binary voxel grid representing the isosurface (cuberille representation) and the set of closest intersection points for each pixel [S1, unofficial][S2, unofficial].
*   **Output:** A normal vector $\mathbf{n}$ for each surface voxel face to be used in lighting calculations [S2, unofficial][S3, unofficial].

**Data Structures:**
*   **Lookup Table (LUT):** A pre-computed table mapping specific local voxel configurations to normal vectors, containing entries for the 25 distinct normal patterns identified by Kaufman [S2, unofficial].
*   **Voxel Neighborhood:** A fixed region centered on the target voxel face, specifically examining the target face and its four edge-connected neighbors [S2, unofficial][S3, unofficial].

**Steps:**
1.  **Identify Surface Face:** For each pixel, retrieve the closest intersection point $(x, y, z)$ on the isosurface and determine which of the six voxel faces (positive/negative x, y, or z) intersects the ray [S1, unofficial][S3, unofficial].
2.  **Sample Neighborhood:** Examine the orientation of the intersected face and the orientations of the four faces edge-connected to it within the voxel grid [S3, unofficial].
3.  **Pattern Matching:** Map the binary configuration of these five faces (surface or non-surface) to an index in the pre-calculated Lookup Table [S2, unofficial].
4.  **Retrieve Normal:** Retrieve the corresponding normal vector $\mathbf{n}$ from the LUT [S2, unofficial].
5.  **Shading:** Use $\mathbf{n}$ in the final shading pass (e.g., Phong or Blinn-Phong model) [S1, unofficial].

**Formulas:**
The normal $\mathbf{n}$ is not computed via differentiation but retrieved:
$$ \mathbf{n} = \text{LUT}(\text{pattern}(x, y, z)) $$
Where $\text{pattern}(x, y, z)$ is the discrete configuration of the target face and its four edge-connected neighbors [S2, unofficial][S3, unofficial].

**Parameters:**
*   **Voxel Neighborhood Size:** Fixed to the immediate edge-connected neighbors (5 faces total) [S2, unofficial][S3, unofficial].
*   **Distinct Normals:** The model results in only 25 distinct normals [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Limited Normal Variety:** With only 25 distinct normals, the method is insufficient for complex geometries, leading to faceted or blocky appearance [S2, unofficial].
*   **Orientation Error:** Since a voxel face has only six possible orientations, the error in the approximated normal can be significant [S3, unofficial].
*   **Cuberille Assumption:** The method assumes a cuberille representation; it does not apply directly to standard voxel grids without topological interpretation [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normal_based_contextual_shading(voxel_grid, intersection_points):
    """
    voxel_grid: 3D boolean array, True if voxel is inside/isosurface boundary.
    intersection_points: List of (x, y, z, face_index) for each pixel.
    face_index: 0-5 representing +/- x, +/- y, +/- z face.
    """
    # Precomputed LUT mapping 5-face patterns to normals [S2, unofficial].
    # Exact entries are not provided in the sources; they are derived from cuberille topology.
    lookup_table = {}

    normals = []
    for point in intersection_points:
        x, y, z, face_idx = point
        
        # Step 1 & 2: Identify surface face and sample neighborhood
        target_face_on_surface = is_face_on_surface(voxel_grid, x, y, z, face_idx)
        neighbor_faces = get_edge_connected_faces(x, y, z, face_idx)
        
        # Step 3: Pattern Matching
        pattern = [target_face_on_surface]
        for nf in neighbor_faces:
            nx, ny, nz, n_face_idx = nf
            pattern.append(is_face_on_surface(voxel_grid, nx, ny, nz, n_face_idx))
        
        # Step 4: Retrieve Normal
        normal = lookup_table.get(tuple(pattern), (0.0, 0.0, 1.0)) # [G] Default fallback
        normals.append(normal)
        
    return normals

def is_face_on_surface(grid, x, y, z, face_idx):
    # [G] Implementation detail: In a binary grid, a face is on the surface 
    # if the voxel at (x,y,z) is solid and the adjacent voxel across the face is void,
    # or vice versa. Assuming standard solid/void representation.
    voxel = grid[x, y, z]
    if face_idx == 0: # +x
        neighbor = grid[x+1, y, z]
    elif face_idx == 1: # -x
        neighbor = grid[x-1, y, z]
    elif face_idx == 2: # +y
        neighbor = grid[x, y+1, z]
    elif face_idx == 3: # -y
        neighbor = grid[x, y-1, z]
    elif face_idx == 4: # +z
        neighbor = grid[x, y, z+1]
    elif face_idx == 5: # -z
        neighbor = grid[x, y, z-1]
    else:
        return False
        
    return voxel != neighbor

def get_edge_connected_faces(x, y, z, face_idx):
    # [G] Returns the coordinates and face indices of the 4 faces 
    # that share an edge with the target face at (x,y,z) with orientation face_idx.
    faces = []
    if face_idx in (0, 1): # +/- x faces
        faces.extend([(x, y, z, 2), (x, y, z, 3), (x, y, z, 4), (x, y, z, 5)])
    elif face_idx in (2, 3): # +/- y faces
        faces.extend([(x, y, z, 0), (x, y, z, 1), (x, y, z, 4), (x, y, z, 5)])
    elif face_idx in (4, 5): # +/- z faces
        faces.extend([(x, y, z, 0), (x, y, z, 1), (x, y, z, 2), (x, y, z, 3)])
    return faces
```

## Subtopics

### [Depth-Gradient Shading](6618-depth-gradient-shading.md)
Depth-gradient shading is an image-based technique that approximates surface gradients by calculating differences between the depths of a given pixel and its neighbors in the z-buffer. It provides depth cues for binary models by computing normal vectors based on depth value gradients in neighboring screen pixels. Unlike its parent, [Normal-based Contextual Shading](6617-normal-based-contextual-shading.md), which computes normals in object space for higher accuracy, depth-gradient shading operates entirely in image space.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per pixel for normal lookup after pre-computation, as it relies on a fixed-size neighborhood and LUT access [S2, unofficial].
*   **Memory Complexity:** $O(1)$ for the LUT (25 entries), plus storage for the voxel grid [S2, unofficial].
*   **Measured Performance:** Not given in the sources [S2, unofficial].
*   **Strengths:** Fast, simple to implement, object-space accuracy better than image-space depth gradients [S1, unofficial].
*   **Limitations:** Limited to 25 distinct normals, causing visible artifacts on complex geometries; significant approximation error due to discrete face orientations [S2, unofficial][S3, unofficial].
*   **When to use:** Binary voxel data where performance is critical and geometry is simple or blocky [S2, unofficial].
*   **When not to use:** Complex, smooth geometries requiring high-fidelity normals [S2, unofficial].

## Background
Normal-based Contextual Shading was proposed by Chen et al. in 1985 based on a cuberille volume representation [S2, unofficial]. It was developed as an object-space alternative to image-space techniques to improve shading quality [S1, unofficial]. The method relies on the topological properties of cuberille structures, where surface normals are inferred from the local arrangement of voxel faces [S2, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
[S2] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)
[S3] PDF Volume Visualization: Principles and Advances, https://courses.cs.duke.edu/spring03/cps296.8/papers/KaufmanVolumeVisualization.pdf, fetched 2026-10-28 (unofficial)
