# Complex Face and Edge Criterion

Also called: Complexity Detection

## Overview
The Complex Face and Edge Criterion is a boundary geometry classification method used to detect voxel cells containing surface pieces smaller than the current subdivision level, ensuring that neighbor-based culling does not incorrectly prune internal geometry of complex blocks [S1]. It distinguishes itself from simple homogeneity checks by identifying topological complexities—specifically, non-manifold configurations induced by multiple surface intersections on a single edge or fragmented surface patches on a face [S1]. This method serves as a prerequisite for [Boundary Geometry Classification](5435-boundary-geometry-classification.md), allowing the renderer to safely apply culling only to geometry on the voxel cell boundary planes while preserving internal complexity [S1].

## How it works
The method operates by analyzing the intersection of the implicit surface $\partial V$ with the faces and edges of a voxel cell $C$ [S1]. It ensures that all cells intersected by $\partial V$ are processed by restricting checks to voxels belonging to cell faces [S1].

**Inputs:**
- A voxel cell $C$ with defined vertices, edges, and faces [S1].
- The implicit surface function or signed distance field defining $\partial V$ [S1].
- A classification of each vertex $v$ of the cell as either inside or outside the surface [S1].

**Outputs:**
- A boolean flag indicating if the cell is complex (requires further subdivision or special handling) [S1].
- Identification of complex faces and complex edges [S1].

**Data Structures:**
- **Vertex State:** A bitmask or boolean array of size 8 (for a hexahedral cell) storing the inside/outside status of each vertex [G].
- **Face Components:** A list of connected components of voxels on each of the 6 faces of the cell [S1].
- **Edge Intersections:** A count of intersections per edge [S1].

**Steps:**

1. **Classify Vertices:** Determine the state (inside/outside) for all 8 vertices of cell $C$ relative to $\partial V$ [S1].
2. **Identify Homogeneous Faces:** A face is homogeneous if all 4 of its constituent vertices share the same state (all inside or all outside) [S1]. If a face is not homogeneous, it is intersected by the surface and inherently requires subdivision [S1].
3. **Extract Connected Components (Complex Face Check):** For each homogeneous face, extract the connected components of the voxels contained within that face [S1]. If a homogeneous face contains more than one connected component of surface-intersecting voxels, the face is classified as complex [S1].
4. **Check Edge Intersections (Complex Edge Check):** For each of the 12 edges of the cell, determine the number of times the edge intersects $\partial V$ [S1]. An edge is classified as a complex edge if it intersects $\partial V$ more than once [S1]. Multiple intersections on a single edge induce non-manifold surfaces [S1].
5. **Determine Cell Complexity:** Cell $C$ is complex if at least one of its faces is a complex face (as defined in Step 3), OR at least one of its edges is a complex edge (as defined in Step 4) [S1].
6. **Action:** If $C$ is complex, it must be subdivided or processed with higher resolution to capture the fine details [S1]. If $C$ is not complex and is homogeneous, it may be culled or simplified depending on the parent [Boundary Geometry Classification](5435-boundary-geometry-classification.md) logic [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_cell_complex(cell, surface_function, face_sample_density=4):
    """
    Determines if a voxel cell contains complex geometry requiring subdivision.
    
    Args:
        cell: Object containing 8 vertices, 12 edges, 6 faces.
        surface_function: Function f(v) returning signed distance or boolean inside/outside.
        face_sample_density: Number of sample points per axis on a homogeneous face [G].
        
    Returns:
        bool: True if the cell is complex, False otherwise.
    """
    # Step 1: Classify vertices
    vertex_states = [surface_function(v) < 0 for v in cell.vertices]
    
    # Step 2 & 3: Check Faces
    for face in cell.faces:
        # Get states of the 4 vertices of this face
        face_vertex_states = [vertex_states[v_idx] for v_idx in face.vertices]
        
        # Check if face is homogeneous (all inside or all outside)
        if all(face_vertex_states) or not any(face_vertex_states):
            # Face is homogeneous.
            # [S1] Extract connected components of voxels contained in this face.
            # [G] Implementation detail: Sample a grid on the face interior to 
            # detect disjoint surface patches. The exact sampling density is not 
            # specified in the sources.
            if count_surface_components_on_face(face, surface_function, face_sample_density) > 1:
                return True
        else:
            # Face is inhomogeneous (surface passes through it).
            # This inherently requires subdivision.
            return True

    # Step 4: Check Edges
    for edge in cell.edges:
        # Check if edge intersects surface more than once
        if count_edge_intersections(edge, surface_function) > 1:
            return True
            
    return False

def count_surface_components_on_face(face, surface_function, density):
    """
    Checks if a homogeneous face contains fragmented surface components.
    [S1] "extracting the connected components of the voxels contained in 
    every homogeneous cell face"
    """
    # [G] Standard implementation: Generate a 2D grid of points on the face,
    # query the surface function, and run a connected-components algorithm 
    # (e.g., Union-Find or BFS) on the sign changes to count disjoint patches.
    # Not given in the sources.
    return 1

def count_edge_intersections(edge, surface_function):
    """
    Checks if an edge intersects the surface more than once.
    """
    # [G] For a straight line segment, if endpoints have different signs, 
    # there is exactly 1 intersection (by IVT). 
    # If endpoints have same sign, there are 0 or an even number of intersections.
    # To detect > 1, we must sample the edge.
    v1, v2 = edge.vertices
    s1 = surface_function(v1)
    s2 = surface_function(v2)
    
    if s1 * s2 < 0:
        return 1 # Exactly 1 intersection (assuming monotonicity locally)
    
    # If same sign, check for internal intersections
    # Sample mid-point
    mid = (v1 + v2) / 2.0
    s_mid = surface_function(mid)
    
    # If mid-point has different sign, there are 2 intersections
    if s1 * s_mid < 0:
        return 2
        
    return 0
```

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** Detecting multiple intersections on an edge requires careful sampling or root-finding, as standard vertex classification only detects sign changes at endpoints [S1].
- **Non-manifoldness:** Complex edges specifically detect configurations inducing non-manifold surfaces, which are problematic for mesh extraction [S1].

## Subtopics

### Non-manifold Pruning
A post-processing step to prune small non-manifold branches (thin protrusions) and improve structural integrity by removing faces arising from locally inconsistent voxel configurations [S2]. It is applied after mesh extraction to handle artifacts that the Lookup Table (LUT) might generate, avoiding the need to complicate the V2M lookup table design during extraction [S2].
- **Definition:** A face is identified for removal if it satisfies two conditions: (1) all three of its constituent vertices lie on either non-manifold edges or open boundary edges, AND (2) the face itself contains an open boundary edge [S2].
- **Step:** Examine all faces that contain any vertex on non-manifold edges. Identify faces meeting the two conditions above [S2]. Repeat the removal process until no more faces can be removed [S2].
- **When to choose:** Use when the mesh extraction method (e.g., Dual Contouring over Expanded Cubes) produces redundant non-manifold structures, as handling them during extraction would significantly complicate the V2M lookup table design [S2].

### Local Complexity Test (Voxel Filtering)
A local complexity test to verify that a candidate voxel contains a single, nearly planar surface patch, ensuring the pivot token is well-defined and numerically stable [S3, unofficial].
- **Definition:** A voxel is labeled as ambiguous if the normals of probed sub-voxel locations exhibit strong directional inconsistency (indicating multi-sheet or topologically complex regions) or if the probed points deviate noticeably from a single plane (indicating high curvature) [S3, unofficial].
- **Step:** Probe multiple sub-voxel locations within each candidate voxel and query their closest surface points and corresponding triangle normals [S3, unofficial]. Label the voxel as ambiguous if conditions are met [S3, unofficial].
- **Parameters:** Normal-consistency threshold: 0.9 (providing approximately a 25° tolerance for the topological check) [S3, unofficial]. Planarity tolerance: 5% of the voxel size, used to filter high-curvature regions [S3, unofficial].
- **Pitfall:** Voxels containing multi-sheet or topologically complex regions are filtered out to prevent ambiguous pivot placement and ensure locally planar assumptions hold [S3, unofficial].

### Disk Criterion
A criterion to stop subdivision when the offset surface within a cell is topologically equivalent to a disk (genus 0), reducing computational overhead in simple regions [S4].
- **Definition:** A cell is not subdivided if the offset surface is topologically equivalent to a disk [S4].
- **Step:** Construct a sphere with radius $\delta$ for every projection point $\tilde{p}_i$ (from Intersection Criterion) [S4]. Check if the set of spheres has a non-empty intersection [S4]. If yes, the union of triangle offset surfaces forms a star domain [S4]. Find a point with distance to all primitives smaller than the offset by constructing the minimal sphere containing all projection points [S4]. If this sphere's radius is smaller than the offset, an intersection exists [S4]. Perform a cheap test: if all triangles share a vertex, trivially guarantee non-empty intersection [S4]. If all cell corners are located on the same side of the offset, subdivide the cell further to ensure Dual Contouring can reconstruct the genus 0 object [S4].
- **Pitfall:** For creases subtending very small angles, Dual Contouring may yield wrong topology [S4]. Subdivide if offset normals within the cell vary by more than 120 degrees [S4]. For very sharp creases, topological correctness is not guaranteed; the output may contain small holes or disconnected islands [S4].

## Operating characteristics
- **Time Complexity:** The complexity check involves iterating over faces and edges of a cell [S1]. Checking edge intersections requires sampling or root-finding, which is constant time per cell but depends on the sampling density for multi-intersection detection [G]. The connected component extraction on faces is also constant time per cell (6 faces, 4 vertices each) [S1].
- **Memory Complexity:** Minimal additional memory per cell, requiring storage of vertex states and potentially a small buffer for connected component tracking [S1].
- **Measured Performance:** Not given in the sources.
- **Scaling:** The method scales with the number of cells in the octree [S1]. It prevents unnecessary subdivision of simple cells, thereby reducing the total number of cells and memory usage [S1].
- **Strengths:** Ensures topological correctness by detecting non-manifold configurations and small surface features that simple homogeneity checks might miss [S1].
- **Limitations:** Requires robust surface intersection detection, especially for multiple intersections on edges [S1].
- **When to use:** Use when extracting surfaces from volumetric data where topological fidelity is critical and simple culling might remove valid small features or create non-manifold artifacts [S1].

## Background
The Complex Face and Edge Criterion was introduced in the context of adaptive surface extraction from anisotropic volumetric data using generalized octrees [S1]. It is part of an iterative top-bottom octree construction algorithm that builds the tree based on the topological and geometrical characteristics of the surface $\partial V$ [S1]. The method allows for efficient neighbor-based culling by ensuring that only geometry on the voxel cell boundary planes is considered for culling, while internal geometry of complex blocks remains untouched [S1].

## Sources
[S1] Adaptive surface extraction from anisotropic volumetric data: contouring on generalized octrees, https://doi.org/10.1007/s12243-013-0369-4, fetched 2026-10-29
[S2] Dual Contouring over Expanded Cubes (DCx) for Zero-Level Set Extraction from Neural Unsigned Distance Functions, https://doi.org/10.1145/3811388, fetched 2026-11-06
[S3] P2Voxel: Pyramid Pivot Voxelization for 3D Mesh Tokenization, https://doi.org/10.48550/arxiv.2608.07549, fetched 2026-10-26 (unofficial)
[S4] Feature-Preserving Offset Mesh Generation from Topology-Adapted Octrees, https://doi.org/10.1111/cgf.14906, fetched 2026-10-26
