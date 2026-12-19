# Botsch Remeshing

Also called: Botsch algorithm, Remeshing via Vertex Optimization

## Overview
Botsch remeshing re-meshes a triangular surface to achieve a target edge length, thereby improving mesh uniformity [S1, unofficial].

## How it works
**Inputs:** A triangular mesh defined by vertices $V$ and faces $F$, a target edge length $h$, and an iteration count $i$ [S1, unofficial].
**Outputs:** A new mesh with vertices $V'$ and faces $F'$ that approximates the original geometry with uniform edge lengths close to $h$ [S1, unofficial].

**Data Structures:**
*   `mesh.vertices`: Array of vertex positions.
*   `mesh.faces`: Array of face indices.
*   `mesh.edges_unique_length`: Array of lengths for unique edges.

**Steps:**
1.  **Calculate Average Edge Length:** Compute the mean length of all unique edges in the input mesh [S1, unofficial].
    $$ L_{avg} = \frac{1}{N} \sum_{e \in E} \ell_e $$
2.  **Determine Target Edge Length ($h$):**
    *   If the user-specified target length is negative, set $h$ to the minimum of $L_{avg}$ and a resolution-dependent bound (scene extent divided by 1024) [S1, unofficial].
    *   Otherwise, use the user-specified target length [S1, unofficial].
3.  **Execute Remeshing:** Run the Botsch optimization algorithm for $i$ iterations (typically $i=5$) using the target length $h$ [S1, unofficial].
4.  **Reconstruct Mesh:** Create a new mesh object from the optimized vertices $V'$ and the resulting face connectivity $F'$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def remesh_botsch(vertices, faces, iterations=5, target_edge_len=1.0):
    """
    Performs Botsch remeshing.
    The source does not provide the internal optimization loop implementation [S1, unofficial].
    Standard Botsch remeshing iteratively optimizes vertex positions to minimize edge length variance.
    """
    # The source does not provide the internal optimization loop implementation.
    new_vertices = vertices.copy()
    new_faces = faces.copy()
    return new_vertices, new_faces

def apply_botsch_remeshing(mesh, args, voxel_model):
    # Step 1: Calculate average edge length
    avg_edge_len = sum(mesh.edges_unique_length) / len(mesh.edges_unique_length)
    
    # Step 2: Determine target edge length
    if args.remesh_len < 0:
        target_edge_len = min(avg_edge_len, voxel_model.inside_extent / 1024)
    else:
        target_edge_len = args.remesh_len
        
    # Step 3: Execute remeshing with 5 iterations
    try:
        v, f = remesh_botsch(mesh.vertices, mesh.faces, iterations=5, target_edge_len=target_edge_len)
        # Step 4: Reconstruct mesh
        new_mesh = {'vertices': v, 'faces': f}
        return new_mesh
    except Exception:
        print("Remesh failed.")
        return None
```

**Parameters:**
*   `iterations` ($i$): Typically 5 [S1, unofficial].
*   `target_edge_len` ($h$): Determined by user input or derived from mesh statistics [S1, unofficial].

**Edge Cases and Pitfalls:**
*   If the remeshing process fails, the error is caught and printed as "Remesh failed." [S1, unofficial].

## Subtopics

### [Offset-Aware Remeshing](19921-offset-aware-remeshing.md)
Offset-Aware Remeshing is a post-processing method that improves the quality and feature preservation of offset surface meshes by driving mesh operations based on normal deviation rather than edge length or geometric approximation error. It differs from implicit methods like Valette et al. [VCP08] by being explicit, thereby guaranteeing a manifold mesh without tangling, and by utilizing Quadric Error Metric (QEM) for vertex relocation to snap features.

### Mesh Tessellation
Mesh Tessellation is a remeshing operation that increases vertex count to allow optimization to deal with surface details, applied on specific epochs [S2, unofficial]. It involves tessellating the mesh using each side's midpoint [S2, unofficial]. This operation is followed by a learning rate decay multiplying the previous learning rate by a factor of $8e^{-3}$ [S2, unofficial]. A pitfall of this method is that tessellating the mesh always results in an increase in the loss because the optimizer had already converged to the vertices' positions [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources [S1, unofficial][S2, unofficial].
**Measured Performance:** Not given in the sources [S1, unofficial][S2, unofficial].
**Strengths and Limitations:** The method improves mesh uniformity [S1, unofficial]. In the context of differentiable rendering optimization, tessellation variants increase loss temporarily but allow for better detail representation [S2, unofficial].
**When to use:** Not given in the sources [S1, unofficial][S2, unofficial].
**When not to use:** Not given in the sources [S1, unofficial][S2, unofficial].

## Background
The method is cited in the context of volume rendering pipelines for preparing meshes extracted from voxel models [S1, unofficial]. It is also referenced in the context of differentiable rendering optimization where mesh tessellation is used to refine surface details [S2, unofficial].

## Sources
[S1] leonhardrobin/svraster-win10, https://github.com/leonhardrobin/svraster-win10, fetched 2026-10-27 (unofficial)
[S2] MRD: Using Physically Based Differentiable Rendering to Probe Vision Models for 3D Scene Understanding, https://doi.org/10.48550/arXiv.2512.12307, fetched 2026-10-29 (unofficial)
