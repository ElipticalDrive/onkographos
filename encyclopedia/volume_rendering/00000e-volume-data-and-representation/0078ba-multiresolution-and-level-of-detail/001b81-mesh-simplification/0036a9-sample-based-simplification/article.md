# Sample-based Simplification

Also called: HAVS-based Simplification

## Overview
Sample-based simplification reduces geometric complexity during volume rendering by selectively discarding internal triangles while preserving boundary triangles [S1, unofficial][S2, unofficial][S3, unofficial]. Unlike domain-based simplification, which resamples the spatial domain via edge collapses, this approach removes geometric primitives directly based on a precomputed importance metric [S1, unofficial][S2, unofficial][S3, unofficial]. It is designed for the HAVS volume rendering system, allowing interactive performance by dynamically adjusting the number of rendered internal triangles during interaction [S1, unofficial][S2, unofficial][S3, unofficial].

## How it works
The method operates on the triangle faces of a tetrahedral mesh [S3, unofficial]. The core strategy is to maintain the original mesh topology but render only a subset of its triangles, determined by a priority list generated in a preprocessing phase [S1, unofficial][S2, unofficial][S3, unofficial].

### Inputs and Outputs
*   **Input:** A tetrahedral mesh $\mathcal{M}$ consisting of tetrahedra, where each tetrahedron has 4 triangular faces [S3, unofficial].
*   **Output:** A simplified rendering pipeline that draws a subset of triangles $T_{render} \subset T_{all}$ such that $T_{boundary} \subseteq T_{render}$ [G].

### Data Structures
1.  **Triangle List:** A list of all triangular faces in the mesh [G]. Each entry $i$ contains:
    *   `index`: Unique identifier for the triangle.
    *   `vertices`: Indices of the 3 vertices defining the triangle.
    *   `is_boundary`: Boolean flag, true if the triangle is shared by only one tetrahedron (or is on the mesh boundary) [G].
    *   `importance_score`: A float value computed during preprocessing [S1, unofficial][S2, unofficial][S3, unofficial].
2.  **Sorted Index List:** An array of triangle indices sorted in descending order of `importance_score` [S1, unofficial][S2, unofficial][S3, unofficial].

### Preprocessing Step
1.  **Identify Boundary Triangles:** Iterate through all tetrahedra [G]. For each tetrahedron, identify its 4 faces [G]. A face is marked as a boundary triangle if it is not shared with an adjacent tetrahedron [G].
2.  **Compute Importance Scores:** For each internal triangle (shared by two tetrahedra), compute an importance score [S1, unofficial][S2, unofficial][S3, unofficial]. The sources mention that "several heuristics are explored" to determine importance, but do not specify the exact mathematical formulas [S1, unofficial][S2, unofficial][S3, unofficial].
3.  **Sort:** Create a list of all internal triangle indices and sort them by `importance_score` in descending order [S1, unofficial][S2, unofficial][S3, unofficial].

### Rendering Step (Interaction)
1.  **Determine Budget:** Calculate the maximum number of internal triangles $N_{internal}$ to render [S1, unofficial][S2, unofficial][S3, unofficial]. The number is dynamically adjusted during interaction [S1, unofficial][S2, unofficial][S3, unofficial].
2.  **Select Triangles:**
    *   Add all boundary triangles to the render list [S1, unofficial][S2, unofficial][S3, unofficial].
    *   Take the top $N_{internal}$ indices from the sorted internal triangle list [S1, unofficial][S2, unofficial][S3, unofficial].
3.  **Render:** Draw the selected triangles using the HAVS volume rendering system [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_mesh(tetrahedral_mesh):
    boundary_indices = []
    internal_indices = []
    face_ownership = {}
    face_counter = 0
    
    for tet in tetrahedral_mesh.tetrahedra:
        faces = [
            frozenset([tet.v0, tet.v1, tet.v2]),
            frozenset([tet.v0, tet.v1, tet.v3]),
            frozenset([tet.v0, tet.v2, tet.v3]),
            frozenset([tet.v1, tet.v2, tet.v3])
        ]
        for face in faces:
            face_ownership[face] = face_ownership.get(face, 0) + 1
            
    for face, count in face_ownership.items():
        # [G] Heuristic not specified in sources [S1, unofficial][S2, unofficial][S3, unofficial]
        score = 0.0 
        if count == 1:
            boundary_indices.append(face_counter)
        else:
            internal_indices.append((score, face_counter))
        face_counter += 1
                
    internal_indices.sort(key=lambda x: x[0], reverse=True)
    return boundary_indices, internal_indices

def render_simplified(boundary_indices, internal_indices, frame_budget_ms):
    # [G] Standard placeholder: estimate triangles per millisecond from previous frame
    triangles_per_ms = 1.0 
    n_internal = int(frame_budget_ms * triangles_per_ms)
    
    render_list = []
    render_list.extend(boundary_indices)
        
    for i in range(min(n_internal, len(internal_indices))):
        score, idx = internal_indices[i]
        render_list.append(idx)
        
    # [G] Standard placeholder: project and rasterize render_list
    return render_list
```

### Edge Cases and Pitfalls
*   **Degenerate Input:** If the mesh has no internal triangles (e.g., a surface mesh), the method reduces to rendering all triangles [G].
*   **Precision:** The importance score computation must be robust to floating-point errors when determining face sharing. Using `frozenset` of vertex indices is recommended for exact matching [G].

## Subtopics

### Multiple-Choice Mesh Decimation
A Monte-Carlo algorithm for simplifying meshes that selects a constant number of edges (e.g., 10) at random and collapses the one with the least error, instead of using a priority queue [S4, unofficial]. For sufficiently large meshes, this process converges to the optimal simplified mesh quite well and is significantly faster than standard heap/binary search tree implementations of progressive meshes [S4, unofficial]. Described by J. Wu and L. Kobbelt in 2002 in 'Fast Mesh Decimation by Multiple-Choice Techniques' presented at VMV 2002 [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Preprocessing is $O(N \log N)$ due to sorting $N$ internal triangles, where $N$ is the number of triangles [G]. Rendering is $O(K)$, where $K$ is the number of selected triangles (boundary + internal) [G].
*   **Memory Complexity:** $O(N)$ to store the triangle list and the sorted index list [G].
*   **Measured Performance:** The method is designed for interactive frame rates [S1, unofficial][S2, unofficial][S3, unofficial]. The sources do not provide specific numerical performance metrics (e.g., FPS for specific resolutions) [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Strengths:** Simple implementation; no need to modify the mesh topology (non-destructive); allows for dynamic LOD adjustment during interaction [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Limitations:** The visual quality depends heavily on the importance heuristic, which is not specified in the sources [S1, unofficial][S2, unofficial][S3, unofficial]. It does not reduce the data size stored in memory, only the rendering cost [G].
*   **When to Use:** Interactive visualization of large unstructured tetrahedral meshes where frame rate is critical and the mesh topology is static [G].
*   **When Not to Use:** When memory bandwidth is the primary bottleneck (since the full mesh is in memory) or when the importance heuristic cannot be accurately computed [G].

## Background
Sample-based simplification was introduced by Callahan et al. as part of the HAVS (Hardware-Accelerated Volume Rendering on Unstructured Grids) volume rendering system [S1, unofficial][S2, unofficial][S3, unofficial]. It was proposed as an alternative to domain-based simplification (which uses edge collapses to resample the domain) [S1, unofficial][S2, unofficial][S3, unofficial]. The method is cited in surveys of GPU-based volume rendering of unstructured grids [S1, unofficial][S2, unofficial][S3, unofficial]. The specific paper by Callahan et al. is referenced as [9] in the survey, but the full citation is not provided in the sources [S1, unofficial][S2, unofficial][S3, unofficial].

## Sources
[S1] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S2] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S3] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
[S4] July 2012 – 0 FPS, https://0fps.net/2012/07/, fetched 2026-10-30 (unofficial)
