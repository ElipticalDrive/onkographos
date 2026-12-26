# Hardware Caching for Projected Tetrahedra

Also called: Hardware Caching, Vertex Buffer Caching for PT

## Overview
Hardware Caching for Projected Tetrahedra reduces redundant computations during tetrahedral volume rendering by storing geometric attributes and transformation matrices in buffers [S1, unofficial][S2]. It addresses the performance cost of recalculating edge lengths and face areas for adjacent cells in a strip [S1, unofficial], and avoids recomputing inverse tetrahedron matrices when the view transform changes [S2].

## How it works
The method relies on two primary caching mechanisms: geometric attribute caching for strip traversal and matrix inversion caching for view transformations [S1, unofficial][S2].

### Inputs and Outputs
*   **Inputs**: Tetrahedral mesh data (vertices, connectivity), current view matrix $F$, and strip traversal order [S1, unofficial][S2].
*   **Outputs**: Triangle fans of projected tetrahedra vertices (thick vertex and boundary vertices) sent to the GPU [S2].

### Data Structures
1.  **Vertex Buffer**: A buffer holding the four vertices of the current tetrahedron plus a fifth vertex (the "thick" vertex created by the PT algorithm) [S1, unofficial].
2.  **Attribute Cache**: A storage structure for edge lengths and face areas computed for the current tetrahedron [S1, unofficial].
3.  **Matrix Cache**: A cache storing the inverse tetrahedron matrix $M_T^{-1}$ for each tetrahedron [S2].

### Steps
#### 1. Geometric Attribute Caching (Strip Traversal)
When rendering a tetrahedral strip:
1.  Maintain the vertex buffer containing the current tetrahedron's four vertices and the fifth thick vertex [S1, unofficial].
2.  Swap vertices in the buffer as necessary to follow the direction of the strip [S1, unofficial].
3.  Compute edge lengths and face areas for the current tetrahedron [S1, unofficial].
4.  Cache these values. Since each tetrahedron in a strip shares edges and faces with its neighbors, these cached values are reused by the next tetrahedron in the strip, avoiding redundant square root calculations [S1, unofficial].

#### 2. View Transform and Matrix Caching
To handle view changes and morphing efficiently:
1.  **Initial Setup**: For each tetrahedron, compute and cache $M_T^{-1}$ [S2].
2.  **View Change Handling**: If the view matrix $F$ changes but the mesh does not, do not recompute $M_T^{-1}$ [S2]. Instead, use the cached $M_T^{-1}$ combined with the new view matrix [S2].
    *   **Perspective Projection**: Compute source barycentric coordinates $\mathbf{t}$ using:
        $$ \mathbf{t} = M_T^{-1}(F^{-1}\mathbf{s}) $$
        Where $\mathbf{s} = (0, 0, 0, 1)^T$. Since $F^{-1} = [\mathbf{g}_0 \ \mathbf{g}_1 \ \mathbf{g}_2 \ \mathbf{g}_3]$, then $F^{-1}\mathbf{s} = \mathbf{g}_3$ [S2]. Thus:
        $$ \mathbf{t} = M_T^{-1}\mathbf{g}_3 $$
    *   **Orthographic Projection**: Compute the difference vector $\mathbf{d}$ using:
        $$ \mathbf{d} = M_T^{-1}\mathbf{g}_2 $$
        Where $\mathbf{g}_2$ is the third column of the inverse view matrix $F^{-1}$ [S2].
3.  **Morphing Handling**: If the mesh undergoes morphing (shape deformation), the cached $M_T^{-1}$ values become invalid [S2]. Recompute $M_T^{-1}$ for affected tetrahedra using a $4 \times 4$ Gauss-Jordan elimination routine [S2].

### Pitfalls
*   **Square Root Cost**: Computing edge lengths and face areas requires a square root, which impacts running time and complexity; caching these values reduces redundant calculations [S1, unofficial].
*   **Morphing Overhead**: When morphing is applied, the cached $M_T^{-1}$ values become invalid and must be recomputed using a $4 \times 4$ Gauss-Jordan elimination routine, incurring additional CPU cost [S2].

## Subtopics

### Cached View Transform Inversion
Optimizes rendering by caching the inverse tetrahedron matrix $M_T^{-1}$ for each tetrahedron, avoiding recomputation when the view transform changes but the mesh does not [S2]. When morphing is applied, $M_T^{-1}$ is recomputed for affected tetrahedra using a C++ routine performing $4 \times 4$ Gauss-Jordan elimination [S2]. It is chosen when dynamic view changes are frequent but mesh topology remains static [S2].

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial][S2]. Caching reduces running time by eliminating redundant square root calculations for shared edges and faces in strips [S1, unofficial] and avoiding matrix inversions during view changes [S2].
*   **Memory Complexity**: Not given in the sources [S1, unofficial][S2]. Requires additional storage for cached edge lengths, face areas, and inverse matrices [S1, unofficial][S2].
*   **Strengths**: Reduces running time and complexity for strip traversal [S1, unofficial]. Avoids recomputation during linear view transformations [S2].
*   **Limitations**: Requires additional memory for caches. Morphing events trigger expensive recomputations via Gauss-Jordan elimination [S2].
*   **When to use**: Interactive tetrahedral volume rendering with static meshes and dynamic views [S2].
*   **When not to use**: Scenes with frequent mesh morphing, as the cost of recomputing $M_T^{-1}$ via Gauss-Jordan elimination increases [S2].

## Background
The concept of hardware caching for tetrahedral strips was proposed to reduce running time and complexity by reusing computed values (edge lengths and face areas) across adjacent cells in a strip [S1, unofficial]. The specific optimization of caching the inverse tetrahedron matrix $M_T^{-1}$ for view transform handling was introduced in the "Projected Tetrahedra Revisited" paper [S2]. These methods build on the foundational Projected Tetrahedra algorithm [GPU-based Projected Tetrahedra](7484-gpu-based-projected-tetrahedra.md) [S1, unofficial][S2].

## Sources
[S1] (PDF) An Architecture For Interactive Tetrahedral Volume ..., https://www.researchgate.net/publication/221257851_An_Architecture_For_Interactive_Tetrahedral_Volume_Rendering, fetched 2026-11-01 (unofficial)
[S2] PDF Projected Tetrahedra Revisited: A Barycentric Formulation Applied to ..., https://www.cs.jhu.edu/~rht//RHT%20Papers/2006/Projected%20Tetrahedra%20Revisited.pdf, fetched 2026-10-27
