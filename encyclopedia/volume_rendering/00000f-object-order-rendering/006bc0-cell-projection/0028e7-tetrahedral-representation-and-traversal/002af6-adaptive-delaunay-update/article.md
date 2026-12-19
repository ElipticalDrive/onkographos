# Adaptive Delaunay Update

Also called: Delaunay Update Frequency

## Overview
Adaptive Delaunay Update manages the computational cost of maintaining a Delaunay tetrahedralization during iterative optimization by recomputing the topology periodically rather than continuously [S1, unofficial]. It sets itself apart from continuous topological updates by decoupling the frequency of topology changes from attribute updates, balancing rendering speed with geometric accuracy [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** Current set of vertex positions, current Delaunay triangulation, iteration counter, update frequency parameter [G].
- **Output:** Updated Delaunay triangulation, updated vertex positions [G].

**Data Structures:**
- **Vertex List:** Stores 3D coordinates $(x, y, z)$ for each point [G].
- **Delaunay Triangulation:** A set of tetrahedra, where each tetrahedron is defined by four vertex indices, satisfying the empty circumsphere property [G].
- **Iteration Counter:** An integer tracking the number of optimization steps [G].
- **Update Frequency:** The number of iterations between full Delaunay recomputations [G].

**Formulas:**
Not given in the sources.

**Parameters:**
- **Update Frequency:** Recompute the Delaunay triangulation every 10 iterations to balance GPU acceleration speed with accuracy [S1, unofficial].

**Steps:**
1. Initialize iteration counter to 0 [G].
2. Perform attribute updates (e.g., gradient descent on colors, densities, or Gaussian parameters) for the current iteration [G].
3. Increment iteration counter [G].
4. Check if the iteration counter is a multiple of the update frequency [G].
   - If **yes**: Collect all current vertex positions and compute the new Delaunay triangulation from them [S1, unofficial].
   - If **no**: Keep the existing triangulation unchanged [G].
5. Repeat until convergence or maximum iterations reached [G].

**Edge Cases and Pitfalls:**
- **Stale Topology:** If vertex movements are large relative to the update frequency, the triangulation may become invalid or poorly suited for the current vertex distribution, leading to rendering artifacts or incorrect ray-tetrahedron intersections [G].
- **Densification:** When new vertices are added (e.g., via densification of Gaussians), the triangulation must be updated immediately or within the next scheduled update to maintain correctness, as densification changes the circumcenters of the primitives and therefore their colors [S1, unofficial].
- **Precision:** Floating-point precision in circumcenter calculations can affect the stability of the Delaunay property, especially with degenerate tetrahedra [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_delaunay_update(vertices, triangulation, iteration, update_frequency):
    """
    Updates the Delaunay triangulation periodically based on an iteration counter.
    """
    if update_frequency <= 0:
        raise ValueError("Update frequency must be positive")
        
    # Perform attribute updates (e.g., gradient step) here
    # This modifies vertex positions or attributes but not topology
    
    # Increment iteration
    current_iter = iteration + 1
    
    # Check if it is time to update topology
    if current_iter % update_frequency == 0:
        # Recompute Delaunay triangulation from vertices [G]
        # Standard Delaunay triangulation algorithm not provided in sources
        new_triangulation = []
        return new_triangulation
    else:
        # Return existing triangulation
        return triangulation
```

## Subtopics

### Hybrid Rendering with Multi-Resolution Tetrahedral Mesh
Extends the multi-triangulation concept to support multiple visualization techniques simultaneously within a single data structure, allowing independent mesh adaptation per technique [S2]. Each tetrahedron stores three face-incidency entries per face (one for each technique), and the cross-patch face hash map is tripled [S2]. Three separate Directed Acyclic Graphs (DAGs) are stored, one per visualization technique, to steer refinement and coarsening [S2]. This enables direct volume rendering to use fewer tetrahedra than isosurface extraction [S2].

### Triangle Walking for Embedding Updates
A method to handle embedding updates $(\delta u, \delta v)$ that move a point outside its current triangle $k$ in a barycentric coordinate system by recursively re-expressing the update on adjacent triangles until the point lies inside a final triangle [S3, unofficial]. The process checks if $Q = (u + \delta u, v + \delta v)$ is inside triangle $k$; if yes, it returns $(k, Q.u, Q.v)$ [S3, unofficial]. Otherwise, it intersects segment $P-Q$ with the hypotenuse of the adjacent triangle at $(u', v')$, reorders vertices if needed, and recursively calls `ReExpress(k, u', v', δu', δv')` [S3, unofficial]. The implementation is provided as a pybind11 module in C++, and when an embedding transfers to another triangle, the corresponding optimizer state of $(\delta u, \delta v, d)$ is reset [S3, unofficial]. For densification, a new embedding is found by solving $\hat{E} = \arg \min_{k,u,v,d} \|\mathcal{V}(k, u, v) + d * \mathcal{N}(k, u, v) - \hat{\mu}\|_2^2$ to find the new embedding for a new Gaussian position $\hat{\mu}$ [S3, unofficial].

## Operating characteristics
- **Measured Performance:** On a scene with 1.2 million tetrahedra, a full Delaunay triangulation computation takes approximately 92 ms [S1, unofficial]. Rendering takes 19 ms, instant-NGP query 13 ms, and the backwards pass 143 ms [S1, unofficial].
- **Strengths:** Significantly reduces computational overhead compared to per-iteration updates, enabling real-time or near-real-time optimization on large datasets [G].
- **Limitations:** May introduce topological inaccuracies if vertex movements are large between updates [G].
- **When to use:** When optimizing large-scale volumetric representations where topological changes are slow relative to attribute changes [G].
- **When not to use:** When high-frequency topological changes are expected or when strict geometric accuracy is required at every iteration [G].

## Background
The concept of periodically updating Delaunay triangulations in optimization loops was detailed in the context of Radiance Meshes for volumetric reconstruction [S1, unofficial]. The specific performance metrics and update frequency of 10 iterations were reported in this work [S1, unofficial]. The hybrid rendering variant extends the multi-triangulation approach described in segment-based tetrahedral meshing and rendering [S2]. The triangle walking method for embedding updates was proposed in the context of SplattingAvatar [S3, unofficial].

## Sources
[S1] Radiance Meshes for Volumetric Reconstruction, https://arxiv.org/abs/2512.04076v1, fetched 2026-10-26 (unofficial)
[S2] Segment-based tetrahedral meshing and rendering, https://doi.org/10.1145/1174429.1174507, fetched 2026-11-06
[S3] SplattingAvatar, https://arxiv.org/abs/2403.05087, fetched 2026-10-27 (unofficial)
