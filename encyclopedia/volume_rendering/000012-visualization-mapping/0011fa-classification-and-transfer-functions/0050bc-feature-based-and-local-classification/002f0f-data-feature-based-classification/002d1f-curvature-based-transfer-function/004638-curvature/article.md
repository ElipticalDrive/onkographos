# Curvature

Also called: Curvatura

## Overview
Curvature is a feature-based classification metric that measures how much a data surface deviates from a straight aspect by analyzing local shape contours [S1, unofficial]. It is primarily used in non-photorealistic visualization to distinguish transitions in tissue or surface geometry [S1, unofficial]. The metric is computed via signal convolution to describe local shape contours [S1, unofficial].

## How it works
**Inputs:** Scalar intensity function $f$ for volumes [S1, unofficial] or triangular mesh vertices $x_i$ for surfaces [S2].
**Outputs:** Curvature metric or Boolean classification per element [S1, unofficial][S2].

### Continuous Curvature (Volume)
For volumetric data, curvature is derived from the second directional derivative of the intensity function $f$ [S1, unofficial]. The precise approach uses the Hessian matrix $H$, where $f''$ represents the second directional derivative [S1, unofficial]. An alternative, lower-cost approximation uses the Laplacian operator $\nabla^2 f$ [S1, unofficial]. From the principal curvatures (maximum $k_1$ and minimum $k_2$), specific curvature types are computed [S1, unofficial]. The sources do not provide explicit formulas for Mean or Gaussian curvature [S1, unofficial].

### Discrete Mean Curvature Classification (Mesh)
For mesh-based data, a Boolean classification distinguishes convex regions (gyri) from concave regions (sulci) using the direction of the discrete mean curvature vector relative to the surface normal [S2]. This method uses only the sign and direction of the operator, not its magnitude [S2].

**Data Structures:**
*   **Vertex:** $x_i$ [S2].
*   **1-Ring Neighbors:** Set of vertices $\{x_j\}$ connected to $x_i$ by an edge $e_{ij}$ [S2].
*   **Angles:** $\beta_j$ is the angle opposite the edge $e_{ij}$ in the adjacent faces sharing that edge [S2].

**Steps:**
1.  Compute the discrete normal vector $n_i$ at vertex $x_i$ [S2].
2.  Compute the simplified direction operator $K_{dir}(x_i)$ as a weighted sum of difference vectors to 1-ring neighbors [S2]:
    $$ K_{dir}(x_i) = \sum_{j=1}^{N_i} \cot(\beta_j) (x_j - x_i) $$
    Where $N_i$ is the number of neighbors, and $\beta_j$ is the angle opposite the edge connecting $x_i$ and $x_j$ [S2].
3.  Classify the vertex based on the dot product with the normal [S2]:
    *   **Convex:** If $K_{dir}(x_i) \cdot n_i > 0$ (vectors point in roughly the same direction) [S2].
    *   **Concave:** If $K_{dir}(x_i) \cdot n_i < 0$ (vectors point in roughly opposite directions) [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def classify_curvature(mesh):
    for vertex in mesh.vertices:
        # Compute discrete normal n_i by averaging adjacent face normals [G]
        n_i = (0.0, 0.0, 0.0)
        for face in vertex.adjacent_faces:
            n_i = (n_i[0] + face.normal[0], n_i[1] + face.normal[1], n_i[2] + face.normal[2])
        n_i = (n_i[0]/norm(n_i), n_i[1]/norm(n_i), n_i[2]/norm(n_i))

        K_dir = (0.0, 0.0, 0.0)
        for neighbor in vertex.one_ring_neighbors:
            # Weight is cotangent of angle opposite the edge (x_i, x_j) [S2]
            beta = compute_opposite_angle(vertex, neighbor)
            cot_w = cos(beta) / sin(beta)
            diff = (neighbor.x - vertex.x, neighbor.y - vertex.y, neighbor.z - vertex.z)
            K_dir = (K_dir[0] + cot_w * diff[0], K_dir[1] + cot_w * diff[1], K_dir[2] + cot_w * diff[2])

        dot = K_dir[0]*n_i[0] + K_dir[1]*n_i[1] + K_dir[2]*n_i[2]
        if dot > 0:
            vertex.classification = "convex"
        elif dot < 0:
            vertex.classification = "concave"

def compute_opposite_angle(x_i, x_j):
    # Returns angle beta_j opposite edge e_ij in adjacent faces [S2]
    # Standard geometric computation from face vertex coordinates [G]
    ...
```

**Pitfalls:**
*   The Laplacian approximation is computationally cheaper but yields less precise results than the full Hessian approach [S1, unofficial].
*   Boundary conditions and degenerate triangles (zero area) can destabilize the cotangent weights [G].

## Subtopics

### Discrete Mean Curvature Classification
A Boolean classification operator that distinguishes convex regions (gyri) from concave regions (sulci) based on the direction of the discrete mean curvature vector relative to the surface normal [S2]. Unlike methods that use the length of the curvature operator for scalar values, this method relies exclusively on the sign of the dot product between the curvature direction vector and the vertex normal [S2]. It is chosen when the goal is topological segmentation of surface features (e.g., brain cortex folding) rather than continuous shading [S2].

## Operating characteristics
*   **Complexity:** The Hessian-based approach is more computationally expensive than the Laplacian approximation [S1, unofficial]. The discrete mesh method iterates over 1-ring neighborhoods for each vertex [S2].
*   **Strengths:** Effective for non-photorealistic rendering and structural feature detection (ridges/valleys) [S1, unofficial]. The discrete directional method robustly separates convex/concave topology without sensitivity to magnitude scaling [S2].
*   **Limitations:** The Laplacian approximation sacrifices precision [S1, unofficial]. Curvature is sensitive to noise in the input data, often requiring pre-smoothing [G].

## Background
Curvature-based transfer functions were developed to enhance the visualization of complex structures where intensity alone is insufficient [S1, unofficial]. The concept is rooted in differential geometry, utilizing the Hessian matrix or Laplacian to approximate second derivatives [S1, unofficial]. The discrete mesh operator described in [S2] is based on approximation schemes derived by Meyer et al. [S2].

## Sources
[S1] A volume exploration approach based on clustering and dimensional reduction to support the definition of multidimensional transfer functions, http://hdl.handle.net/11449/153618, fetched 2026-10-26 (unofficial)
[S2] Hierarchical Isosurface Segmentation Based on Discrete Curvature, https://inria.hal.science/inria-00537470v1, fetched 2026-10-26
