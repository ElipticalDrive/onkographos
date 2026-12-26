# Silhouette-based Edge Sampling for Directly Visible Surfaces


## Overview
This method efficiently samples boundary integrals for directly visible surfaces by identifying and sampling only silhouette edges, reducing variance compared to uniform edge sampling [S1]. Unlike naïve uniform edge sampling which generates large variance for complex scenes, this method selects edges and points by focusing on silhouettes, which are the only edges contributing to boundaries for smooth shading [S1].

## How it works
**Inputs:**
*   A mesh defined by vertices, edges, and faces [S1].
*   Each face has a normal vector [S1].
*   Each edge is associated with two faces (for manifold meshes), denoted $n_f$ (front) and $n_b$ (back) [S1].
*   Camera position (viewpoint) $v$ [S1].
*   Camera projection parameters [S1].

**Outputs:**
*   A set of sampled points on silhouette edges, used to evaluate rendering contributions at the two sides of the edge [S1].

**Data Structures:**
*   **Edge List:** A list of edges, where each edge stores indices of the two adjacent faces, a boolean silhouette flag, screen-space length $L_{\text{screen}}$, and geometric endpoints [S1].
*   **Accumulator:** A scalar storing the total screen-space length of all silhouette edges [S1].

**Precomputation Pass:**
1.  **Classification:** For each edge associated with faces having normals $n_f$ and $n_b$, determine if it is a silhouette edge relative to viewpoint $v$ [S1].
2.  **Projection:** Project all silhouette edges to screen space and compute their screen-space lengths $L_{\text{screen}}$ [S1].
3.  **Accumulation:** Compute the total screen-space length of all silhouette edges to form the normalization constant for the probability distribution [S1].

**Rendering Step:**
1.  **Edge Selection:** Randomly pick one silhouette edge with probability proportional to its screen-space length $L_{\text{screen}}$ [S1].
2.  **Point Sampling:** Uniformly pick one point on the selected edge [S1].
3.  **Evaluation:** Evaluate the rendering contribution at the two sides of the edge [S1].

**Formula:**
An edge associated with two faces with normals $n_f$ and $n_b$ is a silhouette edge if and only if [S1]:
$$ \text{sign} \langle p - v, n_f \rangle \neq \text{sign} (\langle p - v, n_b \rangle) $$
where $p$ is an arbitrary point on the edge (e.g., one of its endpoints) and $v$ is the viewpoint [S1].

**Parameters:**
*   **Point Sampling:** Uniform sampling along the selected edge's length [S1].
*   **Edge Conversion:** Edges associated with three or more faces are converted into multiple two-face edges for classification [S1].

**Pitfalls and Edge Cases:**
*   **Non-pinhole Cameras:** For non-pinhole projective cameras, silhouette classification must be conservative [S1]. Compute a bounding box for the camera aperture and classify an edge as silhouette if it is a silhouette for at least one viewpoint within that bounding box [S1].
*   **Degenerate Edges:** Edges associated with only one face are always silhouette edges [S1].
*   **Precision:** The sign function is sensitive to numerical precision near the silhouette boundary [G]. Use a small epsilon or robust geometric predicates if necessary [G].
*   **Occlusion:** The method natively samples all silhouette edges regardless of occlusion; for scenes with high depth complexity, advanced occlusion culling algorithms can be incorporated to skip occluded edges [S1].
*   **Complexity:** The number of silhouette edges is roughly proportional to $\sqrt{N}$ where $N$ is the number of edges, meaning the majority of edges are non-silhouettes [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def distance_2d(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

def sign(x):
    return 1 if x > 0 else (-1 if x < 0 else 0)

def project_to_screen(point, viewpoint):
    """Standard perspective projection to normalized device coordinates."""
    ray = (point[0] - viewpoint[0], point[1] - viewpoint[1], point[2] - viewpoint[2])
    if abs(ray[2]) < 1e-6:
        return None
    return (ray[0] / ray[2], ray[1] / ray[2])

def classify_and_project_silhouettes(mesh, viewpoint):
    """Precomputation: Classify silhouette edges and compute screen-space lengths."""
    silhouette_edges = []
    total_screen_length = 0.0
    for edge in mesh.edges:
        if len(edge.faces) == 1:
            is_silhouette = True
        else:
            n_f = mesh.faces[edge.faces[0]].normal
            n_b = mesh.faces[edge.faces[1]].normal
            p = edge.vertices[0].position
            dot_f = dot((p[0] - viewpoint[0], p[1] - viewpoint[1], p[2] - viewpoint[2]), n_f)
            dot_b = dot((p[0] - viewpoint[0], p[1] - viewpoint[1], p[2] - viewpoint[2]), n_b)
            is_silhouette = (sign(dot_f) != sign(dot_b))
        
        if is_silhouette:
            p1_screen = project_to_screen(edge.vertices[0].position, viewpoint)
            p2_screen = project_to_screen(edge.vertices[1].position, viewpoint)
            if p1_screen is not None and p2_screen is not None:
                screen_length = distance_2d(p1_screen, p2_screen)
                edge.is_silhouette = True
                edge.screen_length = screen_length
                silhouette_edges.append(edge)
                total_screen_length += screen_length
            else:
                edge.is_silhouette = False
        else:
            edge.is_silhouette = False
    return silhouette_edges, total_screen_length

def sample_silhouette_edge(silhouette_edges, total_screen_length, rng):
    """Rendering: Select a silhouette edge and a point on it."""
    if not silhouette_edges:
        return None, None
    target_length = rng.uniform(0.0, total_screen_length)
    cumulative_length = 0.0
    selected_edge = silhouette_edges[-1]
    for edge in silhouette_edges:
        cumulative_length += edge.screen_length
        if cumulative_length >= target_length:
            selected_edge = edge
            break
    t = rng.uniform(0.0, 1.0)
    p1 = selected_edge.vertices[0].position
    p2 = selected_edge.vertices[1].position
    point = (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]), p1[2] + t * (p2[2] - p1[2]))
    return selected_edge, point
```

## Subtopics

### Differentiable Surface Locating via Implicit Differentiation
Incorporates implicit differentiation with edge sampling to compute fully differentiable, correct intersections with a reasonable sample count [S2]. Unlike the Expected Depth method, which computes incorrect averaged intersections at surface boundaries and hinders optimization, this variant avoids that issue by ensuring correct gradient flow through the silhouette edge sampling process [S2].

## Operating characteristics
**Time Complexity:**
*   Precomputation is performed in a pass before rendering [S1].
*   Rendering requires proportional selection and uniform interpolation per sample [S1].

**Memory Complexity:**
*   Proportional to the number of silhouette edges to store their screen-space lengths and flags [S1].

**Measured Performance:**
*   Reduces variance compared to uniform edge sampling, especially for complex scenes [S1].
*   Fast and does not require sophisticated data structures [S1].

**Strengths:**
*   Efficiently focuses sampling on the most relevant edges (silhouettes) [S1].
*   Simple to implement [S1].
*   Reduces variance in boundary integral estimation [S1].

**Limitations:**
*   Natively samples all silhouette edges regardless of occlusion; requires additional culling for high depth complexity [S1].
*   Requires precomputation per viewpoint (or conservative approximation for non-pinhole cameras) [S1].
*   Not directly applicable to secondary visibility without modification, as silhouette determination becomes computationally more involved when the viewpoint varies per shading point [S1].

**When to Use:**
*   When rendering directly visible surfaces with smooth shading [S1].
*   When variance reduction is critical for complex scenes [S1].

**When Not to Use:**
*   For secondary visibility (shadow, GI) where the viewpoint varies per shading point, as it resembles a many-lights sampling problem [S1].
*   For scenes with high depth complexity without additional occlusion culling [S1].

## Background
Originated in the context of differentiable path tracing with edge sampling [S1]. The method was introduced to address the high variance of naïve uniform edge sampling in complex scenes [S1]. It leverages the observation that for smooth shading, only silhouette edges contribute to boundaries [S1]. The approach is part of a broader effort in physics-based differentiable rendering [S1].

## Sources
[S1] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S2] ShadowNeuS: Neural SDF Reconstruction by Shadow Ray Supervision, https://doi.org/10.1109/cvpr52729.2023.00025, fetched 2026-10-26
