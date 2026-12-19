# Silhouette-based Edge Sampling for Directly Visible Surfaces


## Overview
This method efficiently samples boundary integrals for directly visible surfaces by identifying and sampling only silhouette edges, reducing variance compared to uniform edge sampling [S1]. Unlike naïve uniform edge sampling which generates large variance for complex scenes, this method selects edges and points by focusing on silhouettes, which are the only edges contributing to boundaries for smooth shading [S1]. It builds on [Primary Edge Sampling](7168-primary-edge-sampling.md) by restricting the sample space to edges where the surface normal is perpendicular to the view vector [S1].

## How it works
**Inputs:**
*   A mesh defined by vertices $V$, edges $E$, and faces $F$ [S1].
*   Each face $f \in F$ has a normal vector $n_f$ [S1].
*   Each edge $e \in E$ is associated with two faces (for manifold meshes), denoted $n_f$ (front) and $n_b$ (back) [S1].
*   Camera position (viewpoint) $v$ [S1].
*   Camera projection parameters (for screen-space projection) [S1].

**Outputs:**
*   A set of sampled points on silhouette edges, used to evaluate rendering contributions at the two sides of the edge [S1].

**Data Structures:**
*   **Edge List:** A list of edges, where each edge stores:
    *   Indices of the two adjacent faces ($f_1, f_2$) [S1].
    *   Screen-space length $L_{screen}$ (computed during precomputation) [S1].
    *   Geometric endpoints (for point sampling) [S1].
*   **Silhouette Mask:** A boolean flag per edge indicating if it is a silhouette [S1].

**Precomputation Pass:**
1.  **Classification:** For each edge $e$ associated with faces having normals $n_f$ and $n_b$, determine if it is a silhouette edge relative to viewpoint $v$ [S1].
2.  **Projection:** Project all silhouette edges to screen space and compute their screen-space lengths $L_{screen}$ [S1].
3.  **Accumulation:** Compute the total screen-space length of all silhouette edges to form the normalization constant for probability distribution [S1].

**Rendering Step:**
1.  **Edge Selection:** Randomly pick one silhouette edge $e$ with probability proportional to its screen-space length $L_{screen}(e)$ [S1].
2.  **Point Sampling:** Uniformly pick one point $p$ on the selected edge $e$ [S1].
3.  **Evaluation:** Evaluate the rendering contribution at the two sides of the edge using the shading normals of the adjacent faces [S1].

**Formula:**
An edge associated with two faces with normals $n_f$ and $n_b$ is a silhouette edge if and only if [S1]:
$$ \text{sign} \langle p - v, n_f \rangle \neq \text{sign} (\langle p - v, n_b \rangle) $$
where $p$ is an arbitrary point on the edge (e.g., one of its endpoints) and $v$ is the viewpoint [S1].

**Parameters:**
*   **Camera Model:** Pinhole camera assumed for the base method [S1].
*   **Sampling Strategy:** Uniform random sampling for point selection on the edge [S1].

**Pitfalls and Edge Cases:**
*   **Non-pinhole Cameras:** For non-pinhole projective cameras (e.g., with aperture), silhouette classification must be conservative [S1]. Compute a bounding box for the camera aperture and classify an edge as silhouette if it is a silhouette for at least one viewpoint within that bounding box [S1].
*   **Degenerate Edges:** Edges associated with only one face are always silhouette edges [S1]. Edges associated with three or more faces should be converted into multiple edges with two faces for classification [S1].
*   **Precision:** The sign function is sensitive to numerical precision near the silhouette boundary [G]. Use a small epsilon or robust geometric predicates if necessary [G].
*   **Occlusion:** The method classifies edges relative to the camera position and samples only silhouette edges, but does not natively account for occlusion [S1]. For scenes with high depth complexity, advanced occlusion culling algorithms can be incorporated to skip edges [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def project_to_screen(point, viewpoint, focal_length=1.0, scale=512.0):
    """Standard perspective projection helper."""
    ray = point - viewpoint
    if ray.z <= 1e-6:
        return None
    u = (ray.x / ray.z) * focal_length * scale
    v = (ray.y / ray.z) * focal_length * scale
    return (u, v)

def classify_and_project_silhouettes(mesh, viewpoint, focal_length=1.0, scale=512.0):
    """
    Precomputation: Classify silhouette edges and compute screen-space lengths.
    """
    silhouette_edges = []
    total_screen_length = 0.0
    
    for edge in mesh.edges:
        n_f = mesh.faces[edge.face_1].normal
        n_b = mesh.faces[edge.face_2].normal
        p = edge.vertex_1.position
        
        dot_f = dot(p - viewpoint, n_f)
        dot_b = dot(p - viewpoint, n_b)
        
        is_silhouette = (sign(dot_f) != sign(dot_b))
        
        if is_silhouette:
            p1_screen = project_to_screen(edge.vertex_1.position, viewpoint, focal_length, scale)
            p2_screen = project_to_screen(edge.vertex_2.position, viewpoint, focal_length, scale)
            
            if p1_screen is not None and p2_screen is not None:
                screen_length = distance(p1_screen, p2_screen)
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
    """
    Rendering: Select a silhouette edge and a point on it.
    """
    if not silhouette_edges:
        return None, None
        
    target_length = rng.uniform(0.0, total_screen_length)
    cumulative_length = 0.0
    selected_edge = None
    
    for edge in silhouette_edges:
        cumulative_length += edge.screen_length
        if cumulative_length >= target_length:
            selected_edge = edge
            break
            
    if selected_edge is None:
        selected_edge = silhouette_edges[-1]
        
    t = rng.uniform(0.0, 1.0)
    p1 = selected_edge.vertex_1.position
    p2 = selected_edge.vertex_2.position
    point = p1 + t * (p2 - p1)
    
    return selected_edge, point
```

## Subtopics

### Differentiable Surface Locating via Implicit Differentiation
Incorporates implicit differentiation [53] with edge sampling [56] to compute fully differentiable, correct intersections with a reasonable sample count [S2]. Unlike the Expected Depth method [58], which computes incorrect "averaged" intersections at surface boundaries and hinders optimization, this variant avoids that issue by ensuring correct gradient flow through the silhouette edge sampling process [S2].

## Operating characteristics
**Time Complexity:**
*   Precomputation: $O(E)$, where $E$ is the number of edges [S1]. Classification and projection are linear in the number of edges [S1].
*   Rendering: $O(1)$ per sample for edge selection (if using aliasing or precomputed CDF) and point sampling [S1].

**Memory Complexity:**
*   $O(E)$ to store silhouette edges and their screen-space lengths [S1].

**Measured Performance:**
*   Reduces variance compared to uniform edge sampling, especially for complex scenes [S1].
*   Fast and does not require sophisticated data structures [S1].

**Strengths:**
*   Efficiently focuses sampling on the most relevant edges (silhouettes) [S1].
*   Simple to implement [S1].
*   Reduces variance in boundary integral estimation [S1].

**Limitations:**
*   Does not handle occlusion natively; may sample occluded edges [S1].
*   Requires precomputation per viewpoint (or conservative approximation for non-pinhole cameras) [S1].
*   Not directly applicable to secondary visibility (shadow, global illumination) without modification, as the viewpoint is no longer the camera [S1].

**When to Use:**
*   When rendering directly visible surfaces with smooth shading [S1].
*   When variance reduction is critical for complex scenes [S1].

**When Not to Use:**
*   For secondary visibility (shadow, GI) where the viewpoint varies [S1].
*   For scenes with high depth complexity without additional occlusion culling [S1].

## Background
Originated in the context of differentiable path tracing with edge sampling [S1]. The method was introduced to address the high variance of naïve uniform edge sampling in complex scenes [S1]. It leverages the observation that for smooth shading, only silhouette edges contribute to boundaries [S1]. The approach is part of a broader effort in physics-based differentiable rendering [S1].

## Sources
[S1] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S2] ShadowNeuS: Neural SDF Reconstruction by Shadow Ray Supervision, https://doi.org/10.1109/cvpr52729.2023.00025, fetched 2026-10-26
