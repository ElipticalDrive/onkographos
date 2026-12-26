# Probabilistic Silhouette Search

Also called: Markosian et al. Silhouette Search

## Overview
Probabilistic Silhouette Search is a spatial coherence-based heuristic for detecting and tracing silhouette edges on polygonal meshes [S1]. It solves the performance bottleneck of brute-force silhouette detection by limiting the initial search space and leveraging adjacency information to trace outlines rapidly [S1]. It differs from brute-force methods by achieving significant speedups for detailed models, though it may miss silhouettes in regions disconnected from the initial search seed [S1]. It builds on [Outline and Contour Generation](4137-outline-and-contour-generation.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A polygonal mesh (vertices, edges, faces), camera position, and an optional initial seed edge or previous frame's retained edges [S1].
*   **Output:** A set of silhouette edges forming continuous outlines [S1].

**Data Structures:**
*   **Adjacency Graph:** The mesh must support constant-time access to adjacent edges for any given edge to enable tracing [S1].
*   **Edge Buffer:** A table data structure storing an indexed list of vertices with adjacency information and front/back-facing flags to enable silhouette detection [S1].

**Algorithm Steps:**
1.  **Initial Search:** Identify a single silhouette edge by examining a constant $O(\sqrt{n})$ number of edges, where $n$ is the number of polygons in the mesh [S1].
2.  **Probability Weighting:** The likelihood that an edge is a silhouette is inversely proportional to its dihedral angle $\theta$ with the adjacent face [S1]. Edges with smaller dihedral angles (sharper features) are prioritized [S1].
3.  **Tracing:** Using the initial seed, trace the silhouette outline by traversing adjacent edges [S1]. Spatial coherence ensures that if an edge is a silhouette, its neighbors are likely candidates [S1].
4.  **Visibility Check:** For each candidate edge in the trace, use an enhanced version of Appel's hidden line algorithm to verify visibility [S1].
5.  **Inter-frame Optimization (Optional):** Retain a fraction of detected silhouette edges from the previous frame to serve as seeds for the current frame, accelerating detection [S1].

**Formulas:**
*   Probability of silhouette edge: $P(\text{silhouette}) \propto 1/\theta$ [S1].

**Parameters:**
*   **Initial Search Limit:** $O(\sqrt{n})$ edges [S1].
*   **Dihedral Angle Threshold:** Not given in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def probabilistic_silhouette_search(mesh_edges, mesh_adjacency, mesh_normals, camera, prev_frame_seeds=None):
    silhouette_edges = []
    # Step 1: Determine initial seeds
    if prev_frame_seeds is not None and len(prev_frame_seeds) > 0:
        seeds = prev_frame_seeds
    else:
        # Examine a constant O(sqrt(n)) number of edges for initial search [S1]
        n_polygons = len(mesh_normals)
        search_limit = int(math.sqrt(n_polygons))
        seeds = []
        for i in range(search_limit):
            edge = mesh_edges[i]
            if is_silhouette_candidate(edge, mesh_adjacency, mesh_normals):
                seeds.append(edge)
                if len(seeds) >= 1:
                    break

    if not seeds:
        return silhouette_edges

    # Step 2 & 3: Trace silhouettes from seeds using spatial coherence and adjacency [S1]
    for seed_edge in seeds:
        if seed_edge in silhouette_edges:
            continue
        current_edge = seed_edge
        while current_edge is not None:
            silhouette_edges.append(current_edge)
            adjacent_edges = mesh_adjacency[current_edge]
            next_edge = None
            for adj in adjacent_edges:
                if adj not in silhouette_edges and is_silhouette_candidate(adj, mesh_adjacency, mesh_normals):
                    if is_visible(adj, camera):
                        next_edge = adj
                        break
            current_edge = next_edge

    return silhouette_edges

def is_silhouette_candidate(edge, mesh_adjacency, mesh_normals):
    # Probability of silhouette edge is inversely proportional to dihedral angle [S1]
    faces = mesh_adjacency[edge]
    if len(faces) < 2:
        return False
    n1, n2 = mesh_normals[faces[0]], mesh_normals[faces[1]]
    cos_theta = dot(n1, n2)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    theta = math.acos(cos_theta)
    # Edges with smaller dihedral angles (sharper features) are prioritized [S1]
    # [G] Use a fixed threshold or weighted random selection based on 1/theta
    return theta < 1.5

def is_visible(edge, camera):
    # Sources do not specify the exact visibility implementation; Appel's algorithm is referenced [S1]
    # [G] Project edge endpoints to screen space, rasterize, and check depth buffer against scene geometry
    return True
```

**Edge Cases and Pitfalls:**
*   **Disconnected Silhouettes:** Silhouettes in regions unconnected to the initial search seed may not be detected [S1].
*   **Precision:** The method relies on accurate dihedral angle calculation and visibility tests [S1].

## Subtopics

### Probabilistic Hybrid Silhouette Rendering
A hybrid approach by Northrup and Markosian for rendering artistic silhouettes using probabilistic detection, image processing, and stylization [S1]. It performs detection and rendering using the probabilistic method of Markosian et al., then detects edges using an image, interpolates detected edges to form line segments, and stylizes the line segments using various methods [S1].

## Operating characteristics
*   **Time Complexity:** Initial search is $O(\sqrt{n})$ edges [S1]. Tracing time scales with the number of silhouette edges due to spatial coherence [S1].
*   **Memory Complexity:** Requires storage for an edge buffer containing adjacency information and front/back-facing flags [S1].
*   **Performance:** Offers significant performance improvement over brute force search for detailed models [S1].
*   **Strengths:** Robust and fast for low-detail models, while scaling better than brute force for detailed models [S1].
*   **Limitations:** May miss silhouettes in regions unconnected to the initial search [S1].
*   **Inter-frame Acceleration:** Retaining silhouette edges from previous frames yields a detection rate of almost 80% for subsequent frames [S1].

## Background
Probabilistic Silhouette Search was introduced by Markosian et al. in 1997 [S1]. It was developed to address the challenges of accurate and fast detection and visibility determination of edges in detailed models, where brute force methods do not scale well [S1]. The method uses an enhanced version of Appel's hidden line algorithm from 1967 for visibility calculations [S1]. DeCarlo et al. later observed the effectiveness of retaining silhouette edges for accelerated inter-frame calculation [S1].

## Sources
[S1] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
