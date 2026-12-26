# Sorting and Visibility Ordering


## Overview
Sorting and Visibility Ordering determines the correct back-to-front sequence of volume rendering primitives (cells or tetrahedra) to ensure physically accurate compositing [S1, unofficial]. It solves the problem that standard geometric sorts (e.g., by centroid distance) fail to account for perspective projection and occlusion, leading to artifacts where a farther cell incorrectly occludes a nearer one [S1, unofficial].

## Shared principles
The sorting methods in this family share the following mechanism, terms, and math:

1. **Compositing Requirement:** Correct volume rendering requires fragments to be composited in back-to-front order to satisfy the volume rendering integral equation [S1, unofficial].
2. **Occlusion Logic:** The visibility order is determined by which primitive occludes another from the viewer's perspective [G].
3. **View Dependency:** The correct ordering is generally view-dependent [G].
4. **Intuitive Failure:** Simple distance-based sorts (e.g., sorting by the distance of cell centroids to the camera) are insufficient. A cell with a farther centroid may occlude a cell with a nearer centroid due to perspective foreshortening or specific geometric configurations [S1, unofficial].

## Subtopics

### [Topological Sort for Cell Projection](999-topological-sort-for-cell-projection.md)
An object-space algorithm (MPVO) that constructs a directed adjacency graph based on pairwise occlusion relations across shared faces and performs a topological sort. It sets itself apart by achieving linear time complexity $O(n)$ for convex meshes, relying strictly on local connectivity rather than image-space projection. Choose this for static, convex meshes where performance is critical.

### [Parallelized Accurate Sorting for Projected Tetrahedra](1128-parallelized-accurate-sorting-for-projected-tetrahedra.md)
A view-dependent algorithm that uses logical partitioning into blocks and "peels" unobstructed layers in parallel to resolve dependencies. It sets itself apart by enabling efficient parallel processing of tetrahedral data, overcoming the sequential dependency limits of standard topological sorts. Choose this for large tetrahedral datasets on GPUs.

### [Approximate Depth Sorting](2016-approximate-depth-sorting.md)
A heuristic method that sorts cells by the distance of their centers of gravity to the camera in the $xy$-plane. It sets itself apart by being significantly less costly to compute than exact geometric sorts, though it requires recalculation on viewpoint change. Choose this when performance is prioritized over perfect accuracy, or as a pre-pass for scan conversion.

### [Projection-based Clustering](24341-projection-based-clustering.md)
A divisive clustering algorithm that groups objects based on $\delta$-connectivity along all three principal axes ($x, y, z$). It sets itself apart by enforcing strict 3-axis projection checks to form connected components, accelerating ray tracing and rendering by processing clusters together. Choose this for datasets with high spatial coherence where acceleration structures are needed.

## Background
The necessity of correct visibility ordering in volume rendering was highlighted in early GPU-based volume rendering surveys, which noted that simple centroid-based sorts fail for certain viewpoints, causing cells to appear in incorrect order (e.g., cell 3 appearing before cell 4 despite cell 4's centroid being farther) [S1, unofficial].

## Sources

[S1] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
