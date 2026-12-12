# Point-based Projected Tetrahedra

Also called: Hardware-Assisted Point-Based Volume Rendering, Point-Based Volume Rendering of Tetrahedral Meshes, Point-based footprint rendering

## Overview
Point-based Projected Tetrahedra (PBVR) is a technique for rendering unstructured tetrahedral meshes by approximating each tetrahedron with a single point primitive, using affine transformations to reshape the point footprint and hardware shaders for compositing [S1]. It solves the problem of interactively visualizing large, unstructured datasets by eliminating connectivity processing and convolution operations required by traditional splatting or direct face rendering [S1]. Unlike its sibling [Projected Tetrahedra](877-projected-tetrahedra.md), which generates and sorts triangles, PBVR generates no additional geometry, representing each tetrahedron as a single rasterized square carrying a single scalar value [S1]. This decouples footprint generation and reshaping from the compositing stage, allowing for efficient level-of-detail strategies and robust handling of malformed tetrahedra [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** An unstructured tetrahedral mesh with either vertex-centered or cell-centered scalar data.
*   **Output:** A composited image of the volume.

**Data Structures:**
*   **Point Representation:** Each tetrahedron is represented by a single point primitive.
*   **Attributes per Point:**
    *   `v`: The 3D location of the point (centroid of the tetrahedron).
    *   `scalar`: The scalar value associated with the tetrahedron.
    *   `T`: A 4x4 affine transformation matrix mapping a regular unit tetrahedron to the target tetrahedron.
    *   `normal`: (Optional) Gradient information for shading, computed during preprocessing.

**Preprocessing (CPU):**
1.  **Define Unit Tetrahedron:** Define a regular tetrahedron $\hat{\sigma}$ centered at the origin, inscribed in the unit sphere. The unit sphere is the minimum-volume enclosing ellipsoid for $\hat{\sigma}$ [S1].
2.  **Compute Transformation:** For each tetrahedron $\sigma$, compute the affine transformation $T$ such that $T(\hat{\sigma}) = \sigma$ [S1].
3.  **Determine Point Location:** Transform the barycenter of $\hat{\sigma}$ (the origin) by $T$ to get the vertex $v$, which represents the point's location in world space [S1].
4.  **Assign Scalar Value:**
    *   If data is **vertex-centered**: Assign the mean of the scalar values at the tetrahedron's four vertices to $v$ [S1].
    *   If data is **cell-centered**: Assign the cell value directly to $v$ [S1].
5.  **Compute Normals (Optional):** Calculate gradients from the scalar field to gather normal information for shading models [S1].

**Per-Frame Processing (CPU):**
1.  **Sort:** Sort the points front-to-back based on the tetrahedra centroids ($v$) relative to the current viewpoint [S1].
2.  **LOD Selection:** Determine the level-of-detail (LOD) for the current frame. This may involve a global strategy based on importance sampling or interaction state (compromising accuracy for speed during camera interaction) [S1].

**Per-Frame Rendering (GPU):**
1.  **Vertex Shader:**
    *   Receive the point $v$ and its associated transformation $T$.
    *   Use $T$ to re-size the point primitive so the tetrahedron is adequately represented. The point size is determined by the size of the tetrahedron and the distance from the viewpoint [S1].
    *   Pass texture coordinates to the fragment shader containing the center of the point and the radius (for circular footprints) or ellipsoid parameters [S1].
2.  **Fragment Shader (Footprint Culling):**
    *   Cull fragments based on the shape of the approximating element.
    *   **Circular Footprint:** If using circular footprints, cull fragments falling outside the radius $r$ passed via texture coordinates. The center and radius are passed to the fragment program because fragments no longer contain information about the generating primitive [S1].
    *   **Ellipsoidal Footprint:** To reduce overdraw, use the minimum-volume enclosing ellipsoid. The transformation $T$ maps the unit sphere (min-volume ellipsoid of $\hat{\sigma}$) to the target ellipsoid. The volume of any shape is scaled by the determinant of $T$. Since this is constant, $T$ preserves extrema, allowing the min-volume ellipsoid of the target tetrahedron to be derived from the unit sphere transformation [S1].
3.  **Compositing:**
    *   Keep one fragment in a texture.
    *   Composite the ray-gap between two fragments using a pre-integrated table [S1].
    *   Compositing is done by fragment distances, not pre-assigned alpha values, mitigating error associated with over-representation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Preprocessing Phase
def preprocess_mesh(tetrahedra, scalar_data, data_type):
    points = []
    for tet in tetrahedra:
        # 1. Compute affine transform T mapping unit tetrahedron to tet
        T = compute_affine_transform(tet)
        
        # 2. Determine point location v (barycenter of unit tet mapped by T)
        # Unit tet barycenter is origin (0,0,0)
        v = transform_point(T, (0, 0, 0))
        
        # 3. Assign scalar value
        if data_type == "vertex_centered":
            vertex_scalars = [scalar_data[v_idx] for v_idx in tet.vertices]
            scalar_val = sum(vertex_scalars) / len(vertex_scalars)
        else: # cell_centered
            scalar_val = scalar_data[tet.id]
            
        # 4. (Optional) Compute normal for shading
        normal = compute_gradient_normal(tet, scalar_data)
        
        points.append({
            'v': v,
            'scalar': scalar_val,
            'T': T,
            'normal': normal
        })
    return points

# Per-Frame Rendering Phase
def render_frame(points, viewpoint, lod_strategy):
    # 1. Sort points front-to-back by centroid distance to viewpoint
    sorted_points = sort_points_by_depth(points, viewpoint)
    
    # 2. Determine LOD
    active_points = lod_strategy.select_points(sorted_points, viewpoint)
    
    # 3. GPU Vertex Shader Execution (conceptual)
    gpu_vertices = []
    for pt in active_points:
        # Resize point primitive based on T and distance
        # The exact resizing logic depends on the footprint type
        # For circular: calculate screen-space radius
        # For ellipsoidal: pass T parameters to fragment shader
        
        # Pass center and radius/ellipsoid params via texture coordinates
        gpu_vertices.append({
            'position': pt['v'],
            'scalar': pt['scalar'],
            'T': pt['T'],
            'radius': calculate_radius(pt['v'], viewpoint), # Placeholder for specific footprint calc
            'normal': pt['normal']
        })
        
    # 4. GPU Fragment Shader Execution (conceptual)
    # For each fragment generated by the point primitive:
    #   if circular_footprint:
    #       if distance(fragment_center, point_center) > radius:
    #           discard_fragment()
    #   else if ellipsoidal_footprint:
    #       if not inside_ellipsoid(fragment_pos, T):
    #           discard_fragment()
    #   else:
    #       pass # Square primitive
        
    # 5. Compositing
    # Composite using pre-integrated table based on fragment distances
    final_image = composite_fragments(gpu_vertices, viewpoint)
    return final_image
```

**Edge Cases and Pitfalls:**
*   **Sub-pixel Tetrahedra:** Standard triangular/quadrilateral primitives are not optimal for sub-pixel sized areas due to connectivity overhead. PBVR solves this by using single points [S1].
*   **Boundary Quality:** Boundary quality degrades because the single-point representation lacks scalar interpolation across the tetrahedron, limiting accurate pixel values when depth complexity is low [S1].
*   **Malformed Tetrahedra:** Malformed tetrahedra cause Hardware-Assisted Visibility Sorting (HAVS) to produce erroneous renderings, but PBVR remains robust and does not fail under these conditions [S1].
*   **Wide Size Variation:** If tetrahedra sizes vary widely, directly rendering the mesh may be better than approximation because point sizes for large tetrahedra increase rapidly, generating excessive fragments. Culling in the fragment program is expensive due to branching [S1].

## Subtopics

### Circular Footprints
Uses a circular approximation for the point footprint. Simpler to implement but may generate more overdraw than ellipsoidal footprints. Choose when computational simplicity is prioritized over minimal overdraw [S1].

### Ellipsoidal Footprints
Uses the minimum-volume enclosing ellipsoid of the tetrahedron. Reduces overdraw and improves image quality by better approximating the tetrahedron's shape. Choose when higher visual fidelity and reduced fragment count are required [S1].

### Exact Footprints
(Implied by comparison) Uses the exact projection of the tetrahedron. Generates no fragments outside the true projection but is computationally expensive. PBVR approximates this with ellipsoids/circles [S1].

## Operating characteristics
*   **Time Complexity:** Preprocessing is $O(N)$ where $N$ is the number of tetrahedra. Per-frame sorting is $O(N \log N)$. Rendering is dominated by fragment generation and compositing.
*   **Memory Complexity:** $O(N)$ to store point attributes (location, scalar, transform). No connectivity data structures are needed [S1].
*   **Measured Performance:** Achieves interactive framerates for large datasets (e.g., Heart, SPX, fighter, F16) [S1]. Faster than current direct volume rendering approaches [S1].
*   **Scaling:** Accuracy scales with approximation complexity; higher approximation (e.g., ellipsoidal vs. circular) yields better visual fidelity but increases fragment generation and decreases performance [S1].
*   **Strengths:** Eliminates connectivity processing/storage; eases LOD implementation; robust to malformed tetrahedra; avoids convolution operations; flexible compositing [S1].
*   **Limitations:** Boundary quality degradation due to lack of scalar interpolation; potential for excessive fragment generation if tetrahedra sizes vary widely; approximation error [S1].
*   **When to Use:** Interactive visualization of large, unstructured tetrahedral meshes, especially those with malformed elements or requiring dynamic LOD [S1].
*   **When Not to Use:** When exact boundary representation is critical and depth complexity is low; when tetrahedra sizes vary extremely widely and fragment culling overhead becomes prohibitive [S1].

## Background
*   **Origin:** The method was introduced in the paper "Hardware-Assisted Point-Based Volume Rendering of Tetrahedral Meshes" by the authors of [S1].
*   **History:** It addresses limitations in previous methods like HAVS (which fails on malformed tetrahedra) and direct face rendering (which suffers from connectivity overhead and excessive fragment generation). It builds on point-based rendering concepts and GPU hardware acceleration (specifically mentioning DirectX 10 compliance in related work, but the method itself is hardware-agnostic) [S1].
*   **Usage:** Applied to large unstructured tetrahedral datasets such as Heart, SPX, fighter, and F16 models for interactive visualization [S1].

## Sources
[S1] Hardware-Assisted Point-Based Volume Rendering of Tetrahedral Meshes, https://www.sci.utah.edu/~eranders/papers/pbvr.pdf, fetched 2026-10-28
