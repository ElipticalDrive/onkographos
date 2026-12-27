# Hierarchical Data Structure Traversal

Also called: Ray-Casting with Hierarchical Data Structure (Ma)

## Overview
Hierarchical Data Structure Traversal is a parallel ray-casting method for unstructured volume data that uses a hierarchical data structure (HDS) to manage cell connectivity and ray traversal [S1]. It solves the problem of efficiently navigating complex, non-uniform grids by pre-computing exterior face relationships, allowing rays to enter and exit cells without exhaustive search [S1]. The method partitions image pixels across processors and uses the HDS to exchange rays during traversal [S1].

## How it works
**Inputs and Outputs:**
- Input: Unstructured volume data (cells, nodes, faces); camera parameters; image resolution [S1].
- Output: Composited image pixels [S1].

**Data Structures:**
- **HDS (Hierarchical Data Structure):** Stores relationships between faces, nodes, and cells [S1]. Specifically, it tracks face-node relationships, cell-face relationships, cell-node relationships, and exterior faces (faces not shared between different cells) [S1].
- **Ray Data:** Each ray is associated with an image pixel and a processor [S1].

**Steps:**
1. **Cell Connectivity Pre-step:** Each processor computes the connectivity information for its local cells, identifying exterior faces [S1].
2. **View Frustum Culling:** Cells outside the camera view are excluded from further processing [S1].
3. **Ray Casting Application:** Each processor applies the ray-casting algorithm to its remaining data [S1].
4. **Ray Traversal:** Each ray enters the volume from an exterior face [S1]. The ray uses the connectivity information stored in the HDS to determine the next cell [S1]. When a ray intersects a second exterior face, it exits the volume [S1].
5. **Ray Exchange:** Image pixels are assigned to different processors [S1]. The HDS is used to exchange rays between processors as they traverse across domain boundaries [S1].
6. **Compositing:** Rays are composited to produce the final image [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_data_structure_traversal(data, camera, image_resolution):
    # 1. Cell Connectivity Pre-step
    # Build HDS adjacency map and identify exterior faces
    hds_adjacency = {}
    exterior_faces = set()
    for face in data.faces:
        if face.neighbor is None:
            exterior_faces.add(face.id)
        if face.owner is not None:
            hds_adjacency.setdefault(face.owner.id, {})[face.id] = face.neighbor.id if face.neighbor else None

    # 2. View Frustum Culling
    visible_cells = [c for c in data.cells if camera.frustum_intersects(c.aabb)]

    # 3. Ray Casting Application
    rays = [Ray(camera.origin, camera.direction(u, v)) for v in range(image_resolution.height) for u in range(image_resolution.width)]

    # 4. Ray Traversal
    for ray in rays:
        # Find entry cell via an exterior face
        entry_cell = None
        min_t = float('inf')
        for cell in visible_cells:
            t, exit_face = ray.intersect_aabb(cell.aabb)
            if 0 < t < min_t and exit_face.id in exterior_faces:
                min_t = t
                entry_cell = cell

        current_cell = entry_cell
        exterior_hits = 0

        while current_cell is not None:
            # Sample and accumulate
            ray.composite(ray.sample_at_intersection(current_cell))

            # Check exit
            exit_face = ray.exit_face(current_cell)
            if exit_face is not None:
                exterior_hits += 1
                if exterior_hits == 2:
                    break
                # Use HDS connectivity to determine next cell
                current_cell = hds_adjacency.get(current_cell.id, {}).get(exit_face.id)
            else:
                current_cell = None

    # 5. Ray Exchange
    rays = exchange_rays(rays)

    # 6. Compositing
    image = zeros(image_resolution)
    for ray in rays:
        image[ray.pixel] = ray.accumulated_color
    return image

def exchange_rays(rays):
    # Parallel exchange of rays crossing domain boundaries
    return rays
```

**Parameters:**
- Not given in the sources [S1].

**Edge Cases and Pitfalls:**
- Handling of degenerate cells and precision limits in face intersection are not detailed in the sources [S1].

## Subtopics

### [Hypertree Cursor](18831-hypertree-cursor.md)
A hypertree cursor is a structure pointing to a vertex of a hypertree within a hypertree grid, capable of accessing vertex attributes and moving to connected vertices. It solves the problem of navigating tree-based Adaptive Mesh Refinement (AMR) grids by providing a flexible traversal mechanism that does not impose a predetermined scheme, unlike iterators. It sets itself apart from simple iterators by supporting arbitrary displacement operations (such as moving to parents or roots) rather than just sequential iteration.

### Approximate Reconstruction Layout
A variation where the set of data at level $i$, $S'_i$, is not strictly the difference set $S_i \setminus S_{i-1}$, but allows for approximate reconstruction of $S_i$ from the sequence of coarse levels [S2, unofficial]. Ensure that the sequence of coarse levels $\{S_0, \dots, S'_i\}$ allows reconstruction of the original $S_i$ within a certain approximation error [S2, unofficial]. If compression is applied, it changes the location of the data (though not the order), which complicates the direct application of the indexing scheme [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1].
- **Memory Complexity:** Not given in the sources [S1].
- **Measured Performance:** Not given in the sources [S1].
- **Scaling:** The method is designed for parallel execution across multiple processors [S1].
- **Strengths:** Efficient navigation of unstructured grids using pre-computed connectivity; scalable to large datasets via parallel processing [S1].
- **Limitations:** Requires significant pre-processing to build the HDS; complexity in managing inter-processor ray exchange [S1].
- **When to Use:** Suitable for large-scale unstructured volume data rendering where connectivity is complex and parallel processing is available [S1].
- **When Not to Use:** Not suitable for structured grids where simpler traversal methods (like DDA) are more efficient [S1].

## Background
The method was introduced by Max et al. in the paper "A Scalable Hybrid Scheme for Ray-Casting of Unstructured Volume Data" [S1]. It builds on earlier work by Larsen et al. [S1]. The approach adapts a many-core sampler (EAVL) for parallel cell sampling [S1].

## Sources
[S1] A Scalable Hybrid Scheme for Ray-Casting of Unstructured Volume Data, https://doi.org/10.1109/tvcg.2018.2833113, fetched 2026-10-24
[S2] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://www.semanticscholar.org/paper/2a1faf7a6c05fc6a1059bfba086691226eae7757, fetched 2026-10-26 (unofficial)
