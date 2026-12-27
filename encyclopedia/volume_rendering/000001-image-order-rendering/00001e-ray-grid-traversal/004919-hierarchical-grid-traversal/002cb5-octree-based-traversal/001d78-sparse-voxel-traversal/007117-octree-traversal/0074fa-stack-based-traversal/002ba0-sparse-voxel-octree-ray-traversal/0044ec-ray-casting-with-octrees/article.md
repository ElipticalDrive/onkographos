# Ray Casting with Octrees

Also called: AMR octree ray tracer, Octree Ray Tracing, Octree volume ray casting, Ray tracing directly on the octree structure, SVO Ray Marching, Tree based ray tracing

## Overview
Ray Casting with Octrees is a volume rendering technique that casts rays through an octree data structure to sample a 3D dataset and reconstruct data values along the ray for shader application [S1, unofficial]. It solves the problem of high memory costs and computing time associated with projecting Adaptive Mesh Refinement (AMR) or sparse voxel data onto a dense Cartesian grid [S3, unofficial]. Unlike standard mip projection which can be used for simple maximum density projections, this method explicitly traverses the octree structure, allowing for more complex shaders and AMR data handling [S1, unofficial]. It builds on [Sparse Voxel Octree Ray Traversal](2451-sparse-voxel-octree-ray-traversal.md) by performing ray casting directly on the octree structure without projecting to a Cartesian grid, avoiding high memory costs and computing time [S3, unofficial].

## How it works
**Inputs:** A 3D dataset (`ad`) representing the active domain containing values associated with octree cells, an octree data structure representing the spatial subdivision of the domain, a ray definition (origin and direction) for each pixel, and a shader function to apply to the extracted data vectors [S1, unofficial].

**Outputs:** A rendered image where each pixel value is the result of the shader applied to the data sampled along the corresponding ray [S1, unofficial].

**Data Structures:** An octree where internal nodes may represent groups of transparent voxels, minimizing the number of samples needed during accumulation [S2, unofficial]. A mapping from oct and cell index (in-memory index) to the index within the data source, computed once per domain [S1, unofficial].

**Algorithm Steps:**

1. **Preprocessing (Mapping):** Compute the mapping from oct and cell index (in-memory index) to the index within the data source (`ad`) [S1, unofficial].
2. **Ray Casting:** Cast a ray through the entire domain, yielding a list of oct and cell indices, as well as $t$-values (coordinate along the line of sight) for the intersections [S1, unofficial]. Find the intersections between the ray and the leaf cells [S3, unofficial]. Traverse down the octree tree structure until every leaf cell intersected by the ray is found [S3, unofficial].
3. **Data Extraction:** Reconstruct the data source indices using the mapping and extract the corresponding values [S1, unofficial]. This produces two vectors: $t$ (distances along the ray) and `data` (values), where their size varies per ray depending on the number of intersected cells [S1, unofficial].
4. **Shading:** Apply a shader function to the extracted data vectors along the ray [S1, unofficial]. The default accumulation computes the weighted sum of cell values multiplied by the ray length through each cell: $C = \sum_{i} (t_{i+1} - t_i) \cdot v_i$, where $t$ are the entry/exit distances and $v$ are the cell values [S3, unofficial].
5. **Display:** Display the resulting image [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_cast_with_octrees(dataset, octree, rays, shader, background_color=0.0):
    """
    Render a volume using ray casting on an octree structure.
    
    Args:
        dataset: The active dataset object containing cell values.
        octree: The octree data structure.
        rays: A list or array of rays, each defined by origin and direction.
        shader: A function that takes an array of data values and returns a scalar.
        background_color: Value returned when a ray hits no leaf cells.
        
    Returns:
        An image array.
    """
    # Step 1: Compute mapping from oct/cell index to dataset index
    index_mapping = {}
    for oct_idx in octree.all_oct_indices():
        for cell_idx in octree.cells_in_oct(oct_idx):
            index_mapping[(oct_idx, cell_idx)] = dataset.get_index_for(oct_idx, cell_idx)

    image = []
    for ray in rays:
        # Step 2: Cast ray through domain
        intersections = cast_ray_through_domain(ray, octree)
        
        # Step 3: Extract data
        t_values = []
        data_values = []
        for oct_idx, cell_idx, t_val in intersections:
            ds_idx = index_mapping.get((oct_idx, cell_idx))
            if ds_idx is not None:
                t_values.append(t_val)
                data_values.append(dataset[ds_idx])
                
        # Step 4: Apply shader
        if not data_values:
            pixel_value = background_color
        else:
            pixel_value = shader(data_values)
            
        image.append(pixel_value)
        
    return image

def cast_ray_through_domain(ray, octree):
    """
    Cast a ray through the octree domain using a slab method.
    Returns list of (oct_idx, cell_idx, t_entry) for intersected leaf cells.
    """
    intersections = []
    o = ray.origin
    d = ray.direction
    inv_d = [1.0 / dx if dx != 0.0 else float('inf') for dx in d]
    
    # Slab method for root bounding box
    t_min = 0.0
    t_max = float('inf')
    for i in range(3):
        if d[i] == 0.0:
            if o[i] < octree.bounds[0][i] or o[i] > octree.bounds[1][i]:
                return intersections
        else:
            t1 = (octree.bounds[0][i] - o[i]) * inv_d[i]
            t2 = (octree.bounds[1][i] - o[i]) * inv_d[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
            
    if t_min > t_max or t_max < 0.0:
        return intersections
        
    # Iterative traversal
    stack = [(octree.root, t_min, t_max)]
    while stack:
        node, t_enter, t_exit = stack.pop()
        if t_enter >= t_exit:
            continue
            
        if node.is_leaf():
            # Intersect leaf cell
            cell_t_enter = t_enter
            cell_t_exit = t_exit
            for i in range(3):
                if d[i] == 0.0:
                    if o[i] < node.cell_bbox[0][i] or o[i] > node.cell_bbox[1][i]:
                        cell_t_enter = float('inf')
                        break
                else:
                    t1 = (node.cell_bbox[0][i] - o[i]) * inv_d[i]
                    t2 = (node.cell_bbox[1][i] - o[i]) * inv_d[i]
                    cell_t_enter = max(cell_t_enter, min(t1, t2))
                    cell_t_exit = min(cell_t_exit, max(t1, t2))
                    
            if cell_t_enter < cell_t_exit and cell_t_exit > 0.0:
                intersections.append((node.oct_idx, node.cell_idx, cell_t_enter))
        else:
            for child in node.children:
                child_t_enter = t_enter
                child_t_exit = t_exit
                for i in range(3):
                    if d[i] == 0.0:
                        if o[i] < child.bbox[0][i] or o[i] > child.bbox[1][i]:
                            child_t_enter = float('inf')
                            break
                    else:
                        t1 = (child.bbox[0][i] - o[i]) * inv_d[i]
                        t2 = (child.bbox[1][i] - o[i]) * inv_d[i]
                        child_t_enter = max(child_t_enter, min(t1, t2))
                        child_t_exit = min(child_t_exit, max(t1, t2))
                if child_t_enter < child_t_exit:
                    stack.append((child, child_t_enter, child_t_exit))
                    
    return intersections
```

**Parameters:** A shader function applied to the data vectors along the ray, such as maximum intensity projection via `lambda data: data.max()` [S1, unofficial]. The resolution (e.g., $256^2$ pixels) determines the number of rays cast [S1, unofficial].

**Edge Cases and Pitfalls:** Low-order integration causes a boxy appearance at higher resolutions because interpolation is performed only along the line of sight, ignoring neighboring cell values [S1, unofficial]. This can be mitigated by using trilinear interpolation with vertex values obtained from ghost zones [S1, unofficial]. The initial implementation does not support sparse octrees, multiple domains, unselected leaf cells, or rays sent in negative directions (-x, -y, -z) [S1, unofficial].

## Subtopics

### [Algorithmic Multi-Octree Render](20634-algorithmic-multi-octree-render.md)
A rendering strategy for dynamic scenes that decouples static backgrounds from moving foreground assets using a multi-octree representation. It uses explicit ray-box intersections to pre-order ray intervals, allowing independent moving objects to be processed in their local canonical frames while guaranteeing mathematically correct multi-volume occlusion.

## Operating characteristics
*   **Time Complexity:** The computation time scales linearly with the number of pixels [S1, unofficial]. The algorithm scales as $O(N \log N)$, where $N$ is the number of octs in the whole domain; this is reducible to $O(n \log n)$ where $n$ is the number of octs in the active dataset [S1, unofficial].
*   **Memory Complexity:** Octrees provide more efficient memory usage for volume rendering compared to dense grids [S2, unofficial].
*   **Performance:** Rendering $256^2$ pixels on a dataset with 500,000 octs (~2,000,000 leaf cells) takes 3 seconds [S1, unofficial].
*   **Implementation Speed:** A Cython implementation of a single Hilbert lookup takes $4.34 \mu s \pm 164 ns$, while a Python implementation takes $187 \mu s \pm 8.98 \mu s$ (4x slower) [S1, unofficial].
*   **Strengths:** Avoids high memory cost and computing time associated with grid projection [S3, unofficial]. Allows for complex shaders and AMR data handling [S1, unofficial]. Minimizes the number of transparent voxels during accumulation [S2, unofficial].
*   **Limitations:** Low-order integration leads to a boxy appearance at high resolutions [S1, unofficial]. Initial implementation lacks support for sparse octrees, multiple domains, unselected leaf cells, and negative ray directions [S1, unofficial].

## Background
This method is implemented in the yt-project/yt repository for volume rendering of RAMSES AMR datasets [S1, unofficial]. It was developed to handle AMR data structures directly without projecting them to a Cartesian grid, which is computationally expensive for high-resolution datasets [S3, unofficial]. The approach leverages the hierarchical nature of octrees to efficiently traverse and sample sparse or adaptive data [S2, unofficial].

## Sources
[S1] [WIP] Octree ray tracing, https://github.com/yt-project/yt/pull/2442, fetched 2026-10-28 (unofficial)
[S2] Introduction to volume rendering, https://slidetodoc.com/introduction-to-volume-rendering-presented-by-zvi-devir/, fetched 2026-10-29 (unofficial)
[S3] PDF Visualization of Octree Adaptive Mesh Refinement (AMR) in Astrophysical ..., https://www.aspbooks.org/publications/461/837.pdf, fetched 2026-10-30 (unofficial)
