# Optimized Mesh Reference
Also called: Best-case indirect isosurface visualization, Forward mesh renderer reference

## Overview
The Optimized Mesh Reference is a theoretical performance baseline for indirect isosurface visualization, representing the best-case scenario where geometry extraction and occlusion culling are instantaneous [S1][S2, unofficial]. It measures the rendering time of a highly-optimized explicit mesh representation of the isosurface, excluding the costs of extraction and visibility determination [S1][S2, unofficial]. This method serves as an upper bound for forward mesh rendering efficiency, allowing researchers to assess how close a practical pipeline comes to the theoretical limit of rendering an optimized isosurface [S1][S2, unofficial].

## How it works
Inputs: scalar volume data and isovalue. Output: final rendered image frame time.

**Data Structures:**
- **Explicit Mesh:** A collection of vertices and indices [G].
- **Vertex:** Contains 3D position (float3) and normal vector (float3) [G].
- **Meshlet:** A subset of the mesh defined by a vertex buffer and an index buffer [G].
- **GPU Memory:** The optimized mesh data is written directly to GPU memory buffers [S1][S2, unofficial].

**Formulas:** Not given in the sources.

**Parameters:**
- **Maximum vertices per meshlet:** 64 [S1][S2, unofficial].
- **Optimization Library:** Kapoulkine's `meshoptimizer` C++ library [S1][S2, unofficial].

**Steps:**
1. Extract vertex positions and normals for the mesh representation with the same extraction approach used in the primary pipeline [S1][S2, unofficial].
2. Write the explicit geometry representation directly to GPU memory [S1][S2, unofficial].
3. Remove duplicate vertices from the extracted mesh [S1][S2, unofficial].
4. Divide the cleaned mesh into meshlets using the optimization library [S1][S2, unofficial].
5. Limit each meshlet to a maximum of 64 vertices [S1][S2, unofficial].
6. Render the optimized mesh using a forward mesh renderer without accounting for geometry extraction or occlusion culling time [S1][S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimized_mesh_reference(volume_data, isovalue):
    # Step 1: Extract vertex positions and normals using the pipeline's standard extraction method
    raw_vertices = extract_isosurface_vertices(volume_data, isovalue)
    raw_normals = extract_isosurface_normals(volume_data, isovalue)
    raw_indices = generate_triangle_indices(raw_vertices)

    # Step 2: Write the explicit geometry representation directly to GPU memory
    gpu_vertex_buffer = allocate_and_upload(raw_vertices)
    gpu_normal_buffer = allocate_and_upload(raw_normals)
    gpu_index_buffer = allocate_and_upload(raw_indices)

    # Step 3: Remove duplicate vertices from the extracted mesh
    unique_vertices, unique_normals, vertex_remap = remove_duplicate_vertices(raw_vertices, raw_normals)
    remapped_indices = apply_remap(gpu_index_buffer, vertex_remap)

    # Step 4 & 5: Divide the cleaned mesh into meshlets, limiting each to max 64 vertices
    meshlets = cluster_meshlets(unique_vertices, remapped_indices, max_vertices=64)

    # Step 6: Render the optimized mesh using a forward mesh renderer
    # Do not account for geometry extraction time.
    # Do not account for occlusion culling time.
    frame_time = 0.0
    for meshlet in meshlets:
        frame_time += forward_render(meshlet, gpu_vertex_buffer, gpu_normal_buffer, gpu_index_buffer)

    return frame_time

def extract_isosurface_vertices(volume, iso):
    # Standard isosurface extraction algorithm (e.g., marching cubes) [G]
    return [v for v in compute_surface(volume, iso)]

def extract_isosurface_normals(volume, iso):
    # Compute normals for extracted surface [G]
    return [compute_normal(v) for v in compute_surface(volume, iso)]

def compute_surface(volume, iso):
    # Standard polygonization of scalar volume [G]
    return []  # Returns vertex list [G]

def compute_normal(vertex):
    # Standard normal computation [G]
    return [0.0, 0.0, 1.0]  # Placeholder normal [G]

def generate_triangle_indices(vertices):
    # Generate triangle indices from extracted vertices [G]
    return [i for i in range(len(vertices) // 3)]

def allocate_and_upload(data):
    # Allocate GPU memory and copy data [G]
    return data  # Simplified for pseudocode [G]

def remove_duplicate_vertices(vertices, normals):
    # Hash-based deduplication to merge identical vertices [G]
    unique = {}
    remap = []
    unique_verts = []
    unique_norms = []
    for i, (v, n) in enumerate(zip(vertices, normals)):
        key = hash(v)
        if key not in unique:
            unique[key] = len(unique)
            unique_verts.append(v)
            unique_norms.append(n)
            remap.append(len(unique) - 1)
        else:
            remap.append(unique[key])
    return unique_verts, unique_norms, remap

def apply_remap(indices, remap):
    # Remap indices to unique vertex buffer [G]
    return [remap[i] for i in indices]

def cluster_meshlets(vertices, indices, max_vertices):
    # Cluster vertices into meshlets respecting the maximum vertex count [G]
    meshlets = []
    current = []
    for idx in indices:
        if len(current) >= max_vertices:
            meshlets.append(current)
            current = []
        current.append(idx)
    if current:
        meshlets.append(current)
    return meshlets

def forward_render(meshlet, v_buf, n_buf, i_buf):
    # Rasterize meshlet using forward rendering pipeline [G]
    return 0.001  # Simulated rasterization time [G]
```

**Edge cases and pitfalls:** Not given in the sources.

## Operating characteristics
- **Performance:** The Optimized Mesh Reference consistently outperforms practical indirect rendering approaches. In evaluations, it was faster by factors of 1.61 (CT Head), 2.03 (Vertebra), and 1.85 (Chameleon) [S1][S2, unofficial]. For time-varying data (Supernova), it was 2.1 times faster [S1][S2, unofficial].
- **Complexity:** The method excludes geometry extraction and occlusion culling times from its measurement, representing an infinitely fast indirect extraction scenario rather than a fixed computational complexity [S1][S2, unofficial].
- **Strengths:** Provides a clear target for optimization; isolates the cost of rasterization and shading from the cost of geometry generation [S1][S2, unofficial].
- **Limitations:** Does not reflect real-world performance because it ignores the significant computational cost of extracting the isosurface and determining visibility (occlusion culling) [S1][S2, unofficial].

## Background
The Optimized Mesh Reference was introduced in the context of evaluating efficient direct isosurface rasterization techniques [S1][S2, unofficial]. It was proposed to provide a fair comparison between direct rasterization, ray-marching, and indirect extraction-based approaches [S1][S2, unofficial]. The method relies on the `meshoptimizer` library by Kapoulkine [S1][S2, unofficial] and follows recommendations by Kubisch regarding meshlet sizes [S1][S2, unofficial]. It is used as a benchmark to demonstrate that practical pipelines can approach the efficiency of offline-optimized rendering when extraction overheads are excluded [S1][S2, unofficial].

## Sources
[S1] Efficient Direct Isosurface Rasterization of Scalar Volumes, https://doi.org/10.1111/cgf.14670, fetched 2026-10-27
[S2] Efficient Direct Isosurface Rasterization of Scalar Volumes - EG, https://diglib.eg.org/items/8a65e0f0-c048-4fce-9d0b-5acf07452485, fetched 2026-10-30 (unofficial)
