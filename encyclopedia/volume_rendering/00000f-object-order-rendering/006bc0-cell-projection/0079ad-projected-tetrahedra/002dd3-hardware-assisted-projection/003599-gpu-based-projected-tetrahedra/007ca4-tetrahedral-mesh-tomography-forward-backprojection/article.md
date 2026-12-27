# Tetrahedral Mesh Tomography Forward/Backprojection

Also called: TriangleCT, Tetrahedron-based tomographic forward projection

## Overview
A GPU-accelerated method for numerically robust X-ray forward and backprojection on convex meshes composed of arbitrarily shaped tetrahedral elements [S1]. It addresses the limitation of voxel-based methods by allowing significantly fewer elements to represent images at the same level of detail, leveraging prior surface information for higher reconstruction quality [S1]. Unlike its siblings which focus on rasterization optimization or caching, this method focuses on the geometric traversal and numerical stability of ray-tetrahedron intersections on general meshes [S1].

## How it works
The algorithm operates on convex meshes with arbitrarily shaped tetrahedra [S1]. It is implemented in CUDA and MATLAB [S1].

**Inputs and Outputs:**
*   **Input:** A convex tetrahedral mesh (vertices, connectivity, face-adjacency), X-ray source position, detector geometry (pixel size, resolution), and attenuation coefficients per tetrahedron [S1, G].
*   **Output:** Forward projection (sinogram data) and Backprojection (volume update) [G].

**Data Structures:**
*   **Mesh:** Stored in GPU memory. The full mesh is replicated in each GPU's memory in multi-GPU configurations [S1].
*   **Spatial Acceleration:** An R*-tree is built over the mesh bounding volumes to locate the starting tetrahedron [S1].

**Parameters:**
*   **Floating Point Precision:** Double precision arithmetic is critical for the triangle intersection code, especially for high aspect ratio triangles or very small triangles [S1].
*   **Multi-GPU Splitting:** Projections are divided across multiple GPUs while keeping the full mesh in each GPU's memory [S1].

**Steps:**
The algorithm consists of two sub-algorithms: initialization and ray propagation [S1].

1.  **Initialization:**
    *   Build an R*-tree for the tetrahedral mesh [S1].
    *   For each ray, query the R*-tree to find the first intersecting tetrahedron, establishing the entry point [G].
    *   The initialization kernel time increases logarithmically with edge length, expected for tree-like search algorithms [S1].

2.  **Ray Propagation:**
    *   Starting from the entry tetrahedron, traverse the mesh by finding adjacent tetrahedra [G].
    *   For each tetrahedron, compute the intersection of the ray with the tetrahedron boundaries [G].
    *   Accumulate the path length within each tetrahedron multiplied by its attenuation coefficient [G].
    *   Terminate when the ray exits the mesh or reaches the detector plane [G].
    *   The ray-propagation kernel time increases linearly with edge length on a regular grid [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def forward_projection(mesh, source, detector, num_gpus):
    # Replicate mesh to all GPUs
    gpu_meshes = [mesh for _ in range(num_gpus)]
    
    # Divide projections across GPUs
    rays_per_gpu = [detector.rays[i::num_gpus] for i in range(num_gpus)]
    
    results = []
    for i in range(num_gpus):
        # Initialize R-tree for this GPU's mesh
        rtree = build_rtree(gpu_meshes[i])
        
        # Process rays assigned to this GPU
        gpu_results = []
        for ray in rays_per_gpu[i]:
            # Step 1: Initialization
            # Find first intersecting tetrahedron using R-tree
            current_tetra = find_first_intersection(rtree, ray.origin, ray.direction)
            
            if current_tetra is None:
                gpu_results.append(0.0)
                continue
                
            # Step 2: Ray Propagation
            total_attenuation = 0.0
            current_pos = ray.origin
            
            # Iterate until ray exits mesh or detector
            while current_tetra is not None and not ray.reached_detector(current_pos):
                # Compute intersection with current tetrahedron
                # Use double precision for numerical robustness [S1]
                entry, exit = compute_tetra_intersection(current_tetra, current_pos, ray.direction)
                
                if entry is None or exit is None:
                    # Numerical error or degenerate case
                    break
                
                # Add attenuation
                path_length = distance(entry, exit)
                total_attenuation += path_length * current_tetra.attenuation
                
                # Move to next tetrahedron
                # Find adjacent tetrahedron sharing the exit face
                exit_face_idx = find_exit_face_index(current_tetra, exit)
                next_tetra = find_adjacent_tetra(current_tetra, exit_face_idx)
                
                if next_tetra is None:
                    # Ray exited the mesh
                    current_tetra = None
                else:
                    current_pos = exit
                    current_tetra = next_tetra
            
            gpu_results.append(total_attenuation)
        
        results.append(gpu_results)
    
    # Merge results from all GPUs
    return [val for gpu_res in results for val in gpu_res]

def build_rtree(mesh):
    """Constructs an R*-tree spatial index over the mesh bounding volumes."""
    # Standard R*-tree bulk loading over tetrahedron bounding boxes [G]
    return RTree(mesh.bounding_boxes)

def find_first_intersection(rtree, origin, direction):
    """Queries the R*-tree for the first tetrahedron intersected by the ray."""
    # Standard ray-AABB traversal on the R*-tree [G]
    candidates = rtree.query_ray(origin, direction)
    min_t = float('inf')
    first_tetra = None
    for tetra in candidates:
        t = ray_tetra_t(tetra, origin, direction)
        if 0 < t < min_t:
            min_t = t
            first_tetra = tetra
    return first_tetra

def compute_tetra_intersection(tetra, origin, direction):
    """Computes entry and exit points of a ray with a tetrahedron using double precision."""
    intersections = []
    for face_idx, face in enumerate(tetra.faces):
        t = intersect_ray_triangle(origin, direction, face)
        if t > 1e-8:  # Positive t, small epsilon to avoid self-intersection
            intersections.append((t, face_idx))
    
    if len(intersections) < 2:
        return None, None
    
    intersections.sort(key=lambda x: x[0])
    entry_t = intersections[0][0]
    exit_t = intersections[-1][0]
    
    entry = origin + entry_t * direction
    exit = origin + exit_t * direction
    
    return entry, exit

def intersect_ray_triangle(origin, direction, face):
    """Intersects a ray with a triangle defined by three vertices."""
    v0, v1, v2 = face.vertices
    e1 = v1 - v0
    e2 = v2 - v0
    h = cross(direction, e2)
    a = dot(e1, h)
    if abs(a) < 1e-8:
        return -1.0
    f = 1.0 / a
    s = origin - v0
    u = f * dot(s, h)
    if u < 0.0 or u > 1.0:
        return -1.0
    q = cross(s, e1)
    v = f * dot(direction, q)
    if v < 0.0 or u + v > 1.0:
        return -1.0
    t = f * dot(e2, q)
    return t

def find_exit_face_index(tetra, exit_point):
    """Determines which face index corresponds to the exit point."""
    for idx, face in enumerate(tetra.faces):
        if distance(exit_point, face.centroid) < 1e-6:
            return idx
    return -1

def find_adjacent_tetra(tetra, face_idx):
    """Looks up the neighbor tetrahedron sharing the given face index."""
    return tetra.neighbors[face_idx]
```

**Edge Cases and Pitfalls:**
*   **Numerical Precision:** Single precision arithmetic causes rays to terminate abruptly (missed intersections) or loop infinitely through triangle neighborhoods, particularly for high aspect ratio or very small triangles [S1]. Double precision is required [S1].
*   **Mesh Convexity:** The method assumes convex meshes. Dividing non-convex graphs into pieces of similar computational cost that are also convex is a significant challenge [S1].
*   **Performance Variance:** Performance depends on the ratio of boundary elements to total elements. Initialization dominates if many boundary elements exist; ray tracing dominates if few exist [S1].

## Operating characteristics
*   **Time Complexity:** Initialization is logarithmic with respect to edge length; Ray propagation is linear with respect to edge length on regular grids [S1].
*   **Memory:** The full mesh is stored in each GPU's memory in multi-GPU setups. Memory transfer overhead is approximately 20 ms for small sizes and remains constant for larger meshes [S1].
*   **Performance:** Voxel-based projection is an order of magnitude faster than tetrahedral mesh-based projection for the same number of elements due to regular structure [S1]. However, tetrahedral meshes require significantly fewer elements to achieve the same level of detail [S1].
*   **Hardware:** Tested on GTX 1050 GPU [S1].
*   **Strengths:** Numerical robustness, ability to use prior surface information, flexibility for complex geometries [S1].
*   **Limitations:** Slower than voxel-based methods for equivalent element counts; sensitive to mesh quality (aspect ratios) [S1].

## Background
Developed by Ander Biguri et al. [S1]. The method is implemented in MATLAB and CUDA and is available via the TriangleCT GitHub repository [S1]. It was designed to address the need for numerically robust forward and backprojection on general tetrahedral meshes, contrasting with standard voxel-based reconstruction tools like TIGRE [S1].

## Sources
[S1] Numerically robust tetrahedron-based tomographic forward ..., https://eprints.soton.ac.uk/id/eprint/434721/1/ms.pdf, fetched 2026-11-01
