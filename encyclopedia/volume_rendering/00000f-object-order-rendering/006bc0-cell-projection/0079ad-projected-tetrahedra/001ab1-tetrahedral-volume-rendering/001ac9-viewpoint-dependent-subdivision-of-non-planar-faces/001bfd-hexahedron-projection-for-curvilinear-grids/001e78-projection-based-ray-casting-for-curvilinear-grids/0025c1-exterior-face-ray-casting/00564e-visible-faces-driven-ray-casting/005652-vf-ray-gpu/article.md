# VF-Ray-GPU

Also called: Memory Efficient GPU-Based Ray Casting

## Overview
VF-Ray-GPU is a GPGPU implementation of the VF-Ray algorithm designed for memory-efficient ray casting on unstructured tetrahedral volumes [S1]. It solves the problem of rendering large datasets on GPUs with limited memory by avoiding explicit adjacency structures (like `Use_set`) and pre-computed normals, instead computing face parameters and volume integrals on-the-fly [S1]. It sets itself apart from its parent, Visible Faces Driven Ray Casting, by fully parallelizing the visibility determination, projection, and ray traversal across three CUDA kernels, utilizing a hash-based local memory buffer for traversal state to minimize global memory bandwidth [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `vertList` (vertex coordinates and scalar values), `tetList` (tetrahedron vertex indices), `conTet` (tetrahedron connectivity), `extFaces` (pre-computed external faces) [S1].
*   **Outputs:** Rendered image [S1].

**Data Structures:**
1.  `vertList`: Stores $x, y, z$ coordinates and scalar value $s$ for each vertex [S1].
2.  `tetList`: Stores vertex IDs $v_i$ composing each tetrahedron [S1].
3.  `conTet`: Stores tetrahedron ID $t_i$ sharing a specific face [S1].
4.  `extFaces`: List of external faces, pre-computed similarly to Bunyk's method [S1].
5.  `visFaces`: List of visible faces storing tetrahedron ID $t_i$, face ID $f_i$, and interpolation parameters $z$ and $s$ [S1].
6.  `projVisFaces`: List of projected visible faces storing bounding boxes in screen space [S1].
7.  `computedFaces`: 1D buffer in CUDA local memory per thread. Stores $t_i$, $f_i$, and face parameters. Indexed by a hash table based on the $z$-coordinate centroid of the face. MinZ maps to the first position, maxZ to the last [S1].

**Face Identification:**
The vertices of face $f_i$ of tetrahedron $t_i$ are identified by indices $v_i$, $v_{(i+1)\mod 4}$, and $v_{(i+2)\mod 4}$ from `tetList`, avoiding explicit face storage [S1].

**Algorithm Steps:**
The algorithm is divided into three CUDA kernels [S1].

1.  **Kernel 1: Find Visible Faces**
    *   **Thread Organization:** One thread per external face [S1].
    *   **Process:**
        1.  Read external face from `extFaces` (texture memory) [S1].
        2.  Compute plane equation coefficients for $z$ and $s$ interpolation by solving two $3 \times 3$ linear systems [S1].
        3.  Perform visibility test: Compare the $z$-coordinate of the fourth vertex (not on the face) with the projected $z$-coordinate on the face using the computed interpolation parameters [S1].
        4.  If projected $z <$ fourth vertex $z$, the face is visible [S1].
        5.  Store $z$ and $s$ interpolation parameters in `visFaces` (global memory) [S1].
    *   **Cost:** Less than 5% of total time and memory [S1].

2.  **Kernel 2: Project Visible Faces**
    *   **Thread Organization:** One thread per visible face [S1].
    *   **Process:**
        1.  Read vertex coordinates from `vertList` (texture memory) using IDs from `tetList` (global memory) [S1].
        2.  Project visible faces to screen space [S1].
        3.  Compute bounding box of the projection [S1].
        4.  Store bounding box in `projVisFaces` (global memory) [S1].

3.  **Kernel 3: Ray Casting**
    *   **Thread Organization:** CUDA grid divided into blocks; one block per visible face [S1]. Each block divided into threads; each thread computes a small set of pixels [S1]. Threads finishing early are reused by the hardware driver [S1].
    *   **Process:**
        1.  Read `visFaces` and `projVisFaces` [S1].
        2.  Determine visible face pixels using the bounding box and a point-in-triangle test (cross product) [S1].
        3.  For each pixel, trigger ray casting using the visible face as the first entry face [S1].
        4.  Traverse tetrahedra:
            *   Compute face parameters on-the-fly (replacing pre-computed normals/gradients) [S1].
            *   Store next faces in `computedFaces` buffer [S1].
            *   Hash index is the $z$-coordinate centroid of the face [S1].
            *   Handle hash collisions: Check stored $t_i$ and $f_i$ to ensure the correct face is read [S1].
        5.  Compute volume rendering integral on-the-fly for each cell contribution using Bunyk's method [S1].

**Parameters:**
*   **Viewport Resolution:** 512×512 pixels for small datasets (Blunt, Oxygen); 1024×1024 pixels for large datasets (Fighter, F16) [S1].
*   **Hardware:** Intel Pentium Core 2 Duo 6400 (2.13 GHz), 2 GB RAM, nVidia GeForce 8800 Ultra (768 MB memory) [S1].

**Edge Cases and Pitfalls:**
*   **Degeneracies:** When a ray hits an edge or vertex, VF-Ray-GPU perturbs the ray to avoid the degenerate case, then continues traversal with the same direction without displacement [S1]. This yields approximate results but saves memory by not storing `Use_set` [S1].
*   **Precision:** On-the-fly face parameter computation replaces pre-computed normals and gradients, increasing arithmetic intensity but reducing memory footprint [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global data structures (pre-computed or allocated)
vertList = [...]  # List of (x, y, z, s)
tetList = [...]   # List of [v0, v1, v2, v3]
extFaces = [...]  # List of (t_id, f_id)
visFaces = []     # List of (t_id, f_id, z_coeffs, s_coeffs)
projVisFaces = [] # List of (t_id, f_id, min_x, min_y, max_x, max_y)

EPSILON = 1e-6
BUFFER_SIZE = 64  # Fixed size for local computedFaces buffer

def kernel_find_visible_faces(ext_face_idx):
    t_id, f_id = extFaces[ext_face_idx]
    # Face fi of tetrahedron ti uses vertices vi, v(i+1)%4, v(i+2)%4
    v0 = vertList[tetList[t_id][f_id]]
    v1 = vertList[tetList[t_id][(f_id + 1) % 4]]
    v2 = vertList[tetList[t_id][(f_id + 2) % 4]]
    v3 = vertList[tetList[t_id][(f_id + 3) % 4]]

    # Compute plane equation coefficients for z and s interpolation
    # Solves two 3x3 linear systems: one for z, one for s [S1]
    z_coeffs = solve_linear_system(v0, v1, v2, v0.z, v1.z, v2.z)
    s_coeffs = solve_linear_system(v0, v1, v2, v0.s, v1.s, v2.s)

    # Project v3 onto the plane defined by v0, v1, v2 using z interpolation [S1]
    projected_z = interpolate_z(v0, v1, v2, v3, z_coeffs)

    # Visibility test: back-face culling [S1]
    if projected_z < v3.z:
        visFaces.append((t_id, f_id, z_coeffs, s_coeffs))

def kernel_project_visible_faces(visible_face_idx):
    t_id, f_id, z_coeffs, s_coeffs = visFaces[visible_face_idx]
    v0 = vertList[tetList[t_id][f_id]]
    v1 = vertList[tetList[t_id][(f_id + 1) % 4]]
    v2 = vertList[tetList[t_id][(f_id + 2) % 4]]

    # Project vertices to screen space [S1]
    p0 = project_to_screen(v0)
    p1 = project_to_screen(v1)
    p2 = project_to_screen(v2)

    # Compute bounding box [S1]
    min_x, max_x = min(p0.x, p1.x, p2.x), max(p0.x, p1.x, p2.x)
    min_y, max_y = min(p0.y, p1.y, p2.y), max(p0.y, p1.y, p2.y)
    projVisFaces.append((t_id, f_id, min_x, min_y, max_x, max_y))

def kernel_ray_casting(pixel_x, pixel_y, visible_face_idx):
    bbox = projVisFaces[visible_face_idx]
    if not (bbox.min_x <= pixel_x <= bbox.max_x and bbox.min_y <= pixel_y <= bbox.max_y):
        return

    t_id, f_id, z_coeffs, s_coeffs = visFaces[visible_face_idx]
    v0 = vertList[tetList[t_id][f_id]]
    v1 = vertList[tetList[t_id][(f_id + 1) % 4]]
    v2 = vertList[tetList[t_id][(f_id + 2) % 4]]

    if not point_in_triangle(pixel_x, pixel_y, v0, v1, v2):
        return

    ray_origin = screen_to_world(pixel_x, pixel_y)
    ray_direction = compute_ray_direction(pixel_x, pixel_y)
    current_t_id, current_f_id = t_id, f_id
    local_buffer = [None] * BUFFER_SIZE

    while True:
        v0 = vertList[tetList[current_t_id][current_f_id]]
        v1 = vertList[tetList[current_t_id][(current_f_id + 1) % 4]]
        v2 = vertList[tetList[current_t_id][(current_f_id + 2) % 4]]

        # Compute face parameters on-the-fly, replacing pre-computed normals [S1]
        face_normal = cross_product(v1 - v0, v2 - v0)
        t, hit_point = ray_plane_intersection(ray_origin, ray_direction, v0, face_normal)

        if t < 0:
            break

        # Compute volume rendering integral on-the-fly using Bunyk's method [S1]
        contribution = compute_volume_integral(ray_origin, hit_point, current_t_id)
        accumulate_color(contribution)

        # Hash index is the z-coordinate centroid of the face [S1]
        centroid_z = (v0.z + v1.z + v2.z) / 3.0
        hash_index = map_z_to_buffer_index(centroid_z)

        next_face = None
        # Handle hash collisions: check stored ti and fi [S1]
        if hash_index < BUFFER_SIZE and local_buffer[hash_index] is not None:
            cached = local_buffer[hash_index]
            if cached.t_id == current_t_id and cached.f_id != current_f_id:
                next_face = cached

        if next_face is None:
            next_t_id, next_f_id = find_next_face(current_t_id, current_f_id, hit_point)
            if hash_index < BUFFER_SIZE:
                local_buffer[hash_index] = (next_t_id, next_f_id)
            next_face = (next_t_id, next_f_id)

        current_t_id, current_f_id = next_face

        # Handle degeneracies by perturbing ray, then continue with same direction [S1]
        if is_degenerate(hit_point):
            ray_origin = hit_point + EPSILON * ray_direction
        else:
            ray_origin = hit_point

# Helper functions (standard graphics/math operations)
def solve_linear_system(v0, v1, v2, val0, val1, val2):
    # Solves plane equation ax + by + cz = d for interpolation coefficients [G]
    pass

def interpolate_z(v0, v1, v2, v3, coeffs):
    # Projects v3 onto plane of v0,v1,v2 using z interpolation coefficients [G]
    pass

def project_to_screen(vertex):
    # Applies projection matrix to transform vertex to screen coordinates [G]
    pass

def point_in_triangle(x, y, v0, v1, v2):
    # Standard cross-product barycentric point-in-triangle test [G]
    pass

def ray_plane_intersection(origin, direction, point, normal):
    # Standard ray-plane intersection returning distance t and hit point [G]
    pass

def compute_volume_integral(origin, hit, t_id):
    # On-the-fly integration for cell contribution using Bunyk's method [S1]
    pass

def find_next_face(t_id, f_id, hit_point):
    # Finds adjacent tetrahedron and face using connectivity or vertex traversal [G]
    pass

def is_degenerate(hit_point):
    # Checks if hit lies on an edge or vertex of the face [S1]
    pass

def cross_product(a, b):
    return (a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x)

def accumulate_color(contribution):
    # Accumulates ray contribution into framebuffer [G]
    pass

def map_z_to_buffer_index(centroid_z):
    # Maps z-coordinate centroid to buffer index (minZ->first, maxZ->last) [S1]
    return int((centroid_z - MIN_Z) / (MAX_Z - MIN_Z) * (BUFFER_SIZE - 1))

def screen_to_world(px, py):
    # Generates ray origin from screen coordinates [G]
    pass

def compute_ray_direction(px, py):
    # Generates ray direction from screen coordinates [G]
    pass
```

## Operating characteristics
*   **Time Complexity:** Slower than HARC and HARC-Partial due to on-the-fly face parameter computations and lack of pre-computed normals/gradients [S1].
*   **Memory Complexity:** Very low. 38 bytes/tetrahedron [S1].
    *   Blunt Fin: 7,029 KB [S1].
    *   Oxygen Post: 19,494 KB [S1].
    *   Fighter+: 426 MB [S1].
    *   F16: 239 MB [S1].
*   **Performance (Hardware):** Intel Pentium Core 2 Duo 6400 (2.13 GHz), 2 GB RAM, nVidia GeForce 8800 Ultra (768 MB) [S1].
    *   Blunt Fin: 186 ms [S1].
    *   Oxygen Post: 370 ms [S1].
    *   Fighter+: 3,081 ms [S1].
    *   F16: 804 ms [S1].
*   **Scaling:** Handles large datasets (1.1M-1.9M vertices) that exceed the 768 MB memory of the GeForce 8800 Ultra for other algorithms [S1].
*   **Strengths:** Low memory footprint allows rendering of large datasets on limited hardware; ~4x faster and ~50% less memory than CPU-based VF-Ray [S1].
*   **Limitations:** Slower than HARC/HARC-Partial; approximate results for degenerate cases due to ray perturbation [S1].
*   **When to use:** When memory is the primary constraint and the dataset is too large for other GPU ray casting methods [S1].
*   **When not to use:** When maximum performance is required and memory is sufficient (use HARC) [S1].

## Background
*   **Origin:** Based on VF-Ray, described in [APCBRF07] A. Maximo et al., 'Memory efficient and robust software implementation of the raycast algorithm', WSCG’07 (2007) [S1].
*   **Development:** Implemented using CUDA to exploit GPGPU parallelism [S1].
*   **Usage:** Tested on Blunt Fin, Oxygen Post, Fighter, and F16 datasets [S1].

## Sources
[S1] Memory Efficient GPU-Based Ray Casting for Unstructured Volume Rendering, https://doi.org/10.2312/vg.vg-pbg08.155-162, fetched 2026-11-05
