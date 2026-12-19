# GPU-based Ray Casting


## Overview
GPU-based ray casting is a rendering technique that computes ray intersections using fragment shaders, advancing one intersection inside the mesh at a time while evaluating the volume rendering integral [S2, unofficial]. It appears to sidestep the limitations of visibility orders and polygonization (PT) by avoiding explicit visibility order computation and many PT accuracy issues [S1, unofficial]. Unlike PT, it does not stream data from CPU memory but requires all data to be resident in GPU memory, which limits the size of datasets that can be rendered [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field defined on an unstructured grid (e.g., tetrahedral mesh), camera parameters (origin, direction), and a transfer function mapping scalar values to color and opacity.
*   **Output:** A 2D image (color buffer) where each pixel represents the accumulated color and opacity along the ray.

**Data Structures:**
The method requires storing mesh information per tetrahedron in texture memory to allow access within the fragment shader [S2, unofficial].
*   **Per-Tetrahedron Data:** Stored in texture memory. Includes vertices, normals, connectivity, scalar fields (gradient and reference static value), codebook indices, and mean [S2, unofficial].
*   **Total Size:** 192 bytes per tetrahedron [S2, unofficial].
*   **Scalar Field Storage:** Scalar data is stored using the gradient of the scalar field and a reference static value to allow reconstruction of scalar values using interpolation [S2, unofficial].
*   **Ray State Textures:** Two sets of textures are used: one for current ray intersection information and one for accumulated color [S2, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Load mesh data (vertices, normals, connectivity, scalar fields) and codebooks into GPU texture memory [S2, unofficial]. For time-varying data, initialize two sets of codebooks to enable paging [S2, unofficial].
2.  **Ray Generation:** For each pixel, generate a ray from the camera origin through the pixel center [S2, unofficial].
3.  **Intersection Traversal:**
    *   Use a depth-peeling approach to handle non-convex meshes [S2, unofficial].
    *   Compute the intersection of the ray with the tetrahedral mesh.
    *   Advance the ray one intersection inside the mesh at a time [S2, unofficial].
    *   At each intersection point, evaluate the scalar field using the stored gradient and reference value [S2, unofficial].
4.  **Volume Rendering Integral:**
    *   Sample the transfer function at the intersection point to get color $C$ and opacity $\alpha$.
    *   Accumulate color and opacity using front-to-back or back-to-front compositing. The standard volume rendering equation is:
        $$ C = \sum_{i=1}^{N} T_i \cdot c_i \cdot (1 - e^{-\sigma_i \Delta s}) $$
        where $T_i$ is the transmittance up to sample $i$, $c_i$ is the color, $\sigma_i$ is the extinction coefficient, and $\Delta s$ is the step size [G].
    *   Update the accumulated color texture [S2, unofficial].
5.  **Termination:** Stop when the ray exits the mesh or the accumulated opacity reaches a threshold (e.g., 1.0) [S2, unofficial].
6.  **Time-Varying Handling (if applicable):**
    *   Store codebooks $C_8$ ($8 \times 256$ float) and $C_{64}$ ($64 \times 256$ float) in GPU memory [S2, unofficial].
    *   Use a paging mechanism to swap codebooks when exceeding 64 time instances to avoid rendering stalls [S2, unofficial].
    *   Load the next codebook in place of the first one while rendering continues [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for GPU-based Ray Casting on Unstructured Grids
# Assumes fragment shader execution per pixel

def fragment_shader(ray_origin, ray_direction, time_instance):
    # Initialize accumulated color and opacity
    acc_color = vec3(0.0)
    acc_opacity = 0.0
    transmittance = 1.0
    
    # Current ray position
    current_pos = ray_origin
    
    # Loop until ray exits mesh or is fully opaque
    while transmittance > 0.01:
        # Find intersection with tetrahedral mesh
        # Returns: tet_id, intersection_point, exit_point, barycentric_coords
        tet_id, hit_point, exit_point, bary = find_intersection(current_pos, ray_direction)
        
        if tet_id == -1:
            break # Ray exited mesh
            
        # Calculate step size
        step_size = distance(hit_point, exit_point)
        
        # Evaluate scalar field at hit_point
        # Scalar data is reconstructed from gradient and reference value
        scalar_val = reconstruct_scalar(tet_id, hit_point, time_instance)
        
        # Sample transfer function
        color, opacity = sample_transfer_function(scalar_val)
        
        # Volume rendering compositing
        # T_i = transmittance up to this sample
        # c_i = color at this sample
        # alpha_i = opacity at this sample
        # delta_s = step_size
        
        # Approximate integral over step
        contribution = transmittance * color * (1.0 - exp(-opacity * step_size))
        acc_color += contribution
        
        # Update transmittance
        transmittance *= exp(-opacity * step_size)
        
        # Advance ray
        current_pos = exit_point
        
    return acc_color, acc_opacity

def reconstruct_scalar(tet_id, point, time_instance):
    # Retrieve gradient and reference value from texture memory
    grad = texture_fetch(tet_id, GRADIENT_OFFSET)
    ref_val = texture_fetch(tet_id, REFERENCE_OFFSET)
    
    # Interpolate using gradient and reference
    # This is a simplified representation of the reconstruction
    # Actual implementation depends on the specific scalar field representation
    return ref_val + dot(grad, point)

def find_intersection(origin, direction):
    # Perform ray-tetrahedron intersection test
    # Returns tetrahedron ID and intersection details
    # If no intersection, return -1
    pass
```

**Parameters:**
*   **Step Size:** Not given in the sources. [G] Typically determined by the resolution of the scalar field or a fixed fraction of the bounding box diagonal.
*   **Opacity Threshold:** Not given in the sources. [G] Typically 0.99 or 1.0.
*   **Codebook Size:** $C_8$ ($8 \times 256$ float) and $C_{64}$ ($64 \times 256$ float) [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Accuracy Limitations:** Ray casting has accuracy limitations due to ray-triangle intersections, which can lower image quality [S1, unofficial].
*   **Memory Constraints:** All data must be in GPU memory, limiting dataset size [S1, unofficial].
*   **Non-Convex Meshes:** Requires a depth-peeling approach to handle correctly [S2, unofficial].
*   **Time-Varying Data:** Requires careful management of codebooks to avoid rendering stalls [S2, unofficial].

## Subtopics

### [GPU Isosurface Raycasting of FCC Datasets](4085-gpu-isosurface-raycasting-of-fcc-datasets.md)
An efficient and accurate isosurface rendering algorithm for natural $C^1$ splines on the face-centered cubic (FCC) lattice, leveraging fast evaluation of the spline field and its gradient, efficient empty-space skipping, and a novel indexing scheme for 3D texture storage. It sets itself apart from Cartesian lattice methods by offering better sampling efficiency for low-rate signals, and from BCC methods by using a symmetric indexing scheme that is more cache-friendly along the z-axis, resulting in performance 2.4x faster than BCC raycasters.

### [Iso-Surface Ray-Casting](7855-iso-surface-ray-casting.md)
Iso-Surface Ray-Casting is a hardware-accelerated technique for rendering illuminated isosurfaces within the GPU-based ray-casting framework. It solves the problem of efficiently shading opaque surfaces by performing a back-to-front traversal to identify the closest intersection with a scalar threshold, followed by gradient-based lighting. It sets itself apart from standard volume ray-casting by terminating rays at the first surface hit (opacity 1) rather than accumulating transmittance, and from surface extraction methods by avoiding explicit mesh generation.

### [GPU-based Fast Ray Casting for Metaballs](9502-gpu-based-fast-ray-casting-for-metaballs.md)
A GPU-based ray casting method that renders metaballs by directly evaluating the isosurface in a per-pixel manner, avoiding polygonization and expensive precomputation or acceleration structures. It differs from [Iso-Surface Ray-Casting](7855-iso-surface-ray-casting.md) and [GPU Isosurface Raycasting of FCC Datasets](4085-gpu-isosurface-raycasting-of-fcc-datasets.md) by handling particle-based density fields with finite support using depth peeling to extract contributing metaballs and Bézier Clipping to solve the resulting polynomial equations.

### Time-Varying GPU-based Ray Casting
A GPU-based ray casting algorithm that computes ray intersections using fragment shaders, advancing one intersection inside the mesh at a time while evaluating the volume rendering integral. Extended to handle TVSF by storing mesh data and codebooks in texture memory [S2, unofficial].
*   **Steps:** Store mesh information (vertices, normals, connectivity, scalar fields) per tetrahedron in texture memory. Scalar data stored using gradient of scalar field and reference static value to allow reconstruction via interpolation. Use two sets of textures: one for current ray intersection information, one for accumulated color. Use depth-peeling approach to handle non-convex meshes. Store codebooks $C_8$ ($8 \times 256$ float) and $C_{64}$ ($64 \times 256$ float) in GPU memory. Use paging mechanism to swap codebooks when exceeding 64 time instances to avoid stalls [S2, unofficial].
*   **Layout:** Per tetrahedron data stored in texture memory: Vertices, normals, connectivity, scalar fields (gradient and reference static value), codebook indices, mean. Total size: 192B [S2, unofficial].

### Weiler GPU Tetrahedral Ray Casting
Interactive rendering of mid-sized models is possible with 2 to 5 fps [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G] Typically $O(N \cdot M)$ where $N$ is the number of pixels and $M$ is the number of samples per ray.
*   **Memory Complexity:** Requires all data to be in GPU memory, which limits dataset size [S1, unofficial]. Per tetrahedron data size is 192B [S2, unofficial].
*   **Measured Performance:** Interactive rendering of mid-sized models is possible with 2 to 5 fps [S3, unofficial]. GPU Isosurface Raycasting of FCC Datasets is 2.4x faster than BCC raycasters [S1, unofficial][S2, unofficial].
*   **Strengths:** Sidesteps the need for explicit visibility order computation and many PT accuracy issues [S1, unofficial]. Avoids explicit mesh generation [S1, unofficial][S2, unofficial].
*   **Limitations:** Accuracy limitations due to ray-triangle intersections [S1, unofficial]. Limited dataset size due to GPU memory constraints [S1, unofficial].
*   **When to Use:** When high-quality volume rendering is required and the dataset fits in GPU memory [S1, unofficial].
*   **When Not to Use:** When the dataset is too large to fit in GPU memory [S1, unofficial].

## Background
GPU-based ray casting implementations can be traced back to the original implementations by the authors [S1, unofficial]. It is a major shortcoming that geometric computations required for PT and visibility ordering are hard to implement robustly [S1, unofficial]. The HAVS algorithm [10] provides the best compromise in terms of implementation complexity, robustness, and image quality, although it is not guaranteed to generate correct images [S1, unofficial]. The main shortcoming of HAVS is the requirement of the k-buffer, which relies on advanced (read/write) framebuffer access, a hardware feature that, strictly speaking, is unstable [S1, unofficial].

## Sources
[S1] A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume Rendering of Time-Varying Scalar Fields on Unstructured Meshes, https://www.sci.utah.edu/~stevec/papers/tvrc.pdf, fetched 2026-10-27 (unofficial)
[S3] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
