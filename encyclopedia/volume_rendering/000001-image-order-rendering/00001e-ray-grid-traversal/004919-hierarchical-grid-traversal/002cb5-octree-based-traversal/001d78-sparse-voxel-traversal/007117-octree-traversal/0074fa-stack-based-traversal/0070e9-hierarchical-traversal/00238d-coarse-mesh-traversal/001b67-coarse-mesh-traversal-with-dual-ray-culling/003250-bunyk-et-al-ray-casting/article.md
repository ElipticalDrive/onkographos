# Bunyk et al. Ray Casting

Also called: Bunyk et al, Bunyk, Kaufman, and Silva Ray Casting, Ray Casting (Bunyk, and Silva), UnstructuredGridVolumeRayCastMapper

## Overview
Bunyk et al. Ray Casting is a software-based volume rendering technique for unstructured grids that handles non-convex geometries by exploiting the discrete nature of the image plane [S1, unofficial][S2, unofficial][S4, unofficial]. Unlike hierarchical spatial structures that require complex search operations for re-entry, this method pre-computes boundary fragment intersections in screen space to accelerate ray traversal [S1, unofficial][S2, unofficial][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An unstructured grid, viewing rays for each pixel, and a transfer function mapping scalar values to color and opacity [S3].
*   **Output:** A rendered image where each pixel's color and opacity are computed by traversing the unstructured grid [S3].

**Data Structures:**
1.  **Boundary Fragment List:** For each pixel $(u, v)$, a list of fragments from front-facing boundary faces that project onto that pixel [S1, unofficial][S2, unofficial][S4, unofficial]. Each fragment stores the ray parameter interval $[t_{\text{entry}}, t_{\text{exit}}]$ along the viewing ray and the associated cell identifier [S1, unofficial][S2, unofficial][S4, unofficial]. The list is sorted in front-to-back order by $t_{\text{entry}}$ [S1, unofficial][S2, unofficial][S4, unofficial].
2.  **Pre-integration Table:** A lookup table used to accelerate the integration of optical properties along ray segments [S3].

**Steps:**
1.  **Pre-processing (Screen Space Projection):**
    *   Identify all front-facing boundary faces of the unstructured grid [S1, unofficial][S2, unofficial][S4, unofficial].
    *   Project these faces onto the image plane and compute their intersection intervals $[t_{\text{entry}}, t_{\text{exit}}]$ with each viewing ray [S3].
    *   For each pixel, collect the fragments of the front boundary faces that cover it [S1, unofficial][S2, unofficial][S4, unofficial].
    *   Store these fragments in a list for the pixel, sorted from front to back by $t_{\text{entry}}$ [S1, unofficial][S2, unofficial][S4, unofficial].
    *   [G] Initialize the pre-integration table based on the transfer function and step size.
2.  **Ray Traversal and Re-entry Handling:**
    *   For each pixel, cast a ray into the volume [S1, unofficial][S2, unofficial][S4, unofficial].
    *   Traverse the ray through the interior cells by iterating through the pre-computed boundary fragment list for that pixel [S3].
    *   When the ray exits the current cell or the mesh, check the boundary fragment list for the current pixel to determine whether the ray will re-enter the mesh, and where (i.e., the particular cell) [S1, unofficial][S2, unofficial][S4, unofficial].
    *   If a re-entry is detected (the next fragment's $t_{\text{entry}}$ is greater than the current exit $t$), update the ray's current position to the fragment's $t_{\text{entry}}$ and continue traversal from the new entry point [S1, unofficial][S2, unofficial][S4, unofficial].
    *   If no further fragments exist, terminate the ray for that pixel [S1, unofficial][S2, unofficial][S4, unofficial].
3.  **Integration:**
    *   Integrate the optical properties (color and opacity) along the ray segments defined by the traversal [S3].
    *   Software-based ray casting uses a pre-integrated table for integration [S3].
    *   [G] Composite results using front-to-back alpha blending.
4.  **Intermixed Geometry Support:**
    *   Software-based ray casting utilizes the geometric results stored in the hardware depth buffer to support intermixed geometry by essentially clipping the unstructured grid with the depth values, rendering only the portion of the data that lies closest to the viewer [S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bunyk_ray_casting(grid, camera, transfer_function, image_width, image_height):
    # Pre-processing: project front-facing boundary faces to screen space
    # Each fragment stores (t_entry, t_exit, cell_id)
    boundary_fragments = [[[] for _ in range(image_width)] for _ in range(image_height)]
    for face in grid.front_facing_boundary_faces:
        # [G] Compute ray-parameter intervals for each pixel covered by the face
        for u, v in face.screen_projection_pixels:
            t_entry, t_exit = compute_ray_parameter_interval(face, u, v, camera)
            boundary_fragments[v][u].append((t_entry, t_exit, face.cell_id))
    # Sort fragments per pixel front-to-back by t_entry
    for v in range(image_height):
        for u in range(image_width):
            boundary_fragments[v][u].sort(key=lambda f: f[0])

    # Initialize pre-integration table
    pre_int_table = build_pre_integration_table(transfer_function) # [G] Standard table construction

    # Initialize output image (RGBA)
    image = [[[0.0, 0.0, 0.0, 0.0] for _ in range(image_width)] for _ in range(image_height)]

    # Ray casting loop
    for v in range(image_height):
        for u in range(image_width):
            ray = camera.get_ray(u, v)
            if ray is None:
                continue
            fragments = boundary_fragments[v][u]
            if not fragments:
                continue

            accumulated_color = [0.0, 0.0, 0.0]
            accumulated_opacity = 0.0

            # Traverse fragments (handles re-entry automatically via sorted list)
            for t_entry, t_exit, _ in fragments:
                # Skip fragments behind the current ray origin
                if t_entry < ray.origin_distance:
                    continue
                if t_entry >= t_exit:
                    continue

                seg_color, seg_opacity = integrate_segment(
                    ray, t_entry, t_exit, pre_int_table, transfer_function
                )

                alpha = seg_opacity * (1.0 - accumulated_opacity)
                accumulated_color[0] += seg_color[0] * alpha
                accumulated_color[1] += seg_color[1] * alpha
                accumulated_color[2] += seg_color[2] * alpha
                accumulated_opacity += alpha

                if accumulated_opacity >= 1.0:
                    break

            image[v][u] = accumulated_color + [accumulated_opacity]
    return image

def compute_ray_parameter_interval(face, u, v, camera):
    # [G] Standard perspective projection math to find ray intersection distances
    return 0.0, 0.0

def build_pre_integration_table(transfer_function):
    # [G] Standard lookup table construction from transfer function parameters
    return {}

def integrate_segment(ray, t_start, t_end, pre_int_table, transfer_function):
    # [G] Standard numerical integration along ray segment using pre-integration table
    return [0.0, 0.0, 0.0], 0.0
```

**Parameters:**
*   **Pre-integration Table:** Used to accelerate integration [S3].
*   **Step Size:** Implicit in the pre-integration table and ray traversal [S3].

**Edge Cases and Pitfalls:**
*   **Memory Intensity:** This approach is the most memory-intensive solution among the surveyed methods, making it inappropriate for large unstructured grids [S3].
*   **Non-Convexity:** The method is specifically designed to handle non-convexities where rays may exit and re-enter the mesh multiple times [S1, unofficial][S2, unofficial][S4, unofficial].
*   **Floating-Point Robustness:** The approach is more robust to floating-point calculations compared to hierarchical spatial structures [S1, unofficial][S2, unofficial][S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method avoids expensive search operations for re-entry, making it faster than hierarchical spatial structures [S1, unofficial][S2, unofficial][S4, unofficial].
*   **Memory Complexity:** Not given in the sources. The method is the most memory-intensive solution and therefore is not appropriate for large unstructured grids [S3].
*   **Performance:** It is simpler, faster, and more robust to floating-point calculations compared to Garrity's hierarchical spatial structure approach [S1, unofficial][S2, unofficial][S4, unofficial].
*   **Strengths:** Handles non-convex geometries effectively; robust to floating-point errors; simpler implementation than hierarchical methods [S1, unofficial][S2, unofficial][S4, unofficial].
*   **Limitations:** High memory usage limits scalability to large unstructured grids [S3].
*   **When to Use:** Suitable for unstructured grids with non-convex geometries where robustness to floating-point errors is desired [S1, unofficial][S2, unofficial][S4, unofficial].
*   **When Not to Use:** Not appropriate for large unstructured grids due to memory intensity [S3].

## Background
*   **Origin:** Proposed by Bunyk, Kaufman, and Silva [S1, unofficial][S2, unofficial][S3][S4, unofficial].
*   **History:** Garrity previously cast rays through unstructured grids by tracing intersections through neighboring cells, using a hierarchical spatial data structure to handle re-entries [S1, unofficial][S2, unofficial][S4, unofficial]. Bunyk et al. improved upon this by performing remaining cell intersections in bulk by projecting external faces, thus avoiding the hierarchical structure [S3]. This technique is implemented in VTK as `UnstructuredGridVolumeRayCastMapper` [S3].
*   **Usage:** Implemented in ParaView and VTK [S3].

## Sources
[S1] A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S2] A Survey of GPU-Based Volume Rendering of Unstructured Grids., https://www.researchgate.net/publication/220162223_A_Survey_of_GPU-Based_Volume_Rendering_of_Unstructured_Grids, fetched 2026-10-28 (unofficial)
[S3] PDF Parallel Unstructured Volume Rendering in ParaView, https://www.kennethmoreland.com/documents/ParallelVolRen.pdf, fetched 2026-10-27
[S4] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
