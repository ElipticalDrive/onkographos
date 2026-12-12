# Unstructured Mesh Pixelization via Convex Element Containment

Also called: 2D Image Pixelization, Anti-aliased Pixelization, Pixel Buffer Creation

## Overview
This method transforms variable-resolution unstructured mesh values into a fixed-resolution 2D image buffer by depositing values through nearest-neighbor interpolation with anti-aliasing, decoupling the pixelization step from the underlying data model [S1]. It converts a flattened array of adaptive data points (positions and widths) into a displayable image, accounting for coordinate system misalignment via area ratios [S2]. Unlike sibling methods that may rely on uniform grid structures or complex raycasting, this approach uses a geometric containment test based on dot product signs relative to element centroids, allowing it to handle arbitrary convex mesh types (hex, tet, wedge, etc.) without requiring consistent vertex ordering or uniform field sizes [S1].

## How it works

### Inputs and Outputs
**Inputs:**
1. **Image Plane Definition:** Fixed resolution bounds $(x_{p,\min}, x_{p,\max}, y_{p,\min}, y_{p,\max})$ [S2].
2. **Mesh Data:** A set of vertices and field values, initially supported only at centroids, with edge and face support planned [S1].
3. **Interpolation Kernel:** Specifies the deposition method; initially supports only nearest-neighbor [S1].
4. **Mesh Type:** The specific geometry type (e.g., hexahedral, tetrahedral) to determine face normals and centroid calculation [S1].

**Outputs:**
1. **Image Buffer:** A fixed-resolution 2D array $I_{ij}$ containing the deposited values [S2].

### Data Structures
* **Element:** Defined by a centroid $C$ and a set of face normal vectors $\{N_k\}$ [S1]. The vertex ordering (CW/CCW) is not stored or required for the containment test [S1].
* **Pixel:** Defined by integer coordinates $(i, j)$ and world-space position $P_{ij}$ [S2].
* **Field Value:** Associated with the element centroid [S1].

### Algorithm Steps
1. **Bounding Box Culling:** Apply coarse bounding box checks to the image plane and all supplied elements to filter out elements that do not intersect the view frustum [S1].
2. **Pre-compute Element Signatures:** For each element $E$: compute the centroid $C_E$; determine the normal vectors $\{N_k\}$ for each face of the convex element; compute the signature $S_E$ by calculating the sign of the dot product between the centroid and each face normal:
   $$ S_E[k] = \text{sign}(C_E \cdot N_k) $$
   This signature allows for containment testing without requiring knowledge of vertex winding order [S1].
3. **Pixel Iteration and Containment Test:** Iterate over every pixel $(i, j)$ in the image plane [S2]. For each candidate element $E$: compute the test signature $T_{ij,E}$ by calculating the sign of the dot product between the pixel position and each face normal:
   $$ T_{ij,E}[k] = \text{sign}(P_{ij} \cdot N_k) $$
   Compare $T_{ij,E}$ with $S_E$. If $T_{ij,E}[k] == S_E[k]$ for all $k$, classify the pixel as internal to the convex element $E$ [S1].
4. **Value Deposition:** For each pixel $I_{ij}$ and each element $E$ containing it: calculate the area ratio $\alpha$ to account for anti-aliasing and coordinate misalignment:
   $$ \alpha = \frac{A_c}{A_p} $$
   where $A_c$ is the area of the cell projection and $A_p$ is the area of the pixel [S2]. Deposit the value $v$ from the element's field into the pixel using the interpolation kernel (nearest-neighbor):
   $$ I_{ij} \leftarrow I_{ij} + \alpha v $$
   [S2].
5. **Multi-Mesh Interoperation:** Iterate over each mesh type separately (e.g., hex, tet, wedge) and deposit fields for each type in sequence [S1]. This enables interoperation of fields between different mesh types without requiring them to be made uniform in size [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def unstructured_mesh_pixelization(image_bounds, elements, mesh_type, kernel='nearest_neighbor'):
    """
    Pixelize unstructured mesh data into a 2D image buffer.
    """
    x_min, x_max, y_min, y_max = image_bounds
    # [G] Assume unit pixel size for grid derivation; adjust if pixel_size is provided.
    pixel_size = 1.0
    width = int(math.ceil((x_max - x_min) / pixel_size))
    height = int(math.ceil((y_max - y_min) / pixel_size))
    image_buffer = [[0.0] * width for _ in range(height)]

    valid_elements = []
    for elem in elements:
        # [G] Standard AABB vs Frustum/Bounds check
        if not (elem.bbox_min[0] <= x_max and elem.bbox_max[0] >= x_min and
                elem.bbox_min[1] <= y_max and elem.bbox_max[1] >= y_min):
            continue

        signature = []
        for face in elem.faces:
            # [G] Project centroid and face normal to 2D image plane for dot product
            dot_prod = elem.centroid[0] * face.normal[0] + elem.centroid[1] * face.normal[1]
            signature.append(1 if dot_prod > 0 else (-1 if dot_prod < 0 else 0))
        valid_elements.append({'elem': elem, 'signature': signature})

    for j in range(height):
        for i in range(width):
            # [G] Map pixel index to world coordinates (center of pixel)
            px = x_min + (i + 0.5) * pixel_size
            py = y_min + (j + 0.5) * pixel_size
            pixel_pos = (px, py)

            for item in valid_elements:
                elem = item['elem']
                signature = item['signature']
                is_internal = True
                for k, face in enumerate(elem.faces):
                    # [G] Project pixel position and face normal to 2D image plane
                    dot_prod = pixel_pos[0] * face.normal[0] + pixel_pos[1] * face.normal[1]
                    test_sig = 1 if dot_prod > 0 else (-1 if dot_prod < 0 else 0)
                    if test_sig != signature[k]:
                        is_internal = False
                        break

                if is_internal:
                    # [G] Standard bounding-box overlap area calculation for anti-aliasing
                    overlap_x = max(0, min(elem.bbox_max[0], x_max) - max(elem.bbox_min[0], x_min))
                    overlap_y = max(0, min(elem.bbox_max[1], y_max) - max(elem.bbox_min[1], y_min))
                    Ac = overlap_x * overlap_y
                    Ap = pixel_size * pixel_size
                    alpha = Ac / Ap if Ap > 0 else 1.0
                    image_buffer[j][i] += alpha * elem.field_value
    return image_buffer
```

### Parameters
* **interpolation_kernel:** The kernel used for value deposition. Initially supports only nearest-neighbor [S1].
* **field_definition_location:** The location where field data is defined within the element. Initially supports only centroids, with edge and face support planned [S1].

### Edge Cases and Pitfalls
* **Convexity Assumption:** The containment test assumes convex elements [S1]. Non-convex elements may fail the sign-matching test because the dot product signs relative to the centroid do not uniquely determine internal points for concave shapes [S1].
* **Vertex Ordering:** The method does not require clockwise (CW) or counter-clockwise (CCW) vertex ordering because it relies on dot product signs relative to the centroid [S1].
* **Coordinate Misalignment:** The area ratio $\alpha$ is critical for anti-aliasing [S2]. If $A_c$ and $A_p$ are not calculated correctly, the output may suffer from intensity artifacts due to misalignment between image and world coordinate systems [S2].

## Operating characteristics
* **Time Complexity:** The algorithm iterates over every pixel and, for each pixel, checks against valid elements [G]. In the worst case, this is $O(P \times E)$, where $P$ is the number of pixels and $E$ is the number of elements [G]. However, bounding box culling significantly reduces $E$ for each pixel [G]. The sources note that the process is "generally quite fast," taking less than one second for very large simulations (e.g., Hallman et al. 2007) [S2].
* **Memory Complexity:** Requires storage for the image buffer ($O(P)$) and the pre-computed signatures for valid elements ($O(E)$) [G].
* **Strengths:** Decouples pixelization from the underlying data model, allowing variable-resolution unstructured meshes to be rendered to a fixed grid [S1]. Handles multiple mesh types (hex, tet, wedge) without requiring uniform field sizes [S1]. Fast execution for large datasets [S2]. Does not require vertex winding order information [S1].
* **Limitations:** Limited to convex elements [S1]. Initial implementation only supports nearest-neighbor interpolation and centroid-defined fields [S1]. Accuracy depends on the correct calculation of the area ratio $\alpha$ for anti-aliasing [S2].
* **When to Use:** Suitable for visualizing adaptive, variable-resolution unstructured mesh data (e.g., astrophysical simulations) where a quick, anti-aliased 2D projection is needed, and the meshes are convex [S1, S2].
* **When Not to Use:** Not suitable for non-convex meshes or when high-fidelity interpolation (beyond nearest-neighbor) is required in the initial implementation [S1].

## Background
This method originates from the yt toolkit, a multi-code analysis toolkit for astrophysical simulation data [S2]. It was developed to handle the visualization of unstructured mesh data, specifically addressing the need to convert variable-resolution mesh values into image buffers for display [S1]. The approach is detailed in YTEP-0031, an enhancement proposal for yt [S1]. The method allows for the creation of pixel buffers that can be used within yt or exported to external utilities like DS9 [S2]. It addresses the challenge of rendering adaptive data without re-handling the 3D data for different slice widths [S2].

## Sources
[S1] YTEP-0031: Unstructured Mesh — yt Enhancement Proposals 1.0 documentation, https://ytep.readthedocs.io/en/master/YTEPs/YTEP-0031.html, fetched 2026-10-27
[S2] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
