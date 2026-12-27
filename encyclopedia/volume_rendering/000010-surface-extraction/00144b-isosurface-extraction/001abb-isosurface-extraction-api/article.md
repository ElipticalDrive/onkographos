# Isosurface Extraction API

Also called: Marching Cubes Function Interface

## Overview
The Isosurface Extraction API extracts a polygonal mesh from an implicit scalar field defined by a user-provided function, rather than a pre-computed voxel grid [S2, unofficial]. It solves the problem of extracting surfaces from analytically defined or dynamically computed volumes without requiring explicit memory allocation for the entire grid [S2, unofficial]. Unlike methods that operate on static data structures like [VESTA](900-vesta.md) or pre-baked grids, this API uses an adaptive octree traversal driven by a callback function, allowing for infinite resolution within the specified bounds [S2, unofficial]. It builds on the principles of [Isosurface extraction](30-isosurface-extraction.md) but abstracts the grid management and sampling logic [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `func`: A Python callable taking a numpy array of shape `(N, 3)` of `float64` positions and returning a tuple `(values, gradients)` [S2, unofficial]. `values` is shape `(N,)` `float64` [S2, unofficial]. `gradients` is optional; if provided, shape `(N, 3)` `float64` [S2, unofficial]. If `None`, gradients are estimated via finite differences [S2, unofficial].
    *   `bbox_min`, `bbox_max`: Tuples of 3 floats defining the axis-aligned bounding box [S2, unofficial].
    *   `min_depth`, `max_depth`: Integers defining the octree depth range [S2, unofficial]. The number of cells per axis at depth $d$ is $2^d$ [S2, unofficial].
    *   `iso_value`: Float, the isosurface level (default 0.0) [S2, unofficial].
    *   `angle_threshold`: Float, degrees. Normals differing by more than this trigger sharp-feature handling (checked against 0-180 range) [S2, unofficial].
    *   `fd_step`: Float, finite difference step for gradient estimation when `func` returns `None` for gradients (default 1e-5) [S2, unofficial].
*   **Outputs:**
    *   `vertices`: Numpy array of shape `(V, 3)` with `float64` dtype [S2, unofficial].
    *   `faces`: Numpy array of shape `(F, 3)` with `int64` dtype [S2, unofficial].

**Data Structures:**
The API internally manages an octree structure where each leaf cell is processed [S2, unofficial]. The core extraction logic is implemented in Rust for performance and handles the connectivity and mesh generation [S2, unofficial]. The API layer ensures type safety and coordinate mapping [S2, unofficial].

**Steps:**
1.  **Validate Inputs:** Check that `bbox_min` and `bbox_max` are 3-element tuples and `bbox_min < bbox_max` in all dimensions [S2, unofficial]. Check that `min_depth` and `max_depth` are integers, $1 \le min\_depth \le max\_depth \le 12$ [S2, unofficial]. Check that `angle_threshold` is in $(0, 180)$ [S2, unofficial]. Raise `ValueError` if any check fails [S2, unofficial].
2.  **Normalize Bounding Box:** If the bounding box is non-cubic (i.e., $x_{max}-x_{min} \neq y_{max}-y_{min} \neq z_{max}-z_{min}$), expand it to the smallest enclosing cube centered on the original bounding box center [S2, unofficial]. Issue a warning [S2, unofficial].
3.  **Create Callback Adapter:** Define a wrapper function `_eval_batch` that calls `func` with the input positions, ensures the returned values are a numpy array of shape `(N,)` and dtype `float64`, and ensures the returned gradients (if not `None`) are a numpy array of shape `(N, 3)` and dtype `float64` [S2, unofficial]. If `func` returns `None` for gradients, compute them using central finite differences with step `fd_step`:
    $$ \nabla f(x) \approx \left( \frac{f(x + h e_i) - f(x - h e_i)}{2h} \right)_{i=1,2,3} $$
    where $h = fd\_step$ and $e_i$ are unit vectors [G].
4.  **Extract Mesh:** Call the core extraction routine with the adapter, bounding box, depth range, `angle_threshold`, `iso_value`, and an adaptive flag [S2, unofficial]. The core routine traverses the octree, evaluates `func` at cell vertices, and applies the isosurface extraction algorithm [S2, unofficial].
5.  **Post-process Output:** Ensure `vertices` has shape `(V, 3)` and dtype `float64` [S2, unofficial]. Ensure `faces` has shape `(F, 3)` and dtype `int64` [S2, unofficial]. Handle empty cases by returning empty arrays if no surface is found [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def isosurface_extraction_api(
    func,
    bbox_min,
    bbox_max,
    min_depth=1,
    max_depth=6,
    iso_value=0.0,
    angle_threshold=30.0,
    fd_step=1e-5,
    adaptive=True
):
    # 1. Validate Inputs
    bbox_min_arr = np.asarray(bbox_min, dtype=np.float64)
    bbox_max_arr = np.asarray(bbox_max, dtype=np.float64)
    
    if bbox_min_arr.shape != (3,) or bbox_max_arr.shape != (3,):
        raise ValueError("bbox_min and bbox_max must be 3-element tuples")
    if not np.all(bbox_min_arr < bbox_max_arr):
        raise ValueError("bbox_min must be strictly less than bbox_max")
        
    if not (isinstance(min_depth, int) and isinstance(max_depth, int)):
        raise ValueError("min_depth and max_depth must be integers")
    if min_depth < 1 or max_depth > 12 or min_depth > max_depth:
        raise ValueError("Invalid depth range")
        
    if not (0.0 < angle_threshold < 180.0):
        raise ValueError("angle_threshold must be in (0, 180)")

    # 2. Normalize Bounding Box
    center = (bbox_min_arr + bbox_max_arr) / 2.0
    size_x = bbox_max_arr[0] - bbox_min_arr[0]
    size_y = bbox_max_arr[1] - bbox_min_arr[1]
    size_z = bbox_max_arr[2] - bbox_min_arr[2]
    max_size = max(size_x, size_y, size_z)
    
    if not np.isclose(size_x, max_size) or not np.isclose(size_y, max_size) or not np.isclose(size_z, max_size):
        half_size = max_size / 2.0
        bbox_min_arr = center - half_size
        bbox_max_arr = center + half_size
        # Warning issued in implementation [S2, unofficial]

    # 3. Create Callback Adapter
    def _eval_batch(positions):
        result = func(positions)
        if not isinstance(result, tuple) or len(result) != 2:
            raise ValueError("func must return a tuple (values, gradients)")
        
        values, gradients = result
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (positions.shape[0],):
            raise ValueError(f"Values shape mismatch: {values.shape}")
            
        if gradients is not None:
            gradients = np.asarray(gradients, dtype=np.float64)
            if gradients.shape != (positions.shape[0], 3):
                raise ValueError(f"Gradients shape mismatch: {gradients.shape}")
        else:
            h = fd_step
            grads = np.zeros_like(positions)
            for i in range(3):
                pos_plus = positions.copy()
                pos_minus = positions.copy()
                pos_plus[:, i] += h
                pos_minus[:, i] -= h
                val_plus = func(pos_plus)[0]
                val_minus = func(pos_minus)[0]
                grads[:, i] = (val_plus - val_minus) / (2 * h)
            gradients = grads
            
        return values, gradients

    # 4. Extract Mesh
    # Call Rust core extract_mesh function with callback, bbox, depth, angle, iso_value, adaptive flag [S2, unofficial]
    vertices, faces = extract_mesh_core(
        _eval_batch,
        bbox_min_arr,
        bbox_max_arr,
        min_depth,
        max_depth,
        iso_value,
        angle_threshold,
        adaptive
    )
    
    # 5. Post-process Output
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("Vertices must be (V, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Faces must be (F, 3)")
        
    return vertices, faces

def extract_mesh_core(callback, bbox_min, bbox_max, min_depth, max_depth, iso_value, angle_threshold, adaptive):
    """Stub for the Rust core extraction routine. Returns empty arrays in this standalone example."""
    # In the actual implementation, this traverses the octree, evaluates callback, and generates mesh [S2, unofficial]
    return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
```

**Pitfalls:**
*   Raises `ValueError` if bounds are invalid (e.g., zero size or negative dimensions) or if dimensions are inconsistent (e.g., 2D bounds with 3D resolution) [S1, unofficial].

## Subtopics

### [Manual Shell Extraction](2153-manual-shell-extraction.md)
Manual Shell Extraction separates a polygonal isosurface mesh into its disjoint connected components (shells) to handle visual occlusion in dense volumetric datasets. Unlike global volume rendering, this method operates on the extracted polygonal mesh to enable individual interaction, measurement, and occlusion management of specific regions. It distinguishes itself from automated connectivity filters by allowing explicit user selection of a specific shell index after extraction.

### Data Mapping onto Isosurfaces
Mapping one data set onto a Field defined by another data set, using the first Field's shape as a sampling surface [S3]. Create an isosurface from a source Field (e.g., temperature) to define the sampling geometry [S3]. Use the Map module to sample values from a target Field (e.g., cloud-water density) onto the isosurface [S3]. To map colors, use the Mark module to temporarily rename the colors component to data [S3]. To avoid range mismatch, substitute a Color and Colormap pair connected to the original full-range Field [S3]. Map always maps from the data component; to map colors, they must be marked as data first [S3]. Mapping data then coloring yields different results than coloring then mapping if the range of mapped values differs from the full data range [S3].

## Operating characteristics
*   **Time Complexity:** Depends on the octree depth and the complexity of the implicit function [S2, unofficial]. The number of leaf cells per axis is $2^{max\_depth}$ [S2, unofficial]. Each cell requires function evaluations via the callback adapter [S2, unofficial].
*   **Memory Complexity:** Proportional to the number of vertices and faces in the output mesh, plus the overhead of the octree structure [S2, unofficial]. The API avoids storing the full grid, making it suitable for high-resolution or infinite domains [S2, unofficial].
*   **Performance:** The core extraction is implemented in Rust for performance [S2, unofficial]. The Python layer adds minimal overhead via the callback adapter [S2, unofficial].
*   **Strengths:** No need to pre-compute or store large voxel grids [S2, unofficial]. Adaptive resolution allows high detail where the surface is present [S2, unofficial]. Supports arbitrary implicit functions [S2, unofficial].
*   **Limitations:** Requires a callable function, which may be slower than accessing pre-computed grid data [S2, unofficial]. Gradient estimation via finite differences adds computational cost [S2, unofficial]. Non-cubic bounding boxes are expanded, potentially wasting computation [S2, unofficial].
*   **When to use:** When the volume is defined analytically or is too large to fit in memory as a grid [S2, unofficial]. When adaptive resolution is beneficial [S2, unofficial].
*   **When not to use:** When the volume is already available as a dense grid and performance is critical (direct grid traversal may be faster) [S2, unofficial]. When the function is extremely expensive to evaluate [S2, unofficial].

## Background
The Isosurface Extraction API is implemented in the `isomesh` library, which provides a Python interface for mesh extraction from implicit functions [S2, unofficial]. It leverages a Rust core for efficient computation [S2, unofficial]. The API design follows common patterns in scientific visualization libraries, providing a high-level interface for complex geometric operations [S2, unofficial].

## Sources
[S1] pmneila/PyMCubes, https://github.com/pmneila/PyMCubes, fetched 2026-10-26 (unofficial)
[S2] narnia-ai-mason/isomesh, https://github.com/narnia-ai-mason/isomesh, fetched 2026-10-27 (unofficial)
[S3] User's Guide - Visualization Techniques, https://theochem.mercer.edu/dxdocs/pages/usrgu063.htm, fetched 2026-10-28
