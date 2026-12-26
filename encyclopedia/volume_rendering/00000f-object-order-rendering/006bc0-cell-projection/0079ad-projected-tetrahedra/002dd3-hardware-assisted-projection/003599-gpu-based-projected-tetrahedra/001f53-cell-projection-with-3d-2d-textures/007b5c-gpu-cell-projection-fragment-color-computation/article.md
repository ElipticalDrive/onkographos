# GPU Cell Projection (Fragment Color Computation)
Also called: Cell Projection with Partial Pre-integration, GPU-based Cell Projection

## Overview
GPU Cell Projection is a hardware-accelerated volume rendering method that decomposes volume hexahedra into tetrahedra and renders them as triangle fans using vertex and fragment shaders [S1]. It solves the problem of interactive volume visualization for large structured datasets by leveraging data regularity to eliminate explicit sorting and using partial pre-integration to allow dynamic transfer function editing [S1]. It sets itself apart from standard projected tetrahedra by offloading the color integration logic to the GPU via texture lookups, and from full pre-integration methods by using a transfer-function-independent $\psi$ table, enabling real-time user interaction [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A regular 3D structured dataset (volume) stored in main memory. The dataset is treated as a grid of hexahedra (volunits).
*   **Output:** A 2D image (framebuffer) with correct alpha compositing and color.

**Data Structures:**
1.  **Volunit:** A single hexahedron from the volume grid. It is decomposed into 5 tetrahedra [S1].
2.  **Triangle Fans:** Each tetrahedron is projected as a triangle fan. A volunit generates up to 20 triangles (4 per tetrahedron $\times$ 5 tetrahedra) [S1].
3.  **Vertex/Color/Normal Arrays:** For `glMultiDrawElements`, three arrays are prepared per volunit:
    *   **Vertex Array:** Contains 5 vertices for each of the 5 tetrahedra (4 basis vertices + 1 "thick" vertex). Recomputed per volunit [S1].
    *   **Color Array:** Contains color values for the vertices. Recomputed per volunit [S1].
    *   **Normal Array:** Contains normal vectors. Computed once for all volunits since the basis geometry is fixed [S1].
4.  **Index Arrays:** Five arrays of indices defining the vertex order for the triangle fans. Created once for all volunits [S1].
5.  **Textures (Fragment Shader):**
    *   **Exponential Texture:** 1D texture (256 positions) storing $e^{-u}$ for $u \in [0,1]$ [S1].
    *   **Transfer Function Texture:** Maps scalar values to RGBA colors [S1].
    *   **$\psi$ Table (Partial Pre-integration):** 2D texture storing pre-computed integration values independent of the transfer function [S1].

**Numbered Steps:**

1.  **Sorting (Traversal Order):**
    *   Determine the viewing vector $\vec{v} = \{v_x, v_y, v_z\}$ [S1].
    *   Iterate through the regular 3D array indices. The order is determined by the signs of $\vec{v}$ components:
        *   If $v_x > 0$, traverse x-indices in ascending order; if $v_x < 0$, descending [S1].
        *   Apply same logic for $y$ and $z$ axes [S1].
        *   The relative order of axes traversal (e.g., x-y-z vs z-y-x) does not matter for regular data [S1].
    *   Only 8 possible traversal orders are sufficient to cover all viewing angles [S1].

2.  **Vertex Shader Execution:**
    *   Read the 5 projected basis vertices (including the thick vertex) from global uniform variables containing the basis hexahedron information [S1].
    *   Displace each vertex correctly based on the viewing direction and thickness [S1].

3.  **Rasterization:**
    *   Rasterize the triangle fans.
    *   Interpolate color information (scalar values) inside each triangle [S1].

4.  **Fragment Shader Execution (Color Computation):**
    *   **Retrieve Front/Back Colors:** Sample the **Transfer Function Texture** using the interpolated scalar values at the front ($s_f$) and back ($s_b$) of the ray segment within the tetrahedron to get colors $C_f$ and $C_b$ [S1].
    *   **Compute Thickness:** Determine the thickness $l$ of the ray segment passing through the tetrahedron [S1].
    *   **Lookup $\psi$ Table:** Use $C_f$, $C_b$, and $l$ to compute indices into the 2D **$\psi$ Table** texture. Retrieve the pre-integration value [S1].
    *   **Compute Final Color:** Combine the retrieved $\psi$ value with $C_f$ and $C_b$ to determine the final fragment color [S1].
    *   **Opacity Calculation:** Compute opacity $\alpha$ using the formula:
        $$ \alpha = 1 - e^{-\tau \cdot l} $$
        where $\tau$ is the mean alpha value and $l$ is the thickness [S1].
    *   **Exponential Lookup:** Instead of computing $e^{-\tau \cdot l}$ on the fly, sample the **Exponential Texture** with $u = \tau \cdot l$ (clamped to $[0,1]$) [S1].

5.  **Optimization (Batching):**
    *   Use `glMultiDrawElements` to render all volunits.
    *   Pass the pre-computed index arrays as arguments to reduce CPU-GPU transfer overhead [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Vertex Shader Logic (Conceptual)
def vertex_shader(volunit_index, view_matrix, projection_matrix):
    # Read global uniform data for the specific volunit
    basis_hexahedron = get_uniform_hexahedron(volunit_index)
    
    # Decompose into 5 tetrahedra
    tetrahedra = decompose_into_5_tetrahedra(basis_hexahedron)
    
    # For each tetrahedron, generate 4 vertices (3 basis + 1 thick)
    # Displace vertices based on view direction
    projected_vertices = []
    for tet in tetrahedra:
        v0, v1, v2, v3 = tet.vertices
        # Displace v3 (thick vertex) based on thickness and view vector
        v3_displaced = displace_vertex(v3, view_vector)
        projected_vertices.append([v0, v1, v2, v3_displaced])
        
    return projected_vertices

# Fragment Shader Logic
def fragment_shader(interpolated_scalar_front, interpolated_scalar_back, thickness_l):
    # 1. Lookup colors from Transfer Function Texture
    # TF_Texture maps scalar -> RGBA
    color_f = sample_texture(TF_Texture, interpolated_scalar_front)
    color_b = sample_texture(TF_Texture, interpolated_scalar_back)
    
    # 2. Compute opacity
    # tau is mean alpha, derived from color_f and color_b or passed as uniform
    # Using exponential texture lookup for e^(-u)
    u = tau * thickness_l
    u_clamped = clamp(u, 0.0, 1.0)
    exp_val = sample_texture(Exponential_Texture, u_clamped)
    alpha = 1.0 - exp_val
    
    # 3. Partial Pre-integration Lookup
    # Compute indices for the 2D Psi table based on C_f, C_b, and l
    # The exact mapping of C_f, C_b, l to 2D indices is implementation-specific
    # but relies on the pre-compiled Psi table independent of TF
    psi_value = sample_psi_table(color_f, color_b, thickness_l)
    
    # 4. Compute final color
    # Combine psi_value with color_f and color_b
    final_color = compute_final_color(psi_value, color_f, color_b)
    
    return final_color, alpha

# Main Render Loop
def render_volume(volume_data, view_vector):
    # 1. Determine traversal order based on view_vector
    # Only 8 orders needed
    traversal_order = get_traversal_order(view_vector)
    
    # 2. Prepare draw calls
    # glMultiDrawElements requires:
    # - Vertex arrays (recomputed per volunit)
    # - Color arrays (recomputed per volunit)
    # - Normal arrays (computed once)
    # - Index arrays (computed once)
    
    for volunit in volume_data[traversal_order]:
        # Update vertex and color arrays for this volunit
        update_vertex_array(volunit)
        update_color_array(volunit)
        
        # Draw using pre-computed indices
        glMultiDrawElements(GL_TRIANGLES, index_arrays, vertex_array, color_array, normal_array)
```

**Parameters:**
*   **Exponential Texture Size:** 256 positions [S1].
*   **Traversal Orders:** 8 possible orders [S1].
*   **Tetrahedra per Volunit:** 5 [S1].
*   **Triangles per Volunit:** Up to 20 [S1].

**Edge Cases and Pitfalls:**
*   **Transfer Function Changes:** Full pre-integration tables depend on the transfer function and require expensive recomputation. Partial pre-integration uses a $\psi$ table independent of visualization attributes, allowing interactive editing [S1]. However, the partial method is slower than simple scalar averaging [S1].
*   **Memory Limitation:** The entire dataset must fit in main memory to avoid swapping [S1].
*   **Clipping:** Clipping must be parallel to one of the volume's bounding box sides to maintain the regular data structure required for implicit sorting [S1].
*   **Rotation:** The model must rotate to change between projection classes, as parallel rendering generates fewer triangles [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Sorting:** $O(n)$ using auxiliary data structures with costly preprocessing, but effectively constant time traversal due to regular data structure exploitation [S1].
*   **Memory:** Data set must fit in main memory [S1]. No extra data structures are created other than the volume data itself and the GPU textures [S1].

**Measured Performance:**
Hardware: Intel Pentium IV 3.6 GHz, 2 GB RAM, nVidia GeForce 6800 256 MB, PCI Express 16x. Viewport: 512x512 [S1].

| Dataset | Verts | Tets | FPS | Nominal M tet/s | Effective M tet/s | Setup (s) | Render (s) | Render % |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Fuel | 262K | 1.2M | 70.78 | 88.5 | 5.99 | 0.005 | 0.009 | 64.28% |
| ToothC | 1M | 5M | 1.22 | 13.1 | 6.30 | 1.377 | 6.484 | 82.47% |
| Tooth | 10M | 52M | 0.24 | 12.7 | 6.61 | - | - | - |
| Foot | 16M | 83M | 0.81 | 67.7 | 6.23 | 4.556 | 9.074 | 66.57% |
| Skull | 16M | 83M | 0.61 | 51.7 | 6.25 | 4.606 | 8.593 | 65.10% |
| Aneurism | 16M | 83M | 2.42 | 201 | 5.35 | 0.199 | 0.210 | 51.34% |

*Note: "Nominal" includes non-contributing tetrahedra; "Effective" counts only rendered tetrahedra [S1].*

**Scaling:**
*   Rendering time dominates total time (>60% in most cases) [S1].
*   As rendering time approaches 100% of total time, performance is bound by graphics card capabilities [S1].
*   Parallel rendering generates fewer triangles than other projection classes, but requires rotation to switch classes [S1].

**Strengths:**
*   High frame rates for large structured datasets on older hardware (GeForce 6800 era) [S1].
*   Interactive transfer function editing via partial pre-integration [S1].
*   Implicit sorting eliminates expensive sorting overhead [S1].

**Limitations:**
*   Requires regular structured data [S1].
*   Partial pre-integration is slower than simple scalar averaging [S1].
*   Clipping is restricted to axes-aligned planes [S1].
*   Memory bound: dataset must fit in RAM [S1].

## Background
**Origin:**
The method is described in "GPU-based Cell Projection for Large Structured Data Sets" [S1]. It builds on the Projected Tetrahedra (PT) method and extends GPU-based Projected Tetrahedra by pre-computing volume rendering integrals into texture maps [S1].

**History and Development:**
*   The method utilizes `glMultiDrawElements` for optimization [S1].
*   It implements partial pre-integration introduced by Moreland and Angel (2004) to overcome the interactive limitations of full pre-integration (Roettger et al., 2000) [S1].
*   Sorting techniques reference Williams (1992), Stein et al. (1994), and Comba et al. (1999) [S1].
*   Implemented in C++ using OpenGL 2.0 with GLSL under Linux [S1].

**Usage:**
Used for direct volume rendering of large structured datasets, such as medical imaging (Tooth, Skull, Aneurism) and scientific simulations (Fuel, Foot) [S1].

## Sources
[S1] GPU-based Cell Projection for Large Structured Data Sets, https://pdfs.semanticscholar.org/069c/a31da4b06a1b5f91c8e35aca50adc966b6b9.pdf, fetched 2026-11-16
