# Hardware-Assisted Visibility Ordering (MPVO-based)

Also called: Hardware-assisted depth sorting, MPVO layering algorithm

## Overview
This method extracts a front-to-back visibility order of volumetric boundary primitives (triangles) by iteratively identifying "layers" of mutually non-obstructing polygons using graphics hardware depth and stencil buffers [S1]. Unlike traditional methods that build pairwise visibility relations and perform a topological sort, this approach assigns a layer number to each primitive directly, determining the rendering order without explicit sorting [S1]. It is designed to be significantly faster than software-based visibility sorting (e.g., VSbuffer) and handles dynamic meshes more efficiently than BSP-tree-based approaches [S1].

## How it works
The algorithm processes a set of unclassified triangles $\mathcal{T}$, outputting a sequence of layered sets $\mathcal{T}_i$ where each set contains triangles that are mutually visible (depth-complexity $\le 1$) and ordered from front to back [S1].

**Data Structures:**
*   $\mathcal{T}$: Set of unclassified triangles [S1].
*   $\mathcal{F}$: Candidate set for the current layer [S1].
*   $\mathcal{T}_i$: Set of triangles assigned to layer $i$ [S1].
*   Color Buffer: Stores triangle IDs (via color mapping) to identify which triangle covers each pixel [S1].
*   Stencil Buffer: Tracks depth complexity (number of overlapping primitives) at each pixel [S1].
*   Z-Buffer: Standard depth buffer [S1].

**Parameters:**
*   Block Size: For the subdivision optimization, $64 \times 64$ pixels is experimentally optimal [S1].
*   Z-Test: `GL_LESS` for initial pass, `GL_GEQUAL` for refinement [S1].
*   Stencil Op: `GL_INCR` on any projection [S1].

**Algorithm Steps:**
1.  **Initialization:** Set $\mathcal{T}$ to the input set of triangles [S1].
2.  **Outer Loop:** While $\mathcal{T} \neq \emptyset$, loop [S1].
3.  **Candidate Selection:**
    *   Clear the color buffer [S1].
    *   Disable the stencil buffer [S1].
    *   Configure Z-test to `GL_LESS` and clear Z-buffer to 1.0 (far plane) [S1].
    *   Render all triangles in $\mathcal{T}$ [S1].
    *   Read back the color buffer [S1].
    *   Assign any triangle present in the color buffer to the candidate set $\mathcal{F}$ [S1]. These are potential layer members but may be obscured by others [S1].
4.  **Refinement (Inner Loop):** While depth-complexity of $\mathcal{F} > 1$, do [S1]:
    *   (4a) Clear and enable the stencil buffer [S1].
    *   (4b) Clear the color buffer [S1].
    *   (4c) Configure Z-test to `GL_GEQUAL` and clear Z-buffer to 0.0 (near plane) [S1].
    *   (4d) Configure Stencil: `glStencilFunc(GL_ALWAYS, ~0, ~0)` and `glStencilOp(GL_KEEP, GL_INCR, GL_INCR)` [S1].
    *   (4e) Render all triangles in $\mathcal{F}$ [S1].
    *   (4f) Read back the color and stencil buffers [S1].
    *   (4g) For each pixel where the stencil value is $> 1$:
        *   Identify the triangle covering that pixel from the color buffer [S1].
        *   Remove that triangle from $\mathcal{F}$ [S1].
        *   Re-insert the triangle into $\mathcal{T}$ [S1].
    *   (4h) If no pixel has stencil value $> 1$, exit the inner loop [S1].
5.  **Layer Assignment:** Assign $\mathcal{T}_i = \mathcal{F}$ and increment the layer number [S1].
6.  **Termination Check:** If the number of triangles in $\mathcal{T}$ did not change during the outer loop iteration (i.e., no triangles were removed from $\mathcal{T}$), stop [S1]. The remaining triangles in $\mathcal{T}$ contain a cycle or are orthogonal to the view direction [S1].

**Optimization: Subdivision Scheme**
To avoid reading and scanning the entire frame buffer when layers become small:
*   Divide the image into blocks (e.g., $64 \times 64$) [S1].
*   Track pixel coverage per block [S1].
*   If a pixel is not covered after Step 3, it is never covered again [S1]. Skip reading/scanning that block in subsequent iterations [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hardware_assisted_visibility_ordering(triangles):
    """
    Input: triangles - list of triangle objects with unique IDs and covered pixels
    Output: layers - list of lists, where layers[i] contains triangle IDs for layer i
    """
    T = set(triangles)  # Unclassified triangles
    layers = []
    layer_idx = 0
    
    while T:
        T_size_before = len(T)
        
        # Step 3: Candidate Selection
        state['color_buffer'] = {}
        state['stencil_enabled'] = False
        state['z_test_mode'] = 'GL_LESS'
        state['z_buffer'] = {p: 1.0 for p in pixels}
        render_triangles(T)
        color_buffer = state['color_buffer']
        
        F = set()
        for pixel, tri_id in color_buffer.items():
            F.add(tri_id)
                
        # Step 4: Refinement (Inner Loop)
        while check_depth_complexity(F) > 1:
            state['stencil_buffer'] = {}
            state['stencil_enabled'] = True
            state['z_test_mode'] = 'GL_GEQUAL'
            state['z_buffer'] = {p: 0.0 for p in pixels}
            render_triangles(F)
            
            stencil_buffer = state['stencil_buffer']
            color_buffer = state['color_buffer']
            
            removed_from_F = set()
            for pixel, stencil_val in stencil_buffer.items():
                if stencil_val > 1:
                    tri_id = color_buffer.get(pixel)
                    if tri_id is not None:
                        removed_from_F.add(tri_id)
            
            for tri_id in removed_from_F:
                F.remove(tri_id)
                T.add(tri_id)
                
            if not removed_from_F:
                break
                
        # Step 4d: Layer Assignment
        layers.append(list(F))
        layer_idx += 1
        
        # Remove classified triangles from T
        T -= F
        
        # Step 5: Termination Check
        if len(T) == T_size_before:
            break
            
    return layers

# Helper functions simulating hardware operations
state = {}
pixels = [] # List of all screen pixels

def render_triangles(tri_set):
    for tri in tri_set:
        for pixel in tri.covered_pixels:
            z = pixel.z
            if state['z_test_mode'] == 'GL_LESS' and z < state['z_buffer'].get(pixel, 1.0):
                state['z_buffer'][pixel] = z
                state['color_buffer'][pixel] = tri.id
            elif state['z_test_mode'] == 'GL_GEQUAL' and z >= state['z_buffer'].get(pixel, 0.0):
                state['z_buffer'][pixel] = z
                state['color_buffer'][pixel] = tri.id
            if state['stencil_enabled']:
                state['stencil_buffer'][pixel] = state['stencil_buffer'].get(pixel, 0) + 1

def check_depth_complexity(tri_set):
    # In implementation, this is determined by the inner loop's stencil buffer check.
    # If the inner loop finds no pixels with stencil > 1, the loop breaks, and F is valid. [G]
    return 1
```

## Subtopics

### Hardware-Assisted Visibility-Ordering Algorithm
A technique for computing a visibility ordering of a set of acyclic primitives by assigning a layer number to each primitive, which directly determines the visibility ordering, using a combination of the z- and stencil buffers of graphics hardware [S1]. It is considerably faster than VSbuffer because it requires a much smaller number of buffer reads for typical datasets [S1]. Unlike traditional methods (e.g., XMPVO, BSP-XMPVO) that build pairwise visibility relations and run a topological sort, this method assigns layer numbers directly via hardware buffers, avoiding the explicit topological sort phase for the boundary [S1]. Unlike VSbuffer which sorts all volumetric primitives, this technique only sorts the boundary cells and uses MPVO relations for the interior, requiring adjacency information [S1].

## Operating characteristics
*   **Time Complexity:** Worst-case $O(n^2)$ where $n$ is the number of triangles (if all behind a single pixel) [S1]. Typical complexity $O(nd)$ where $d$ is depth complexity [S1].
*   **Memory Complexity:** Requires access to color, stencil, and z-buffers [S1]. Subdivision scheme reduces memory bandwidth usage by limiting buffer reads to covered blocks [S1].
*   **Performance:** Subdivision scheme can speed up performance by over 4 times [S1]. Scanning layers and reading buffers dominate execution time [S1].
*   **Hardware Dependency:** Performance varies by architecture. On SGI Octane, scanning time dominates. On HP PC, reading time is significantly higher [S1].
*   **Strengths:** Fast for typical datasets; handles dynamic meshes better than BSP-based methods; avoids explicit topological sort [S1].
*   **Limitations:** Does not handle cycles or triangles orthogonal to the view direction automatically [S1]. Performance degrades with high depth complexity. Symmetric datasets (e.g., spheres) may not benefit from subdivision optimization [S1].
*   **When to Use:** When fast visibility ordering of boundary primitives is needed for volume rendering, especially with dynamic meshes [S1].
*   **When Not to Use:** When the scene contains cycles or is highly symmetric and subdivision optimization is critical [S1].

## Background
The method was proposed as a hardware-assisted alternative to software-based visibility ordering algorithms like XMPVO and BSP-XMPVO [S1]. Traditional methods build pairwise visibility relations and perform a topological sort, which is slow for large datasets and dynamic meshes [S1]. This technique exploits graphics hardware (z- and stencil buffers) to assign layer numbers directly, enabling fast unstructured volume rendering [S1]. It was implemented in OpenGL and tested on SGI Octane and HP PC architectures [S1].

## Sources
[S1] A Hardware-Assisted Visibility-Ordering Algorithm With Applications To Volume Rendering, https://doi.org/10.2312/vissym/vissym01/235-242, fetched 2026-10-24
