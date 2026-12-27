# Absorption-Only Radiography via Unsorted Hexahedron Projection


## Overview
This method simulates X-ray radiographs for curvilinear hexahedral meshes in the absorption-only regime ($J=0$) by accumulating optical thickness additively, which removes the need for a global back-to-front visibility sort [S1, unofficial]. It differs from siblings like [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md) by projecting hexahedral cells directly using Max's triangle fan/strip decomposition when possible, reducing mesh storage and rendering time compared to full tetrahedral subdivision [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A curvilinear hexahedral mesh; camera/view parameters; extinction coefficients $K_\nu$ for up to four X-ray wavelength bands [S1, unofficial].
*   **Output:** A 2D image representing the radiograph, where pixel intensity is derived from the accumulated optical thickness [S1, unofficial].

**Data Structures:**
*   **P-buffer:** A floating-point off-screen buffer (texture) aligned with the image plane that stores the accumulated optical thickness $\tau_{acc}$ [S1, unofficial].
*   **Cell Data:** Each hexahedral cell contains vertex positions and extinction coefficients $K_\nu$ [S1, unofficial].

**Steps:**
1.  **Preprocessing (Subdivision):** For each hexahedral cell, determine if it can be projected directly [S1, unofficial]. A cell is valid for direct projection if it is non-degenerate (no coinciding vertices) and the projection of each of its six faces is a convex quadrilateral [S1, unofficial]. If either condition fails, subdivide the hexahedron into tetrahedra using a consistent method [S1, unofficial]. Note that if these tetrahedra share non-planar faces with adjacent non-subdivided cells, gaps or overlaps in viewing ray segments may occur, introducing small errors in total absorption [S1, unofficial].
2.  **Projection Decomposition:** For valid hexahedra, use the method of Max to define triangle fans or strips for all projections of the non-degenerate hexahedron [S1, unofficial]. For subdivided tetrahedra, use the method of Shirley and Tuchman to divide the image plane projection of each tetrahedron into triangle fans [S1, unofficial].
3.  **Attenuation Computation (Software):** For each vertex of the projected primitive, compute the attenuation contribution $A_v$ [S1, unofficial]. The attenuation for each vertex is the extinction coefficient $K_\nu$ times the thickness, where thickness is computed in software using the geometry of the cell [S1, unofficial].
4.  **Rendering (Hardware):** Render the primitives (triangles from fans/strips) to the P-buffer [S1, unofficial]. In a fragment program, interpolate the attenuation for the current cell from the vertex data and add it to the accumulated attenuation taken from an image-aligned texture [S1, unofficial]. Write the floating-point sum to the floating-point off-screen P-buffer [S1, unofficial].
5.  **Texture Synchronization:** After rendering a batch of non-overlapping cells to minimize copy overhead, copy the P-buffer to a texture to keep the texture current for the next iteration [S1, unofficial]. This copy is necessary because writes to output buffers are not guaranteed to be in polygon order, and the texture caching mechanism does not account for textures changing on the fly [S1, unofficial].
6.  **Final Intensity Calculation:** After all cells are processed, the final intensity $I_V$ for each pixel is calculated from the total accumulated optical thickness $\tau_{total}$ [S1, unofficial]. The recurrence for absorption-only radiography is $I_V[i+1] = e^{-\tau[i]} I_V[i]$, where $I_V[i]$ is the intensity at cell $i$ and $\tau[i]$ is the optical thickness of cell $i$ [S1, unofficial]. Solving this recurrence results in a simple product of exponential terms, which is mathematically equivalent to a sum of optical thicknesses [S1, unofficial].

**Parameters:**
*   **Wavelength Bands:** Up to four different X-ray wavelength bands can be accumulated in parallel using the red, green, blue, and alpha channels of the buffer [S1, unofficial].
*   **Batch Size:** The number of non-overlapping cells rendered per pass is chosen to minimize the cost of P-buffer to texture copies [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_radiograph(hexahedra, camera, extinction_coeffs, image_size):
    # Preprocessing: separate valid hexahedra from those needing subdivision
    valid_hexes, tets = [], []
    for hex in hexahedra:
        if is_valid_hex(hex, camera):
            valid_hexes.append(hex)
        else:
            # Subdivide into tetrahedra using a consistent method [G]
            tets.extend(subdivide_hex_to_tets(hex))

    # Decompose into rasterizable primitives
    primitives = []
    for hex in valid_hexes:
        # Max's method for triangle fans/strips [S1, unofficial]
        primitives.extend(decompose_hex_to_prims(hex, camera))
    for tet in tets:
        # Shirley and Tuchman's triangle fan decomposition [S1, unofficial]
        primitives.extend(decompose_tet_to_prims(tet, camera))

    # Group into batches of non-overlapping cells to minimize texture copies
    batches = group_into_non_overlapping_batches(primitives)

    # Initialize floating-point P-buffer (image-aligned texture)
    p_buffer = create_zeros_texture(image_size, channels=4)

    for batch in batches:
        for prim in batch:
            verts = compute_vertex_attenuation(prim, extinction_coeffs)
            render_primitive(prim, verts, p_buffer)
        # Synchronize: copy P-buffer to texture for next iteration
        p_buffer = copy_buffer_to_texture(p_buffer)

    # Final intensity calculation
    return final_intensity(p_buffer, image_size)

def is_valid_hex(hex, camera):
    if has_degenerate_vertices(hex):
        return False
    for face in hex.faces:
        if not is_convex(project_face(face, camera)):
            return False
    return True

def compute_vertex_attenuation(prim, extinction_coeffs):
    verts = []
    for v in prim.vertices:
        # Thickness computed in software using cell geometry [S1, unofficial]
        thickness = compute_thickness(v, prim.geometry)
        att = [extinction_coeffs[nu] * thickness for nu in range(4)]
        verts.append({'pos': v.pos, 'att': att})
    return verts

def render_primitive(prim, verts, p_buffer):
    # Hardware rasterization with fragment shader:
    # tau_acc = texture2D(p_buffer, uv).rgba
    # tau_interp = interpolate(verts, uv).rgba
    # tau_new = tau_acc + tau_interp
    # gl_FragColor = tau_new
    pass

def copy_buffer_to_texture(p_buffer):
    # Copy buffer contents to a texture object to update cache [G]
    return p_buffer

def final_intensity(p_buffer, image_size):
    radiograph = create_image(image_size, channels=4)
    for y in range(image_size[1]):
        for x in range(image_size[0]):
            tau = p_buffer.get_pixel(x, y)
            for nu in range(4):
                radiograph[y, x, nu] = exp(-tau[nu])
    return radiograph
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Measured Performance:** Not given in the sources. [S1, unofficial]
*   **Strengths:** Hardware-accelerated; no global sort required; supports curvilinear hexahedra directly; supports multi-spectral (4-channel) accumulation; large saving in mesh storage and rendering time when hexahedral cells can be projected directly [S1, unofficial].
*   **Limitations:** Copies from the P-buffer to a texture are slow, requiring batching of non-overlapping cells; potential small errors due to non-planar face gaps/overlaps after subdivision; limited to absorption-only regime ($J=0$) [S1, unofficial].
*   **When to use:** Industrial and medical X-ray simulation where emissivity is negligible and performance is critical [S1, unofficial].
*   **When not to use:** When emissivity is significant; when high precision is required and non-planar face errors are unacceptable; when hardware does not support floating-point framebuffers [S1, unofficial].

## Background
This method was developed for industrial and medical settings where the self-emission of X-rays from the subject can be neglected [S1, unofficial]. It builds on the polyhedron projection method, which normally requires a back-to-front sort, but adapts it for the absorption-only regime where additive accumulation makes the sort unnecessary [S1, unofficial]. The specific technique for projecting hexahedra uses Max's method, and the subdivision method uses Max et al. The triangle fan decomposition for tetrahedra uses Shirley and Tuchman [S1, unofficial]. The approach was presented in "Hardware-Accelerated Simulated Radiography" [S1, unofficial].

## Sources
[S1] Hardware-Accelerated Simulated Radiography, https://digital.library.unt.edu/ark:/67531/metadc876978/?q=front-to-back compositing, fetched 2026-10-29 (unofficial)
