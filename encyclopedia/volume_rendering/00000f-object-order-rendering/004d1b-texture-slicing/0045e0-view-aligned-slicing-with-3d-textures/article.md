# View-Aligned Slicing with 3D Textures

Also called: View-Aligned 3D Texture Slicing, View-aligned slice rendering

## Overview
View-Aligned Slicing with 3D Textures is a direct volume rendering method that stores the entire dataset in a single 3D texture and rasterizes a stack of proxy polygons parallel to the image plane (view-aligned) to sample it [S1, unofficial][S3, unofficial][S4, unofficial]. It solves the sampling artifacts and orientation limitations of axis-aligned 2D texture slicing by ensuring constant Euclidean distance between slices along any light ray, regardless of viewing angle [S1, unofficial][S8, unofficial]. Unlike [Shear-Warp](870-view-aligned-slicing-with-3d-textures.md), which aligns slices with the volume axes and applies a shear transform, this method keeps planes parallel to the projection plane, avoiding shear-warp's rotation artifacts and supporting perspective projection without performance degradation [S4, unofficial][S8, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Volumetric data (scalar field), camera position/orientation (view matrix), number of slices.
*   **Output:** 2D image composited from back-to-front.

**Data Structures:**
1.  **3D Texture:** Stores the volume. Dimensions $(N_x, N_y, N_z)$ are the smallest powers of two $\ge$ voxel counts $(n_x, n_y, n_z)$ [S5, unofficial]. Format is typically `GL_RED` or `GL_LUMINANCE_ALPHA` [S17, unofficial][S2, unofficial].
2.  **Proxy Geometry:** A set of quads (or clipped polygons) representing slice planes. Vertices store 3D texture coordinates $(s, t, r)$ [S19].
3.  **Transfer Function:** Optional 1D texture or shader logic mapping scalar values to color/opacity [S21, unofficial].

**Numbered Steps:**

1.  **Upload Volume:** Load volume data into GPU memory as a single 3D texture [S13][S18]. If data is not power-of-two, the GPU handles scaling via trilinear interpolation [S29, unofficial].
2.  **Compute View-Aligned Slices:**
    *   Determine the number of slices $N_{slices}$ [S14]. A common default is $d/A_z$, where $d$ is the bounding cube diagonal and $A_z$ is voxel spacing, ensuring one sample per voxel when viewed straight-on [S5, unofficial].
    *   Calculate the bounding cube side $d = \sqrt{L_x^2 + L_y^2 + L_z^2}$, where $L$ are the physical dimensions of the volume [S5, unofficial].
    *   Generate $N_{slices}$ parallel planes perpendicular to the view direction, spaced evenly within the volume's depth range [S23, unofficial].
    *   For each plane, compute the intersection with the volume's bounding box to form the proxy polygon vertices [S21, unofficial].
    *   Assign 3D texture coordinates to each vertex. The mapping from world space $(x,y,z)$ to texture space $(s,t,r)$ must account for rotation. The correct transformation order is Rotation, then Scaling, then Translation [S5, unofficial]:
        $$ (s, t, r) = (x, y, z) R^{-1} D^{-1} S T $$
        Where:
        *   $R$ is the inverse of the client's rotation matrix [S5, unofficial].
        *   $D$ is uniform scale by $d$ [S5, unofficial].
        *   $S$ is non-uniform scale by $(d/L_x, d/L_y, d/L_z)$ [S5, unofficial].
        *   $T$ is translation by $(\frac{n_x}{2N_x}, \frac{n_y}{2N_y}, \frac{n_z}{2N_z})$ [S5, unofficial].
        *   *Note:* If voxel spacing is uniform, $S$ becomes uniform and commutes with $R$ [S5, unofficial].
3.  **Render Slices (Back-to-Front):**
    *   Sort slices by depth relative to the camera [S11, unofficial].
    *   For each slice polygon:
        *   Rasterize the polygon. The GPU interpolates the 3D texture coordinates $(s,t,r)$ across the fragment [S19].
        *   Sample the 3D texture using hardware trilinear interpolation [S11, unofficial][S8, unofficial].
        *   Apply the transfer function to obtain color $C_{src}$ and opacity $A_{src}$ [S21, unofficial].
        *   Composite using alpha blending:
            $$ C_{dest} = C_{src} \cdot A_{src} + C_{dest} \cdot (1 - A_{src}) $$
            [S3, unofficial][S25].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_view_aligned_3d_texture(volume_data, view_matrix, num_slices):
    # 1. Upload volume to GPU as 3D texture
    # Dimensions must be powers of two.
    tex_id = create_3d_texture(volume_data)
    
    # 2. Compute proxy geometry
    # Extract view direction from view_matrix
    eye_vector = view_matrix[2:3, 0:3] # Assuming column-major, row 2 is Z/view
    
    # Calculate bounding cube diagonal
    Lx, Ly, Lz = volume_data.physical_dimensions
    d = sqrt(Lx**2 + Ly**2 + Lz**2)
    
    # Determine slice spacing and positions
    # Default: one sample per voxel along the shortest axis when viewed straight
    # Adjusted for general case:
    slice_spacing = d / num_slices
    
    slices = []
    for i in range(num_slices):
        # Calculate depth position along view vector
        # Assuming volume center is at origin in world space
        depth = -d/2 + (i + 0.5) * slice_spacing
        
        # Create a plane perpendicular to eye_vector at 'depth'
        # Generate 4 vertices for a quad large enough to cover the volume
        # Quad size must be at least d to cover any rotation
        quad_size = d / 2
        
        # Basis vectors for the slice plane (orthogonal to eye_vector)
        # Simplified: assume standard up vector for basis generation
        right_vector = cross(eye_vector, vec3(0, 1, 0))
        if length(right_vector) < 1e-6:
            right_vector = cross(eye_vector, vec3(1, 0, 0))
        right_vector = normalize(right_vector)
        up_vector = cross(right_vector, eye_vector)
        
        center = eye_vector * depth # Position of slice center
        
        # Vertices in world space
        v0 = center + (-right_vector - up_vector) * quad_size
        v1 = center + ( right_vector - up_vector) * quad_size
        v2 = center + ( right_vector + up_vector) * quad_size
        v3 = center + (-right_vector + up_vector) * quad_size
        
        # Compute 3D texture coordinates for these vertices
        # Transformation: T * S * R^-1 applied to world coords?
        # Source [S5, unofficial] says: (s,t,r) = (x,y,z) R^-1 D^-1 S T
        # This implies we transform world coords by R^-1, then D^-1, S, T.
        
        tex_coords = []
        for v in [v0, v1, v2, v3]:
            # Apply inverse rotation of the volume (if volume is rotated relative to view)
            # If volume is stationary and camera moves, R is the camera rotation.
            # We need to map world point v to texture space.
            # Let R_cam be the rotation part of view_matrix.
            # The texture space is fixed to the volume.
            # So we rotate v by R_cam^-1 to get volume-relative coords.
            v_rel = rotate(v, inverse(view_matrix.rotation))
            
            # Apply scaling and translation to map to [0,1] range
            # S scales by d/L, T translates by half-voxel offset in texel space
            # D scales by d (uniform)
            # Combined: s = (x_rel * d/Lx + offset) / d ? 
            # From [S5, unofficial]: s(x) = (x + 0.5*nx*Ax) / (Nx*Ax)
            # With bounding cube side d, and N being power-of-two texel count.
            # Let's use the explicit formula from [S5, unofficial] for clarity.
            
            nx, ny, nz = volume_data.voxel_counts
            Nx, Ny, Nz = next_pow2(nx), next_pow2(ny), next_pow2(nz)
            Ax, Ay, Az = volume_data.spacing
            
            x, y, z = v_rel
            
            s = (x + 0.5 * nx * Ax) / (Nx * Ax)
            t = (y + 0.5 * ny * Ay) / (Ny * Ay)
            r = (z + 0.5 * nz * Az) / (Nz * Az)
            
            tex_coords.append(vec3(s, t, r))
            
        slices.append({
            'vertices': [v0, v1, v2, v3],
            'tex_coords': tex_coords,
            'depth': depth
        })
    
    # Sort slices back-to-front
    slices.sort(key=lambda s: s['depth'], reverse=True)
    
    # 3. Render
    enable_alpha_blending(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    bind_texture(tex_id, unit=0)
    set_texture_filter(GL_LINEAR, GL_LINEAR) # Trilinear
    
    for slice in slices:
        draw_quad(slice['vertices'], slice['tex_coords'])
```

**Parameters:**
*   `numSlices`: Number of proxy planes. Default is often $d/A_z$ [S5, unofficial]. Higher values improve quality but reduce performance [S2, unofficial].
*   `sliceDistance`: Controls spacing. Larger spacing decreases rendering time [S7].
*   `quad_size`: Half-width of the proxy quad. Must be $\ge d/2$ to cover the volume during rotation [S29, unofficial].
*   `textureFilter`: Must be `GL_LINEAR` (trilinear) to avoid aliasing and banding [S24, unofficial][S29, unofficial].

**Edge Cases and Pitfalls:**
*   **Non-uniform Voxel Spacing:** If $A_x \neq A_y \neq A_z$, the scaling matrix $S$ is non-uniform and does not commute with rotation $R$. The transformation order must be Rotation, then Scaling [S5, unofficial]. Incorrect order causes shearing distortion.
*   **Perspective Projection:** Sampling rate is not constant for all rays because the distance between sampling points varies with the angle between the slice polygon and the viewing ray [S6, unofficial]. This causes artifacts in fly-throughs with large FOV [S6, unofficial].
*   **Texture Memory Limits:** 3D textures consume significant memory. Max size is limited by hardware (e.g., $128^3$ on older SGI, $256^3$ on some GPUs) [S19][S29, unofficial]. Large volumes require "bricking" (subdivision) [S2, unofficial].
*   **Data Type Mismatch:** Using `sampler3D` for `unsigned short` data results in zero values; use `usampler3D` [S8, unofficial].
*   **Center Misalignment:** If the volume does not fill the 3D texture, the volume center may not coincide with the texture center. Texture matrix translations must align them [S29, unofficial].

## Subtopics

### [Tri-linear Interpolation via LRP](913-tri-linear-interpolation-via-lrp.md)
Tri-linear interpolation via LRP is a GPU-accelerated method for sampling volumetric data stored in 3D textures, estimating the scalar value at arbitrary floating-point coordinates by linearly interpolating the eight surrounding voxel values. It solves the problem of resampling discrete voxel grids into continuous space for volume rendering, providing smoother structural details than direct voxel rendering. It sets itself apart from higher-order methods by using only linear blending factors and from CPU-based raycasting by leveraging hardware rasterization to interpolate texture coordinates "for free" between vertices.

### [Multi-Volume Rendering with Multiple Textures](1568-multi-volume-rendering-with-multiple-textures.md)
This method renders multiple distinct volumetric classes simultaneously by storing each class in a separate 3D texture and combining them during fragment shader execution. It solves the problem of visualizing heterogeneous data where different channels require independent transfer functions and opacities. It sets itself apart from single-volume approaches by allowing independent control of each channel's appearance, and from out-of-core techniques by relying entirely on GPU memory residency for all active channels.

### [Proxy Geometry Compression](1917-proxy-geometry-compression.md)
Proxy Geometry Compression is a technique for storing volume data and proxy geometry locally in graphics hardware to avoid CPU-GPU bandwidth bottlenecks associated with immediate mode rendering. It sets itself apart from immediate-mode splatting by pre-loading compressed proxy geometry templates into GPU memory, leveraging the regularity of rectilinear volumes to achieve high compression ratios (e.g., 171:1). This allows the entire volume representation to reside in local graphics memory, enabling interactive rendering speeds that are significantly faster than sending each splat separately.

### 3D Texture Proxy Geometry
3D Texture Proxy Geometry is a direct volume rendering method that represents the volume as a stack of parallel planes (slabs) textured with 3D texture maps, rasterized and composited using hardware-accelerated tri-linear interpolation [S4, unofficial][S8, unofficial][S5, unofficial]. It solves the problem of interactive volume visualization by offloading the resampling and interpolation of volumetric data to the graphics hardware's texture mapping unit, using view-aligned proxy geometry (polygons parallel to the image plane) to traverse the volume [S1, unofficial][S7]. It differs from [Tri-linear Interpolation via LRP](913-tri-linear-interpolation-via-lrp.md) by using explicit geometric proxy planes rather than linear ray casting, and from [Shear-Warp](870-view-aligned-slicing-with-3d-textures.md) by keeping planes parallel to the projection plane (oblique to the volume) rather than aligned with volume slices, which avoids shear-warp's rotation artifacts and allows perspective projection without performance degradation [S4, unofficial][S8, unofficial].

### [Sm2D (2D Volume Texture Experiment)](3150-sm2d-2d-volume-texture-experiment.md)
Sm2D is a two-dimensional test application implemented as a 2D ray tracer to investigate the applicability of a texture-based approach for smoke volumes. It simplifies the three-dimensional volume rendering problem into a one-dimensional viewport function where tetrahedra are represented by triangles. It sets itself apart from its siblings by serving as a diagnostic tool to demonstrate the precision limits and rotational artifacts inherent in texture-based approximations compared to explicit geometric calculations.

### [Dependent Texture Reads for Classification](5640-dependent-texture-reads-for-classification.md)
Dependent Texture Reads (DTR) is a hardware extension that uses color fragment components to generate texture coordinates, replacing the original color with entries from a texture lookup. It solves the problem of evaluating arbitrary functions, such as transfer functions in volume rendering, by treating the RGB color channels as inputs to a lookup table. Unlike standard texture sampling which uses fixed geometric coordinates, DTR allows the texture coordinates to be dynamically computed from the fragment's color, enabling efficient, hardware-accelerated classification and shading. It differs from sibling methods like Tri-linear Interpolation via LRP by offloading the function evaluation logic to the texture hardware's coordinate generation unit rather than computing it via shader arithmetic.

### [GPU-based 3D Texture Advection](15149-gpu-based-3d-texture-advection.md)
GPU-based 3D Texture Advection is a rendering technique that visualizes vector fields by advecting a texture pattern through a 3D volume using view-aligned slicing. It solves the problem of visualizing unsteady flow structures by maintaining a continuous texture field that evolves according to the flow velocity, rather than compositing discrete splats. It sets itself apart from its sibling [Texture Advection](18803-texture-advection.md) by operating on a 3D grid volume rather than a continuous polygonal mesh.

### Paletted 3D Texture Rendering
Paletted 3D Texture Rendering is a technique using a 3D texture where the index is identical to the scalar value, pointing to a color/opacity palette (transfer function) applied during runtime [S1, unofficial]. It allows simple and fast changes to the transfer function at runtime, unlike pre-classified textures which require complete redefinition of texture data [S1, unofficial]. The 3D texture uses format `GL_COLOR_INDEX8_EXT` (8-bit index), and the palette is a 1D texture with 256 RGBA entries [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot W \cdot H)$, where $N$ is the number of slices and $W \cdot H$ is the image resolution. It is an image-order technique; cost scales with pixels, not scene complexity [S21, unofficial][S24, unofficial].
*   **Memory Complexity:** $O(W \cdot H \cdot D)$ for the 3D texture storage, where $D$ is the depth dimension [S24, unofficial].
*   **Performance:** Historically much faster than ray casting due to high rasterization performance [S11, unofficial]. However, performance degrades linearly with the number of proxy planes [S2, unofficial]. Limited by fill rates and data transfer rates [S12].
*   **Strengths:** Constant Euclidean distance between slices along light rays; no artifacts from viewing angles; leverages hardware trilinear interpolation for smooth results; supports arbitrary viewing angles without shear-warp artifacts [S1, unofficial][S8, unofficial].
*   **Limitations:** Cannot skip unseen voxels (all voxels are rendered) [S3, unofficial]; perspective projection causes variable sampling rates leading to artifacts in fly-throughs [S6, unofficial]; limited by texture memory size; requires 3D texture hardware support [S4, unofficial][S19].
*   **When to Use:** Interactive visualization of moderately sized volumes on hardware with 3D texture support; applications requiring arbitrary viewing angles without shear artifacts.
*   **When Not to Use:** Very large volumes exceeding texture memory (requires bricking, which is inefficient) [S3, unofficial][S6, unofficial]; applications requiring adaptive sampling or complex optical models (ray casting is superior) [S21, unofficial]; perspective fly-throughs with large FOV [S6, unofficial].

## Background
Originated with Cabral et al. in 1994, who popularized 3D texture mapping for non-shaded volume rendering on the SGI RealityEngine [S3, unofficial][S4, unofficial]. The RealityEngine was the first hardware to implement 3D texture mapping, but its high cost limited common usage [S4, unofficial]. The method became mainstream with the introduction of affordable GPUs supporting 3D textures (e.g., ATI Radeon in 2000, NVIDIA GeForce) [S6, unofficial]. It is widely used in medical imaging and scientific visualization for real-time exploration of volumetric data [S2, unofficial][S21, unofficial].

## Sources
[S1] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S2] Visualización de grandes volúmenes vía bricking y texturas 3D, https://core.ac.uk/works/79987515, fetched 2026-10-27 (unofficial)
[S3] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S4] A system for real-time rendering of compressed time-varying volume data, https://doi.org/10.7939/r3041m, fetched 2026-10-26 (unofficial)
[S5] NASA Technical Reports Server (NTRS) 19970022121: Direct Volume Rendering with Shading via Three-Dimensional Textures, https://archive.org/details/NASA_NTRS_Archive_19970022121, fetched 2026-10-26 (unofficial)
[S6] Volume rendering techniques for general purpose graphics hardware, https://opus4.kobv.de/opus4-fau/files/9/Dissertation.pdf, fetched 2026-10-26 (unofficial)
[S7] Real-time procedural volumetric fire, https://doi.org/10.1145/1230100.1230131, fetched 2026-11-05
[S8] upupming/volume-rendering, https://github.com/upupming/volume-rendering, fetched 2026-10-26 (unofficial)
[S9] jaanonim/volume-rendering, https://github.com/jaanonim/volume-rendering, fetched 2026-10-26 (unofficial)
[S10] Rendering Forest Scenes in Real-Time, https://doi.org/10.2312/egwr/egsr04/093-102, fetched 2026-10-26
[S11] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S12] Recent advances in hardware-accelerated volume rendering, https://doi.org/10.1016/s0097-8493(03)00146-8, fetched 2026-10-26
[S13] 16.2.2 3D Texture Volume Rendering - OpenGL, https://www.opengl.org/archives/resources/code/samples/sig99/advanced99/notes/node299.html, fetched 2026-10-27
[S14] 13.2 3D Texture Volume Rendering - OpenGL, https://www.opengl.org/archives/resources/code/samples/advanced/advanced97/notes/node181.html, fetched 2026-10-27
[S15] 13.2 3D Texture Volume Rendering, https://web.tecgraf.puc-rio.br/~ismael/Cursos/Cidade_CG/labs/OpenGL/OpenGL_siggraph1998/node226.html, fetched 2026-10-27
[S16] 16.2.2 3D Texture Volume Rendering - bluevoid.com, http://bluevoid.com/opengl/sig00/advanced00/notes/node308.html, fetched 2026-10-27
[S17] Volumetric Render Engine - GitHub, https://github.com/mikejernil/volumetric-render-engine, fetched 2026-10-27 (unofficial)
[S18] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S19] Interactive Volume Rendering Using 3D Texture-Mapping ..., https://web.cs.ucdavis.edu/~okreylos/PhDStudies/Winter2000/TextureMapping.html, fetched 2026-10-27
[S20] Interactive Volume Rendering On PC Hardware (PDF), http://gd.tuwien.ac.at/visual/OpenQVis/Publ.2000.5.pdf, fetched 2026-10-27 (unofficial)
[S21] Volume ray casting techniques and applications using general purpose computations on graphics processing units, https://repository.rit.edu/cgi/viewcontent.cgi?article=6466&context=theses, fetched 2026-10-28 (unofficial)
[S22] view aligned slices - OpenGL: Advanced Coding, https://community.khronos.org/t/view-aligned-slices/38447, fetched 2026-10-28 (unofficial)
[S23] instantreality 1.0 - tutorial - Volume Rendering, https://doc.instantreality.org/tutorial/volume-rendering/, fetched 2026-10-28 (unofficial)
[S24] GitHub - divineaugustine/VolumeRendering_OGL: Supporting sample ..., https://github.com/divineaugustine/VolumeRendering_OGL, fetched 2026-10-28 (unofficial)
[S25] Interactive Volume Rendering on Standard PC Graphics ..., https://courses.cs.duke.edu/spring03/cps296.8/papers/VolVisforPCHardware.pdf, fetched 2026-10-28
[S26] Hardware-based view-independent cell projection, https://www.semanticscholar.org/paper/Hardware-based-view-independent-cell-projection-Weiler-Kraus/36615d19709bce724437ec3257e43a1916f7de26, fetched 2026-10-29
[S27] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S28] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S29] Texture Mapping Based Volume Rendering, https://www.ciroduran.com/files/Tesis.pdf, fetched 2026-10-29 (unofficial)
[S30] GPU Gems - 第39章基于纹理的体绘制技术[译], http://pkuwwt.github.io/scholarship/2013-12-04-gpugems-ch39-texture-based-volume-rendering/, fetched 2026-10-30
[S31] Issue in rotating 3D view of DICOM images using jogl, https://www.stackoverflow.com/questions/28230714, fetched 2026-10-30 (unofficial)
[S32] Texture mapping: A new tool for molecular graphics, https://mikro.naprvyraz.sk/docs/Coding/2/TEXTMAP.TXT, fetched 2026-10-30
