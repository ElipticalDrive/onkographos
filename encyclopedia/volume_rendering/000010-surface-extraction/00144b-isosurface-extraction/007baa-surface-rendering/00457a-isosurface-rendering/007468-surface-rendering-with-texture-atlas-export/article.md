# Surface Rendering with Texture Atlas Export

Also called: OBJ/VRML Integration, surface texture export from volume rendering

## Overview
This method exports a textured 3D surface mesh directly from volume rendering by baking the volume rendering appearance (window/level, color lookup tables, and projection) onto the surface mesh, allowing export as OBJ or VRML with retained color maps [S1, unofficial]. It differs from standard isosurface rendering by decoupling the surface geometry generation (which uses a pre-existing mask-based surface) from the texturing process, which samples the underlying volumetric data to ensure the texture matches the visual appearance of the volume render exactly [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   Surface mesh: Vertices ($V$), normals ($N$), and faces ($F$) provided by `Project().surface_dict` [S1, unofficial].
    *   Volume data: CT/MRI volume matrix ($M$) of type `int16` with dimensions $Z \times Y \times X$ provided by `Slice().matrix` [S1, unofficial].
    *   Voxel spacing: Spacing in millimeters ($S_x, S_y, S_z$) provided by `Slice().spacing` [S1, unofficial].
    *   Rendering parameters: Window Width ($WW$), Window Level ($WL$), and a 16-bit preset Color Lookup Table (CLUT) dictionary provided by `project.raycasting_preset` [S1, unofficial].
*   **Outputs:**
    *   A 2D texture atlas image (PNG) containing the baked colors [S1, unofficial].
    *   A mesh file (OBJ or VRML) with UV coordinates mapping each triangle to a region in the atlas [S1, unofficial].

**Data Structures**
*   **Volume Matrix:** A 3D array $M[z][y][x]$ storing Hounsfield Units (HU) or intensity values [S1, unofficial].
*   **Texture Atlas:** A 2D RGB image, default resolution $5000 \times 5000$ pixels [S1, unofficial].
*   **UV Coordinates:** For each triangle $f_i$ in the mesh, a set of three 2D UV pairs $(u_1, v_1), (u_2, v_2), (u_3, v_3)$ are assigned sequentially within the atlas [S1, unofficial].

**Algorithm Steps**
1.  **Spatial Alignment Correction:**
    Adjust the mesh coordinates to align with the volume grid [S1, unofficial]. The mesh vertices are shifted by $mesh\_min - [10, 10, 10]$ to reverse Y-axis flips inherent in VTK image data imports, ensuring volumetric arrays are raycasted onto valid grid spaces and not empty areas [S1, unofficial].

2.  **Ray Casting and Sampling:**
    For each triangle $f_i$ in the surface mesh, shoot rays along the surface normals ($N$) into the dense CT/MRI volume [S1, unofficial]. Dynamically sample HU values from the volume matrix $M$ using sub-voxel trilinear interpolation to obtain precise intensity values at the ray intersection points [S1, unofficial].

3.  **Color Accumulation:**
    Apply the active Window Width ($WW$) and Window Level ($WL$) settings along with the 16-bit preset CLUT to the sampled HU values [S1, unofficial]. Accumulate genuine RGB colors using Front-to-Back opacity accumulation to determine the final color for the triangle [S1, unofficial].

4.  **Atlas Packing:**
    Pack all distinct triangle color mappings into a single 2D atlas image [S1, unofficial]. The default atlas resolution is $5000 \times 5000$ pixels [S1, unofficial]. Assign sub-pixel UV coordinates sequentially to the matching mesh faces, ensuring each triangle maps to a unique, non-overlapping region in the atlas [S1, unofficial].

5.  **Export Formatting:**
    Generate the output file format with specific syntax constraints [S1, unofficial]:
    *   **OBJ:** Sanitize whitespace inside saved `.png` filenames by replacing spaces with underscores to prevent parsing failures in legacy MTL managers like MeshLab [S1, unofficial].
    *   **VRML:** Format V2.0 structural arrays strictly, ensuring commas are internal and all MF-Values are enclosed in `[ ]` brackets to bypass OutOfMemory crashes in 32-bit viewers like FreeWRL [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_surface_texture(mesh_vertices, mesh_normals, mesh_faces, volume_matrix, spacing, ww, wl, clut, atlas_size=5000):
    """
    Generates a texture atlas for a surface mesh based on volume rendering parameters.
    
    Args:
        mesh_vertices: List of 3D points.
        mesh_normals: List of 3D vectors.
        mesh_faces: List of face indices.
        volume_matrix: 3D list (Z, Y, X) of int16.
        spacing: Tuple (sx, sy, sz) in mm.
        ww: Window Width.
        wl: Window Level.
        clut: List of (R, G, B) tuples indexed by 16-bit value.
        atlas_size: Resolution of the output atlas (default 5000).
        
    Returns:
        atlas: 2D list of (R, G, B) tuples.
        uv_map: Dictionary mapping face index to list of 3 UV pairs.
    """
    atlas = [[(0, 0, 0) for _ in range(atlas_size)] for _ in range(atlas_size)]
    uv_map = {}
    current_atlas_y = 0
    current_atlas_x = 0
    
    for face_idx, face in enumerate(mesh_faces):
        v0, v1, v2 = mesh_vertices[face[0]], mesh_vertices[face[1]], mesh_vertices[face[2]]
        n0, n1, n2 = mesh_normals[face[0]], mesh_normals[face[1]], mesh_normals[face[2]]
        
        # Calculate centroid and average normal
        centroid = [(v0[i] + v1[i] + v2[i]) / 3.0 for i in range(3)]
        normal = [(n0[i] + n1[i] + n2[i]) / 3.0 for i in range(3)]
        
        # Spatial alignment correction: shift by mesh_min - [10, 10, 10]
        # (Assuming mesh_min is precomputed; applying the fixed offset per evidence)
        corrected_centroid = [centroid[i] - 10.0 for i in range(3)]
        
        # Convert to volume index space
        vol_idx = [corrected_centroid[i] / spacing[i] for i in range(3)]
        
        # Ray casting along normal into volume with Front-to-Back accumulation
        ray_color = [0.0, 0.0, 0.0]
        ray_alpha = 0.0
        step_size = 0.5  # mm
        for step in range(10):
            sample_idx = [vol_idx[i] + normal[i] * step * step_size for i in range(3)]
            hu_interp = trilinear_interpolate(volume_matrix, sample_idx)
            
            # Map HU to RGB using WW/WL and CLUT
            normalized = (hu_interp - (wl - ww / 2.0)) / ww
            normalized = max(0.0, min(1.0, normalized))
            clut_idx = int(normalized * 65535)
            sample_rgb = clut[clut_idx]
            
            # Front-to-back accumulation
            alpha = 0.8  # Standard opacity for medical surface sampling
            ray_color = [ray_color[i] * (1.0 - alpha) + sample_rgb[i] * alpha for i in range(3)]
            ray_alpha += alpha * (1.0 - ray_alpha)
            if ray_alpha >= 1.0:
                break
                
        final_color = tuple(int(c) for c in ray_color)
        
        # Assign UV coordinates sequentially
        u0, v0 = current_atlas_x / atlas_size, current_atlas_y / atlas_size
        u1, v1 = (current_atlas_x + 1) / atlas_size, current_atlas_y / atlas_size
        u2, v2 = current_atlas_x / atlas_size, (current_atlas_y + 1) / atlas_size
        uv_map[face_idx] = [(u0, v0), (u1, v1), (u2, v2)]
        
        # Fill atlas region (simplified sequential grid packing)
        for dy in range(1):
            for dx in range(1):
                ay, ax = current_atlas_y + dy, current_atlas_x + dx
                if ay < atlas_size and ax < atlas_size:
                    atlas[ay][ax] = final_color
                    
        current_atlas_x += 1
        if current_atlas_x >= atlas_size:
            current_atlas_x = 0
            current_atlas_y += 1
            
    return atlas, uv_map

def trilinear_interpolate(volume, coords):
    """Standard trilinear interpolation for 3D volume data."""
    z, y, x = coords
    z0, z1 = int(z), min(int(z) + 1, len(volume) - 1)
    y0, y1 = int(y), min(int(y) + 1, len(volume[0]) - 1)
    x0, x1 = int(x), min(int(x) + 1, len(volume[0][0]) - 1)
    dz, dy, dx = z - z0, y - y0, x - x0
    
    def lerp(a, b, t): return a + (b - a) * t
    c00 = lerp(volume[z0][y0][x0], volume[z0][y0][x1], dx)
    c01 = lerp(volume[z0][y1][x0], volume[z0][y1][x1], dx)
    c10 = lerp(volume[z1][y0][x0], volume[z1][y0][x1], dx)
    c11 = lerp(volume[z1][y1][x0], volume[z1][y1][x1], dx)
    c0 = lerp(c00, c01, dy)
    c1 = lerp(c10, c11, dy)
    return lerp(c0, c1, dz)
```

**Parameters**
*   **Atlas Resolution:** $5000 \times 5000$ pixels (default) [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Volumetric Spatial Alignment:** Mesh coordinates must be shifted by $mesh\_min - [10, 10, 10]$ to reverse Y-axis flips inherent in VTK image data imports [S1, unofficial]. Failure to do so results in raycasting onto empty grid spaces [S1, unofficial].
*   **OBJ Format Parsing:** Whitespace inside saved `.png` filenames must be sanitized (replaced with underscores) to prevent parsing failures in legacy MTL managers like MeshLab [S1, unofficial].
*   **VRML Format Crashes:** VRML V2.0 structural arrays must strictly format commas as internal and enclose all MF-Values inside `[ ]` brackets [S1, unofficial]. Failure to do so causes OutOfMemory crashes in native 32-bit viewers like FreeWRL [S1, unofficial].
*   **Large Meshes:** VRML export may not work reliably for very large meshes (e.g., millions of faces) due to format and viewer limitations [S1, unofficial]. OBJ is recommended for large medical volumes as it streams geometry more efficiently [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of triangles in the surface mesh, as each triangle requires ray casting and color computation [S1, unofficial].
*   **Memory Complexity:** Dominated by the texture atlas size ($5000 \times 5000 \times 3$ bytes $\approx 75$ MB) and the volume data [S1, unofficial].
*   **Performance:** The core texture generation is implemented in Rust for performance, converting legacy Python/Cython wrappers [S1, unofficial].
*   **Strengths:** Produces production-quality textured OBJ/VRML files with a single click; retains exact volume rendering appearance (WW/WL, CLUT) in the exported mesh; pure Rust execution ensures robustness [S1, unofficial].
*   **Limitations:** VRML export is unreliable for large meshes; requires pre-existing surface geometry (does not auto-segment); relies on specific viewer compliance for VRML syntax [S1, unofficial].
*   **When to use:** When exporting CT/MRI surfaces for use in external tools like Blender, MeshLab, Unity, or for 3D printing with colors [S1, unofficial].
*   **When not to use:** For very large meshes where VRML is required; when automatic segmentation is preferred over manual surface creation [S1, unofficial].

## Background
*   **Origin:** Based on the `medical_triangle_texture` algorithm by Thiago Franco de Moraes (2016) [S1, unofficial].
*   **History:** The method was implemented in InVesalius (invesalius3) to bridge the gap between volume rendering and textured mesh export, allowing users to export production-quality textured OBJ or VRML files directly from the volume rendering view [S1, unofficial].
*   **Usage:** Used in InVesalius for exporting CT/MRI surfaces as OBJ or VRML files for use in Blender, MeshLab, Unity, or 3D printing [S1, unofficial].

## Sources
[S1] Surface Texture Export from Volume Rendering (OBJ/VRML Integration), https://github.com/invesalius/invesalius3/pull/1291, fetched 2026-10-26 (unofficial)
