# Debug Voxel Visualization

Also called: Collision Debug Visualization, DisplayVolume, Voxel Debug Rendering, Voxel Sphere Debug, VoxelMap::visualize

## Overview
Debug Voxel Visualization renders a 3D voxel grid as individual geometric primitives (typically cubes or spheres) for each active voxel by iterating through the voxel data array and drawing a pre-loaded model at each non-transparent position [S2, unofficial]. It solves the problem of visualizing the internal structure and collision state of dense voxel grids by converting scalar field data into explicit geometry [G]. It differs from [Axis-Aligned Bounding Box Geometry](1317-axis-aligned-bounding-box-geometry.md) by rendering the full volume of occupied cells rather than just their boundaries, and from [Diagonal Voxel Peek Rendering](16667-diagonal-voxel-peek-rendering.md) by providing a complete, non-occluded view of the voxel distribution rather than a perspective-based peek [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 1D array of voxel data (typically RGBA bytes), metadata defining the grid dimensions ($w, h, d$) and voxel size, and a threshold value for active voxels [G].
*   **Output:** A set of geometric primitives (cubes/spheres) submitted to the graphics pipeline, positioned at their respective grid coordinates [G].

**Data Structures:**
*   **Voxel Data:** Stored as a 1D array of `GLubyte` (RGBA), with total size $w \times h \times d \times 4$ bytes [S2, unofficial].
*   **Indexing:** Uses row-major ordering. The 1D array index for a voxel at $(x, y, z)$ is calculated as:
    $$ \text{arrayPos} = 4 \times (x + y \times \text{voxelmap\_size} + z \times \text{voxelmap\_size} \times \text{voxelmap\_size}) $$
    where $\text{voxelmap\_size}$ represents the grid dimension per axis (assuming a cubic or square-base grid) [S2, unofficial].
*   **Metadata:** Includes dimensions ($w, h, d$) and optional scaling factors [S1, unofficial].

**Parameters:**
*   **dontDraw (Alpha Threshold):** Float threshold below which voxels are skipped. Default is $0.0f$ [S2, unofficial].
*   **intensityThreshold:** Float in range $[0.0, 1.0]$. Voxels with intensity below this value are skipped during debug sphere spawning [S1, unofficial].
*   **sphereRadius:** Float in mm units before scaling. Default is $0.5f$ [S1, unofficial].
*   **maxSpheres:** Int safety cap for spawned debug spheres. Default is $5000$ [S1, unofficial].
*   **voxelOffset:** 3D offset vector applied to align the centered cube model origin to the voxel grid position. Calculated as $(1.0f / \text{voxelmap\_size}, 1.0f / \text{voxelmap\_size}, 1.0f / \text{voxelmap\_size})$ [S2, unofficial].

**Steps:**
1.  **Load Metadata:** Load metadata (e.g., from a JSON file) and parse into a `VolumeMetadata` structure. Validate that the dimension length is 3 [S1, unofficial].
2.  **Iterate Grid:** Loop through $x$ from $0$ to $w-1$, $y$ from $0$ to $h-1$, and $z$ from $0$ to $d-1$ [S2, unofficial].
3.  **Calculate Index:** Compute the 1D array index for the current voxel using the formula above [S2, unofficial].
4.  **Check Activity:** Extract the alpha channel from the RGBA byte at `arrayPos + 3`. If the alpha value is below `dontDraw` (or intensity below `intensityThreshold`), skip this voxel [S2, unofficial][S1, unofficial].
5.  **Normalize Color:** If active, normalize the RGB values by dividing by $255.0f$ [S2, unofficial].
6.  **Compute Position:** Calculate the world position using the voxel coordinates and offset:
    $$ \text{worldPos} = \text{voxelOffset} + \text{vC\_to\_wC}(\text{vec3}(x, y, z), \text{voxelmap\_size}) $$
    where $\text{vC\_to\_wC}$ converts voxel coordinates to world coordinates by scaling with the voxel map size [S2, unofficial].
7.  **Render Primitive:** Set the shader color to the normalized RGB values and draw the pre-loaded voxel model (cube or sphere) at `worldPos` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def debug_voxel_visualization(voxel_data, metadata, alpha_threshold=0.0, intensity_threshold=0.0, max_spheres=5000):
    """
    Renders active voxels as geometric primitives.
    
    Args:
        voxel_data: 1D array of RGBA bytes (GLubyte).
        metadata: Object containing w, h, d, and voxelmap_size.
        alpha_threshold: Minimum alpha value to render a voxel.
        intensity_threshold: Minimum intensity to render a voxel.
        max_spheres: Safety cap for rendered primitives.
        
    Returns:
        List of (position, color) tuples for the graphics pipeline.
    """
    w, h, d = metadata.w, metadata.h, metadata.d
    voxelmap_size = metadata.voxelmap_size
    voxel_offset = (1.0 / voxelmap_size, 1.0 / voxelmap_size, 1.0 / voxelmap_size)
    
    rendered_primitives = []
    count = 0
    
    # Iterate through the 3D grid
    for z in range(d):
        for y in range(h):
            for x in range(w):
                if count >= max_spheres:
                    break
                
                # Calculate 1D index for RGBA data
                array_pos = 4 * (x + y * voxelmap_size + z * voxelmap_size * voxelmap_size)
                
                # Extract RGBA values
                r = voxel_data[array_pos]
                g = voxel_data[array_pos + 1]
                b = voxel_data[array_pos + 2]
                a = voxel_data[array_pos + 3]
                
                # Check alpha threshold
                if a < alpha_threshold:
                    continue
                
                # Normalize RGB
                color = (r / 255.0, g / 255.0, b / 255.0)
                
                # Calculate world position
                world_pos = (
                    voxel_offset[0] + x * voxelmap_size,
                    voxel_offset[1] + y * voxelmap_size,
                    voxel_offset[2] + z * voxelmap_size
                )
                
                # Add primitive to list
                rendered_primitives.append({
                    'position': world_pos,
                    'color': color,
                    'type': 'cube'
                })
                count += 1
            
            if count >= max_spheres:
                break
        if count >= max_spheres:
            break
            
    return rendered_primitives
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision issues may arise when converting voxel indices to world coordinates for very large grids. Use double precision for coordinate calculations if necessary [G].
*   **Boundaries:** Ensure the `voxelOffset` correctly centers the primitive within the voxel cell to avoid gaps or overlaps [S2, unofficial].
*   **Degenerate Input:** If the voxel data array is empty or dimensions are zero, the loop should terminate immediately without error [G].

## Subtopics

### [Wireframe Block Highlighter](10884-wireframe-block-highlighter.md)
The Wireframe Block Highlighter draws a wireframe outline around a target voxel block using 12 LineRenderer components. It solves the problem of identifying specific block coordinates in a dense voxel grid by drawing a wireframe box slightly larger than the block itself [G]. It differs from face-based highlighting methods by enclosing the entire volume of the block rather than marking a specific surface normal, making it suitable for general selection or debugging where the block's position is the primary concern rather than its orientation [G].

### [Matplotlib 3D Voxel Rendering with Internal Faces](15315-matplotlib-3d-voxel-rendering-with-internal-faces.md)
This method enables the rendering of all voxel faces in a 3D volume, including occluded internal faces, by overriding the standard Matplotlib `voxels` method. The standard method only renders surface faces, hiding internal voxels even if they have alpha transparency.

### [Cascaded Voxel Cone Tracing Debug Visualization](19404-cascaded-voxel-cone-tracing-debug-visualization.md)
This method renders ray-traced voxel data from a cascaded voxel cone tracing system into a 2D image buffer to visualize specific voxel attributes. It supports four distinct debug modes (opacity, color, energy, and normals) to inspect the internal state of the voxelization and lighting pipeline. Unlike standard rendering which produces a final lit image, this technique isolates and composites raw voxel data for diagnostic purposes.

### Voxel Edges
A visual effect that draws outlines of the voxel shapes on the grid with a specified width [S4, unofficial]. The width of the voxel edges is controlled by a `width` parameter [S4, unofficial].

### Central Slice Visualization
Visualization technique for inspecting dense voxel grids by plotting central slices along X, Y, and Z axes, with optional hierarchy overlays [S5, unofficial]. It loads the voxel grid and builds an octree, then plots slices for central X/Y/Z axes, optionally overlaying light occupied voxels with red hierarchy overlays from the octree [S5, unofficial].

### CSG FieldMutation & Portal X-Ray
A real-time debug overlay that highlights active Constructive Solid Geometry (CSG) field mutations and non-Euclidean portal throats using concentric distance rings [S6, unofficial]. It auto-fires a demo CSG pulse on step entry or triggers via command [S6, unofficial]. The CSG union operation is computed as $\max(d_{\text{Track}}, -d_{\text{Sphere}})$ [S6, unofficial]. Non-Euclidean Portal throats are defined by uniforms `uPortalsA/B` [S6, unofficial].

### Live Curtain Sweep
An animated vertical laser scanner curtain used to sweep across the scene for SDF X-Ray visualization [S6, unofficial]. It renders an animated vertical curtain sweeping across the viewport [S6, unofficial].

### Sparse Structure Cell Visualization
Visualizing occupied cells in sparse data structures by rendering them as cuboids [S7]. Requires checking if a cell contains particles (not just fluid surface) [S7]. The half cell size is defined as $r_c = 0.5 \times C_{\text{max}}$ [S7].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the total number of voxels in the grid ($w \times h \times d$), as every voxel must be checked [S2, unofficial].
*   **Memory Complexity:** $O(N)$ for storing the voxel data array [S2, unofficial].
*   **Performance:** Performance is limited by the number of draw calls if each voxel is rendered individually. Instancing or geometry shaders can mitigate this [G].
*   **Strengths:** Provides a clear, explicit view of the voxel distribution and internal structure. Easy to implement [S2, unofficial].
*   **Limitations:** Can be visually cluttered for dense grids. High memory and CPU usage for large grids if not optimized [G].
*   **When to Use:** Debugging voxel collision, visualizing internal structure, or inspecting sparse voxel data [S2, unofficial][S7].
*   **When Not to Use:** Real-time rendering of large, dense volumes where performance is critical; use ray marching or ray casting instead [G].

## Background
The technique is implemented in open-source voxel engines such as VXCT [S2, unofficial] and VoxelEngine [S3, unofficial], which use it to render voxel grids as individual cube models [S2, unofficial] and visualize collision checks via AABBs [S3, unofficial].

## Sources
[S1] guillaume-schneider/vrdf-sdk, https://github.com/guillaume-schneider/vrdf-sdk, fetched 2026-10-26 (unofficial)
[S2] Helliaca/VXCT, https://github.com/Helliaca/VXCT, fetched 2026-10-26 (unofficial)
[S3] Lensimax/VoxelEngine: Voxel Engine is game ..., https://github.com/Lensimax/VoxelEngine, fetched 2026-10-27 (unofficial)
[S4] Milestone 13: MagicaVoxel look (.vox, DDA voxel grid, sun/sky, bloom, style voxel), https://github.com/adriendjn/mypbr/pull/10, fetched 2026-10-25 (unofficial)
[S5] hsafari68/Voxelerate, https://github.com/hsafari68/Voxelerate, fetched 2026-10-26 (unofficial)
[S6] feat(sdf-wizard): [W] 20-Second SDF X-Ray & Measurement Wizard (uDebugVizMode 1..5 + live caliper), https://github.com/bourkefloyd/gemini-4-argon-sfhackathon-2026/pull/23, fetched 2026-10-26 (unofficial)
[S7] Multi‐Level Memory Structures for Simulating and Rendering Smoothed Particle Hydrodynamics, https://doi.org/10.1111/cgf.14090, fetched 2026-10-28
