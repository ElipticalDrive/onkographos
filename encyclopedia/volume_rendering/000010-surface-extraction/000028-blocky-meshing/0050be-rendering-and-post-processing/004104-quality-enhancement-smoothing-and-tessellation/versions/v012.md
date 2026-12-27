# Quality Enhancement (Smoothing and Tessellation)
Also called: Detail tessellation, Post-processing smoothing

## Overview
Quality Enhancement applies smoothing operators and detail tessellation to block-like meshes extracted from volumetric data to improve visual quality [S1, unofficial]. It differs from sibling methods like [Block Mesh Alpha Rendering](3569-block-mesh-alpha-rendering.md) and [Crossed Vegetation Rendering](18924-crossed-vegetation-rendering.md) by focusing on post-extraction geometric refinement rather than crack filling or alpha blending [S1, unofficial].

## How it works
Quality enhancement consists of two primary stages: geometric smoothing and detail tessellation, often followed by specific texturing strategies [S1, unofficial].

### Inputs and Outputs
*   **Input**: A blocky surface mesh (typically quadrilateral) extracted from volumetric data, along with optional displacement maps and texture maps [S1, unofficial].
*   **Output**: A smoothed, high-resolution mesh with fine geometric detail, ready for rasterization [S1, unofficial].

### Data Structures
*   **Mesh**: A collection of vertices and faces, often represented as a quadrilateral mesh to facilitate surface diffuse flow [S1, unofficial].
*   **Displacement Maps**: Textures storing height information for tessellation [S1, unofficial].
*   **Texture Maps**: Textures storing color or normal information [S1, unofficial].

### Steps

#### 1. Smoothing
Smoothing reduces the roughness of the mesh [S2]. The implementation depends on the mesh topology [S1, unofficial].

**General Smoothing (Quadrilateral Meshes):**
For quadrilateral meshes, quality improvements are achieved using surface diffuse flow and tangent movement [S1, unofficial].
1.  **Surface Diffuse Flow**: Apply a discrete Laplace operator or similar smoothing kernel to vertex positions to reduce high-frequency noise [S1, unofficial]. This can be implemented efficiently in parallel [S1, unofficial].
2.  **Tangent Movement**: Adjust vertex positions along tangent vectors to preserve sharp features or improve mesh quality further [S1, unofficial].

**Mesh Smooth (Scalar Parameter):**
A scalar parameter `smoothmesh` controls the roughness reduction [S2].
*   **Definition**: Used when Mode is set to Mesh, Ocean Mesh, or Cap Mesh to reduce the roughness of the mesh [S2].
*   **Effect**: The larger the value, the slower the mesh builds, implying a more aggressive or iterative smoothing process [S2].

#### 2. Detail Tessellation
Detail tessellation approximates a smooth Catmull-Clark subdivision surface with bicubic patches using a tessellation shader and displacement maps [S1, unofficial].

1.  **Tessellation Shader**: The tessellation shader subdivides the input mesh patches [S1, unofficial].
2.  **Displacement Mapping**: Vertex positions are displaced based on a displacement map texture [S1, unofficial].
3.  **Tri-Planar Texture Mapping**: To avoid UV distortion, tri-planar texture mapping is used for both displacement maps and texture maps [S1, unofficial]. This projects textures onto the mesh along the X, Y, and Z axes and blends the results based on the surface normal [S1, unofficial].

#### 3. CloudPlane Tessellation for Soft Edges (Specific Variant)
For cloud layers, a specific tessellation technique is used to solve hard edges near the horizon [S3, unofficial].

1.  **Quad Division**: Divide a cloud layer quad into nine segments (a 3x3 grid of quads) [S3, unofficial].
2.  **Vertex Alpha Assignment**:
    *   Set the four outer vertices of the tessellated quad to `ALPHA = 0` [S3, unofficial].
    *   Set the four inner vertices (the center and the midpoints of the edges) to `ALPHA = 1` [S3, unofficial].
3.  **Rasterization Interpolation**: During rasterization, interpolate the intermediate pixels between outer (0) and inner (1) edges to create smooth alpha transitions [S3, unofficial].
4.  **Final Alpha Calculation**: Combine the interpolated vertex alpha with the alpha value of the applied 2D noise texture to determine the final alpha written to the frame buffer [S3, unofficial].

### Parameters
*   **Isosurface Level**: The threshold value for geometry generation. Cells below this value are ignored [S2]. For Phoenix liquids (range 0 to 1), a value of 0.5 is best for visualizing the surface between air and liquid [S2].
*   **Mesh Smooth (`smoothmesh`)**: A scalar value controlling roughness reduction. Larger values result in slower mesh building but reduced roughness [S2].
*   **Blending Equation**: `SRC_ALPHA` and `ONE_MINUS_SRC_ALPHA` [S3, unofficial].
*   **Texture Filtering**: `LINEARMIPMAPLINEAR` for smoothest antialiasing [S3, unofficial].
*   **Array Binding**: Color arrays bound `BIND PER VERTEX`; Normal arrays bound `BIND OVERALL` [S3, unofficial].

### Edge Cases and Pitfalls
*   **Precision**: The proper value for the Isosurface Level depends on the numerical range of the surface channel. Imported caches from Houdini may use positive and negative values, requiring adjustment [S2].
*   **Rendering Order**: Cloud layers must be added in lower-to-upper order to render correctly due to OpenGL transparency management limitations [S3, unofficial]. This is a limitation of the fixed graphics pipeline model and cannot be circumvented using only that model [S3, unofficial].
*   **Performance**: The larger the `smoothmesh` value, the slower the mesh builds [S2].

## Subtopics

### [Geometry Post-Processing](13056-geometry-post-processing.md)
Geometry Post-Processing applies smoothing, synthetic detail generation, and topological cleanup to block-like meshes extracted from volumetric data to improve visual quality and rendering performance. It differs from sibling methods like crack filling by encompassing a broader pipeline that includes cache-optimal triangle strip generation and recursive T-junction removal.

### [Crack Filling: Expanded Strip](23903-crack-filling-expanded-strip.md)
It eliminates visible seams at boundaries between mesh regions of differing voxel resolutions by intentionally expanding the crack and filling it with a greater number of triangles to maintain finite width and smooth normals.

### Mesh Smooth
Used when Mode is set to Mesh, Ocean Mesh, or Cap Mesh to reduce the roughness of the mesh. The larger the value, the slower the mesh builds [S2].

### CloudPlane Tessellation for Soft Edges
A technique to solve hard edges near the horizon by dividing a cloud layer quad into nine segments with specific alpha values at vertices [S3, unofficial].
*   **Step**: Set the four outer vertices of the tessellated quad to ALPHA equal to zero. Set the four inner vertices of the tessellated quad to ALPHA equal to one. During rasterization, interpolate the intermediate pixels between outer (0) and inner (1) edges to create smooth alpha transitions. Combine the interpolated vertex alpha with the alpha value of the applied 2D noise texture to determine the final alpha written to the frame buffer [S3, unofficial].
*   **Parameter**: Blending equation: SRC_ALPHA and ONE_MINUS_SRC_ALPHA. Texture filtering: LINEARMIPMAPLINEAR for smoothest antialiasing. Array binding: Color arrays bound BIND PER VERTEX; Normal arrays bound BIND OVERALL [S3, unofficial].
*   **Pitfall**: Cloud layers must be added in lower-to-upper order to render correctly due to OpenGL transparency management limitations [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Smoothing operations involving iterative Laplace operators or tangent movement can be computationally expensive, especially with higher smoothing values [S2]. Tessellation uses a tessellation shader for real-time capable detail generation [S1, unofficial].
*   **Memory Complexity**: Requires storage for the base mesh, displacement maps, and texture maps [S1, unofficial]. Tri-planar mapping does not require additional UV storage but may increase texture memory usage if multiple projections are used [S1, unofficial].
*   **Performance**: The method is designed for real-time capable approaches [S1, unofficial]. However, the smoothing step can slow down mesh building if high values are used [S2].
*   **Strengths**: Improves visual quality by reducing blockiness and adding fine detail [S1, unofficial]. Handles specific cases like cloud edges effectively [S3, unofficial].
*   **Limitations**: Dependent on the underlying mesh quality [S1, unofficial]. OpenGL transparency limitations require specific rendering orders for cloud layers [S3, unofficial].

## Background
The method originates from research on generating smooth high-quality isosurfaces for interactive modeling and visualization of complex terrains [S1, unofficial]. It builds on techniques such as surface diffuse flow for quadrilateral meshes [ZHK04] and real-time detail tessellation using Catmull-Clark subdivision approximation [LS08] [S1, unofficial]. Tri-planar texture mapping is also an established technique in this domain [Gei07, GT07] [S1, unofficial]. The specific cloud tessellation technique is described in the context of simulating clouds with procedural texture techniques using the GPU [S3, unofficial]. The Mesh Smooth parameter is part of the Phoenix for 3ds Max software [S2].

## Sources
[S1] Generating Smooth High-Quality Isosurfaces for Interactive Modeling and Visualization of Complex Terrains, https://doi.org/10.2312/pe/vmv/vmv12/079-086, fetched 2026-10-26 (unofficial)
[S2] FireSmoke Rendering - Phoenix for 3ds Max, https://documentation.chaos.com/space/PHX4MAX/124396558, fetched 2026-10-27
[S3] DTIC ADA427539: Simulating Clouds with Procedural Texture Techniques Using the GPU, https://archive.org/details/DTIC_ADA427539, fetched 2026-10-26 (unofficial)
