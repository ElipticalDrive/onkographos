# Geometry Shader Processing


## Overview
Geometry Shader Processing is a family of rendering techniques that generate geometric primitives dynamically within the geometry shader stage, bypassing CPU-side mesh construction [G]. It solves the problem of rendering voxel-based volumes, particle systems, or vector fields with minimal CPU overhead by expanding sparse data into visible geometry on the fly [G]. Unlike [Voxels rasterized as geometry](27-voxels-rasterized-as-geometry.md) which relies on pre-generated vertex buffers or instancing, this family computes vertex positions and topology per primitive, enabling adaptive culling and specialized effects like velocity visualization or triangle slicing [G].

## Shared principles
The family shares the fundamental mechanism of converting scalar field data into geometric primitives that are submitted to the graphics pipeline [G].

## Subtopics

### [Geometry Shader Cube Expansion](1074-geometry-shader-cube-expansion.md)
Converts mesh surfaces or pre-computed voxel data into geometric primitives by expanding input points into full cube shells within the geometry shader. It generates up to 6 quads per voxel point, balancing memory efficiency and render speed compared to face-level decomposition methods. Choose when rendering shell-voxelized meshes or volumes with minimal CPU geometry preparation.

### [Velocity Visualization via Geometry Shader Extrusion](1581-velocity-visualization-via-geometry-shader-extrusion.md)
Visualizes grid velocity vectors by rendering short line segments where length and direction reflect sampled velocity. It uses explicit line primitives for directional clarity. Choose for flow field or vector field visualization.

### [Geometry Shader Triangle Slicing (Z-Pass)](1681-geometry-shader-triangle-slicing-z-pass.md)
A single-pass GPU method for multi-channel surface voxelization that explicitly clips input triangles against volume slice boundaries within the geometry shader. It avoids fragment rejection overhead, making it suitable for bandwidth-limited architectures or heavy pixel shader loads.

### [Geometry Shader (Quads)](4369-geometry-shader-quads.md)
Extends voxel rendering by decomposing voxels into individual faces, where each input point represents a single quad. It outputs only 4 vertices per primitive, reducing buffer space and improving GPU compatibility at the cost of requiring one input point per face.

### [GPU Particle Rendering via Geometry Shader](4444-gpu-particle-rendering-via-geometry-shader.md)
Generates 2D sprite quads from point primitives, allowing efficient particle rendering without CPU-side mesh generation. It expands single points into screen-aligned quads in a single draw call, enabling distance-based culling.

### [Recursive Geometry Shader Beam Generation](8395-recursive-geometry-shader-beam-generation.md)
Generates base caustic triangles and performs adaptive subdivision using a geometry shader executed recursively via stream-out feedback. It dynamically subdivides beams based on visual importance rather than emitting photons or using static beam tracing.

### [Geometry Shader Voxel Rendering](12653-geometry-shader-voxel-rendering.md)
Each input vertex represents a voxel, and the geometry shader spawns individual cubic geometry. It processes sparse voxel data where vertices explicitly denote occupied cells, generating immediate-mode geometry suitable for limited view distances.

### Flat Shading via Geometry Shader
- **Step**: The geometry shader receives a triangle `IN[3]` [S1, unofficial]. It computes edge vectors `vecA = IN[1].vertex - IN[0].vertex` and `vecB = IN[2].vertex - IN[0].vertex`, then calculates the face normal: `normal = cross(vecA, vecB); normal = normalize(mul(normal, (float3x3) unity_WorldToObject));` [S1, unofficial]. Diffuse lighting is computed against the directional light: `float3 lightDir = normalize(_WorldSpaceLightPos0.xyz); o.light = max(0., dot(normal, lightDir));` [S1, unofficial]. Barycentric UV is averaged for texture sampling: `o.uv = (IN[0].uv + IN[1].uv + IN[2].uv) / 3;` [S1, unofficial]. The geometry shader emits three identical vertices to `TriangleStream`, each carrying the same position, averaged UV, and computed lighting value [S1, unofficial]. This ensures the entire face uses a single normal and lighting calculation [S1, unofficial]. The fragment shader samples the albedo texture and applies lighting: `float4 col = tex2D(_MainTex, i.uv); col.rgb *= i.light * _Color; return col;` [S1, unofficial].
- **Parameter**: `_Color`: Fragment color multiplier (default 1,1,1,1) [S1, unofficial]. `_MainTex`: Albedo texture sampler [S1, unofficial].
- **Layout**: Vertex-to-geometry struct `v2g`: `pos: SV_POSITION`, `uv: TEXCOORD0`, `vertex: TEXCOORD1` [S1, unofficial]. Geometry-to-fragment struct `g2f`: `pos: SV_POSITION`, `uv: TEXCOORD0`, `light: TEXCOORD1` [S1, unofficial].

### Geometry Shader (Quads) — Silhouette/Crest Fins
- **Definition**: A method introducing geometry to represent silhouette and crease edges at the primitive shader stage, processing single polygons at a time to efficiently determine front and back facing polygons [S2].
- **Step**: Use primitive assembly shaders to introduce uniform-width quadrilaterals independent of depth at the feature edge [S2]. Orient the quadrilaterals towards the camera [S2]. Colour all quads in black [S2].
- **Pitfall**: Missing end cap artefacts are found when rendering wide silhouettes on surfaces with low tessellation and high curvature [S2].
- **Usage**: Used by Lengyel et al. [LPFH01] under the term 'fins' in rendering fur outlines of objects [S2].

## Background
The use of geometry shaders for primitive generation emerged to offload CPU-side mesh processing to the GPU [G]. Early implementations demonstrated flat shading by computing per-face normals and diffuse lighting within the geometry shader, emitting identical vertices to ensure uniform lighting across a face [S1, unofficial]. Subsequent developments introduced silhouette and crease edge detection at the primitive assembly stage using uniform-width quadrilaterals oriented toward the camera [S2]. This approach was later adapted for fur outlines under the term 'fins' [S2]. Additional hardware implementations packed adjacent face normals into vertex attributes or stored adjacent triangle vertices to reduce buffer overhead and improve end-cap rendering [S2].

## Sources
[S1] Javier-Garzo/Marching-cubes-on-Unity-3D, https://github.com/Javier-Garzo/Marching-cubes-on-Unity-3D, fetched 2026-10-26 (unofficial)
[S2] State of the Art Non-Photorealistic Rendering (NPR) Techniques, https://doi.org/10.2312/localchapterevents/tpcg/tpcg06/089-098, fetched 2026-10-26
