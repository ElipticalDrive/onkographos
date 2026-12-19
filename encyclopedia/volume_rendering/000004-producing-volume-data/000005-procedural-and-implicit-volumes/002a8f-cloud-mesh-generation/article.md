# Cloud Mesh Generation
## Overview
Cloud Mesh Generation converts volumetric cloud data or procedural noise fields into explicit triangle meshes for rendering [S1, unofficial][S5]. It solves the problem of representing complex, organic cloud shapes as geometric primitives suitable for real-time rendering pipelines [S1, unofficial][S5]. The method adapts to different source data formats, ranging from voxel-based chunk processing to high-fidelity dataset generation for neural shading models [S1, unofficial][S5].
## How it works
### Inputs and Outputs
*   **Inputs:** World dimensions ($WORLD\_AREA$), chunk dimensions ($CHUNK\_SIZE$), cloud height parameter ($CLOUD\_HEIGHT$), and a 2D noise function $noise2(u, v)$ [S1, unofficial]. Volumetric cloud assets in OpenVDB format are also supported [S5].
*   **Outputs:** A triangle mesh representing the cloud volume, with vertex attributes including packed data [S1, unofficial][S5].

### Data Structures
1.  **Cloud Data Array:** A 1D array of size $WORLD\_AREA \times CHUNK\_SIZE$. Elements are binary (0 or 1) indicating cloud presence [S1, unofficial].
2.  **Visited Set:** A set or boolean array tracking processed voxel indices to prevent duplicate mesh generation [S1, unofficial].
3.  **Chunk Mesh Buffer:** Contains a vertex buffer object (VBO) format `'1u4'` (1 unsigned int, 4 floats, size 24 bytes) and attributes `('packed_data',)` [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_chunk_mesh(world_area, chunk_size, noise2):
    cloud_data = [0] * (world_area * chunk_size)
    visited = set()
    # Mark cloud presence
    for x in range(world_area):
        for z in range(chunk_size):
            idx = x * chunk_size + z
            if noise2(0.13 * x, 0.13 * z) < 0.2:
                continue
            cloud_data[idx] = 1
    # Build mesh
    vertices = []
    for z in range(chunk_size):
        for x in range(world_area):
            idx = x * chunk_size + z
            if cloud_data[idx] == 0 or idx in visited:
                continue
            x_count = 0
            while (x + x_count) < world_area and cloud_data[(x + x_count) * chunk_size + z] == 1 and ((x + x_count) * chunk_size + z) not in visited:
                x_count += 1
            z_count_list = []
            for dx in range(x_count):
                current_x = x + dx
                z_count = 0
                while (z + z_count) < chunk_size and cloud_data[current_x * chunk_size + (z + z_count)] == 1 and (current_x * chunk_size + (z + z_count)) not in visited:
                    z_count += 1
                z_count_list.append(z_count)
                for dz in range(z_count):
                    visited.add(current_x * chunk_size + (z + dz))
            # Sources do not specify exact vertex coordinate generation or buffer packing logic.
    return vertices
```

### Parameters
*   **CLOUD_HEIGHT:** Y-coordinate for cloud rendering [S1, unofficial].
*   **Noise Threshold:** 0.2 (if noise < 0.2, no cloud is generated) [S1, unofficial].
*   **Noise Frequency:** 0.13 applied to both x and z coordinates [S1, unofficial].
*   **Mesh Resolution:** High-resolution meshes contain ~5.1 million triangles; simplified versions contain 83,995 triangles [S5].
*   **Dataset Size:** 1,000 frames generated at 1024x1024 resolution with 32-bit floating-point precision OpenEXR images [S5].

### Edge Cases and Pitfalls
*   **Precision:** The noise function must produce consistent values between the marking phase and any subsequent rendering phases [S1, unofficial].
*   **Boundaries:** The dome radius must be strictly smaller than the SkyDome radius to avoid rendering conflicts [S4, unofficial].
*   **Illumination:** Sun elevations below $-5^\circ$ are avoided due to insufficient illumination for accurate shading [S5].
## Subtopics

### [Ellipsoid Fitting and Rotation for Cloud Meshes](13371-ellipsoid-fitting-and-rotation-for-cloud-meshes.md)
This method converts high-resolution 3D meshes (e.g., from Blender or Maya) into volumetric cloud geometry by replacing triangle faces with fitted ellipsoids. It solves the problem of rendering complex, organic shapes in real-time by decimating the input mesh and approximating its surface with smooth primitives. Unlike raw mesh rendering, this approach acts as a real-time filter that produces softer, cumuliform shapes suitable for smoke and cloud simulation. Choose when decimating organic meshes for real-time filtering.

### [Procedural Cloud Generation](22733-procedural-cloud-generation.md)
Procedural Cloud Generation is a method for synthesizing volumetric cloud assets using a hierarchical structure of "cloud chunks" composed of Gaussian and Gabor kernels. It solves the problem of generating realistic, multi-scale cloud formations (cores, splittings, wispy effects) without relying on regression-based training or manual sculpting. It differs from [Ellipsoid Fitting and Rotation for Cloud Meshes](13371-ellipsoid-fitting-and-rotation-for-cloud-meshes.md) by explicitly modeling microstructure and wind-induced wisps via orientation-selective Gabor kernels on chunk surfaces, rather than fitting static geometric primitives. Choose when generating multi-scale formations procedurally.

### Mesh Inflation
A technique to 'inflate' a mesh from a point cloud by applying a scalar to the inside/outside values [S2, unofficial].

### Neural Volumetric Mesh Generator (NVMG)
A pipeline for generating high-quality artifact-free volumetric and surface meshes from random noise or a reference image without postprocessing [S3, unofficial]. It uses a two-level hybrid approach: a diffusion model for global shape synthesis on voxels, and a neural network plus optimization for mesh deformation and quality control [S3, unofficial]. The pipeline consists of three modules: (1) Voxel generation with diffusion models to get an initial synthesis result; (2) Voxel division to convert the voxel representation into a tetrahedral mesh template; (3) Physically correct mesh deformation using a voxel-conditional neural closest point predictor and regularized projection to add details and ensure quality [S3, unofficial]. Choose when generating high-quality meshes from noise without postprocessing.

### CloudDome Geometry Construction
A hemispherical cloud surface constructed from triangle strips with varying density to smooth alpha transitions at the horizon [S4, unofficial]. Set strip altitude increments and corresponding vertex alpha values: 0° (alpha 0), 4° (alpha 0.3), 5° (alpha 0.7), and 5° (alpha 1.0) [S4, unofficial]. Number of levels: 7. Number of segments: 20. Color binding: BIND_PER_VERTEX [S4, unofficial]. Dome radius must be smaller than the SkyDome radius to avoid rendering conflicts [S4, unofficial]. Choose for horizon alpha transitions.

### Cloud Dataset Generation Pipeline
Convert volumetric cloud assets (OpenVDB format) to mesh representation using Blender’s Volume to Mesh modifier [S5]. Render using three separate scenes: Front (volumetric cloud with Nishita Sky Texture, outputs color and surface position), Back (surface position from opposite viewpoint to compute thickness), and Visibility (direct light visibility using directional Sun, outputs Light Diffuse Direct pass) [S5]. Compute thickness by mirroring positions captured by the back camera and computing the difference with corresponding front-facing positions [S5]. Randomize camera orientation (uniformly on a sphere) and lighting (sun elevation [-5, 90] degrees, azimuth [0, 360] degrees) for each frame [S5]. Filter dataset by removing fully transparent pixels [S5]. Mesh resolution: High-resolution mesh contains ~5.1 million triangles; simplified version has 83,995 triangles [S5]. Dataset size: 1,000 frames generated at 1024x1024 resolution with 32-bit floating-point precision OpenEXR images [S5]. Choose for training neural shading models.

## Operating characteristics
*   **Time Complexity:** Linear in the number of voxels or chunks for mesh building [S1, unofficial]. For dataset generation, it requires multiple render passes per frame [S5].
*   **Memory Complexity:** Proportional to the number of triangles in the output mesh; high-resolution meshes can contain ~5.1 million triangles [S5].
*   **Performance:** Real-time rendering is achieved via voxel-based chunk processing and optimized buffer packing [S1, unofficial].
*   **Strengths:** Enables efficient real-time filtering and dataset generation for neural shading models [S1, unofficial][S5].
*   **Limitations:** Dome radius constraints must be respected to avoid rendering conflicts [S4, unofficial]. Elevations below $-5^\circ$ are avoided due to insufficient illumination [S5].
## Background
Cloud Mesh Generation is a technique used in procedural and implicit volumes to convert volumetric data into explicit meshes for rendering [S1, unofficial][S5]. It is used in various applications, including real-time cloud simulation and dataset generation for neural shading models [S1, unofficial][S5].
## Sources
[S1] StanislavPetrovV/Minecraft, https://github.com/StanislavPetrovV/Minecraft, fetched 2026-10-26 (unofficial)
[S2] d3x0r/MarchingTetrahedra, https://github.com/d3x0r/MarchingTetrahedra, fetched 2026-10-27 (unofficial)
[S3] Neural Volumetric Mesh Generator, https://arxiv.org/abs/2210.03158v1, fetched 2026-10-27 (unofficial)
[S4] DTIC ADA427539: Simulating Clouds with Procedural Texturing Techniques Using the GPU, https://archive.org/details/DTIC_ADA427539, fetched 2026-10-26 (unofficial)
[S5] Environmental Volumetric Neural Shading of Clouds for Real-Time Rendering, https://doi.org/10.1145/3820020, fetched 2026-10-28
