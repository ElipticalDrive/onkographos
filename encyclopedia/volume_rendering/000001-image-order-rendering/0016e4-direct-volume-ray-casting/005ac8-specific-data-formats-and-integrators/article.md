# Specific Data Formats and Integrators


## Overview
This family categorizes direct volume ray casting methods by their underlying data representation (3D textures, fixed-point integers, or sparse neural grids) and the specific integrator implementations optimized for those formats [G]. It differs from generic ray casting descriptions by focusing on the hardware and memory layout constraints: [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md) leverages GPU texture units, [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md) optimizes for integer arithmetic throughput, and [NeRF/CuVol/NVol/SVox1](23842-nerf-cuvol-nvol-svox1.md) utilizes learnable sparse structures for neural rendering [G].

## Shared principles
All methods in this family adhere to the core mechanism defined in [Direct volume ray casting](19-direct-volume-ray-casting.md), specifically the ray definition, sampling, classification, and compositing steps [G]. The primary distinction lies in how the volume data $V(\mathbf{p})$ is accessed and how the integration loop is structured [G]. Data is either fetched via hardware texture sampling (`sampler3D`), computed via integer arithmetic on pre-scaled coordinates, or queried from a sparse hierarchical grid structure [G]. The integration loop iterates along the ray, updating position, fetching data, and accumulating color/opacity [G]. The loop termination condition (e.g., opacity threshold) and step size calculation vary by implementation to optimize for the specific data format [G].

## Subtopics

### [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md)
This method renders volumetric data by storing the voxel space in a GPU 3D texture (`sampler3D`) and performing raycasting directly in the fragment shader [G]. It replaces 2D texture atlases with a single 3D volume texture, enabling larger XYZ volumes and sharing the in-memory representation with path-tracing and isosurface modes [G]. Unlike meshing methods that require building and uploading geometry, this approach avoids the overhead of many draw calls and VBO management by rendering a single screen-covering quad [G]. It builds on the core mechanism of [Direct volume ray casting](19-direct-volume-ray-casting.md) and differs from [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md) and [NeRF/CuVol/NVol/SVox1](23842-nerf-cuvol-nvol-svox1.md) by relying on hardware 3D texture sampling rather than fixed-point arithmetic or neural/voxel hybrid representations [G]. Choose this method when hardware-accelerated 3D texture sampling is available (WebGL2+) and a unified memory layout for multiple rendering modes is desired [G].

### [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md)
Fixed-Point Volume Ray Casting is a direct volume rendering technique that replaces floating-point arithmetic with integer-based fixed-point arithmetic within the innermost rendering loop to improve computational efficiency [G]. It is implemented in the Visualization Toolkit (VTK) via the `vtkFixedPointVolumeRayCastMapper` class [G]. The method optimizes for integer throughput by precomputing scaling factors and using bit shifts for coordinate conversion, which avoids time-consuming floating-point operations and intercepts decimal parts [G]. This approach is particularly useful on hardware where floating-point performance is limited, such as older ARM CPUs or embedded systems [G]. It builds on the core mechanism of [Direct volume ray casting](19-direct-volume-ray-casting.md) by using the `vtkVolumeRayCastCompositeFunction` class to implement the front-to-back synthetic algorithm [G]. Choose this method for embedded systems or legacy hardware with poor floating-point performance [G].

### [NeRF/CuVol/NVol/SVox1](23842-nerf-cuvol-nvol-svox1.md)
This family implements neural volume rendering using sparse, hierarchical grid structures (specifically SVox2) to represent density and color fields, enabling efficient training and inference for novel view synthesis [G]. It distinguishes itself from sibling methods like [Raymarching with 3D Volume Texture](10839-raymarching-with-3d-volume-texture.md) by utilizing learnable sparse voxel grids with spherical harmonic basis functions for color, rather than fixed 3D textures, and from [Fixed-Point Volume Ray Casting](12056-fixed-point-volume-ray-casting.md) by relying on GPU-accelerated fused kernels for both forward and backward passes during gradient-based optimization [G]. Choose this method for neural rendering tasks requiring differentiable volume representation and novel view synthesis [G].

### CPU Volume Transport (Multi-Ray)
#### definition
- Solves transport for multiple rays in parallel on CPU by iterating over rays and calling the single-ray solver for each [G].
#### step
- Loop ray from 0 to num_rays - 1. Calculate offset = ray * num_samples. Call solve_one_ray with sigma + offset, source + offset, num_samples, ds, and initial_intensity[ray]. Store result in output[ray] [G].
#### layout
- Input arrays sigma, source, initial_intensity are row-major [ray][sample]. Output array output is [ray] [G].

### Uniform Grid Resampling for AMR
#### definition
- Resamples an AMR hierarchy onto a uniform grid at the finest resolution for parallel rendering [S2, unofficial].
#### step
- Evenly subdivide the resulting grid [S2, unofficial].
- Render each part in parallel on a separate processor [S2, unofficial].
- Combine partial images using binary-swap composition [S2, unofficial].

## Background
The use of 3D textures for volume rendering became standard with the advent of hardware-accelerated 3D texture sampling in GPUs, allowing for efficient ray marching without explicit geometry [G]. Fixed-point volume ray casting was developed to address performance limitations on hardware with weak floating-point units, notably in medical imaging applications where VTK is widely used [G]. Neural volume rendering methods like SVox2 represent a recent development, leveraging sparse grids and spherical harmonics to combine the benefits of neural networks with efficient spatial indexing [G]. AMR resampling techniques, such as those described by Ma, provide a way to parallelize volume rendering of adaptive mesh refinement data by converting it to a uniform grid [S2, unofficial].

## Sources
[S1] wyh1309/hpc_foundational_demos, https://github.com/wyh1309/hpc_foundational_demos, fetched 2026-10-26 (unofficial)
[S2] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
