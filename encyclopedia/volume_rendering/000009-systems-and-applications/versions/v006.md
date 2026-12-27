# Systems and applications
## Overview
This family encompasses the architectural systems, hardware platforms, and end-user applications that consume volumetric data to produce perceptible outputs [G]. It addresses the problem of bridging the gap between abstract 3D scalar/vector fields and interactive or static visual representations by managing the specific constraints of rendering pipelines, physical displays, and production workflows [G]. It is distinguished from sibling articles on data representation and rendering algorithms by focusing on the system-level integration, hardware acceleration, and domain-specific requirements (e.g., real-time game engines vs. offline film production) rather than the mathematical primitives of light transport or surface extraction [G].

## Shared principles
The articles in this family share the goal of mapping abstract volumetric data $I(x,y,z)$ to a perceptible output through specific system constraints [G]. Common mechanisms include:
1. **Hardware Acceleration Mapping**: Offloading computationally intensive tasks (ray casting, splatting, sorting) to parallel execution units (GPUs, multi-core CPUs) to achieve real-time or near-real-time performance [G].
2. **Data Structure Optimization**: Storing volumetric data in formats optimized for the target hardware, such as 3D/4D textures for coalesced memory access on GPUs or sparse structures (e.g., OpenVDB) for memory efficiency [G].
3. **Depth Management**: Handling the ordering of contributions for alpha-blended rendering, often requiring GPU-based sorting algorithms (radix sort, linked lists) to ensure correct compositing [G].
4. **Physical-to-Digital Mapping**: In the case of volumetric displays, transforming 3D voxel coordinates into 2D control signals (pixel buffers, SLM patterns) synchronized with mechanical or optical processes to create a physical 3D light field [G].

## Subtopics

### [Voxel engines and games](47-voxel-engines-and-games.md)
This family encompasses hardware architectures and software systems designed to manipulate, store, and render volumetric data directly as voxels, rather than converting them to polygons or ray-marching implicit surfaces [G]. They solve the problem of real-time interaction with 3D spatial data by offloading volume-specific operations (clipping, compositing, voxelization) from the main CPU to dedicated processors or optimized pipelines [G]. Unlike [Film and production rendering](48-film-and-production-rendering.md) which prioritizes offline quality, or [Scientific and medical visualization](49-scientific-and-medical-visualization.md) which prioritizes analytical accuracy, voxel engines prioritize direct spatial manipulation of 3D primitives and hardware-accelerated room management.

### [Film and production rendering](48-film-and-production-rendering.md)
VDB pipelines, cloud and fire rendering

### [Scientific and medical visualization](49-scientific-and-medical-visualization.md)

### [GPU, web and parallel renderers](50-gpu-web-and-parallel-renderers.md)
This family encompasses rendering architectures that map volumetric data to perceptible outputs by leveraging parallel hardware (GPUs, multi-core CPUs, clusters) or web-based client-side execution [G]. It is distinguished from [Voxel engines and games](47-voxel-engines-and-games.md) by its focus on general-purpose parallel execution models rather than game-engine-specific optimizations, and from [Film and production rendering](48-film-and-production-rendering.md) by its emphasis on real-time or near-real-time interactivity over offline quality [G].

### [Volumetric displays and holography](51-volumetric-displays-and-holography.md)
Volumetric displays and holography generate three-dimensional images that occupy physical space, allowing viewers to perceive depth and volume without stereoscopic glasses or head-mounted displays. Unlike standard ray casting which maps data to a 2D pixel buffer, these systems map abstract volumetric data $I(x,y,z)$ to a perceptible output through specific system constraints, such as mechanical motion, optical interference, or physical emission [G]. They are distinguished from sibling methods like [Voxel engines and games](47-voxel-engines-and-games.md) and [Scientific and medical visualization](49-scientific-and-medical-visualization.md) by their reliance on physical light fields or scattering media to create true 3D geometry visible from multiple angles, rather than simulating depth on a planar surface.

## Background
The evolution of volumetric systems has been driven by the increasing computational power required to process 3D data in real-time [G]. Early systems relied on CPU-based ray casting, which was limited by the sequential nature of processing [G]. The advent of GPU computing enabled parallel execution of volume rendering tasks, leading to the development of specialized hardware and software architectures [G]. The distinction between real-time applications (games, interactive visualization) and offline applications (film, scientific analysis) has led to divergent system designs, with the former prioritizing latency and the latter prioritizing quality and accuracy [G].

## Sources
