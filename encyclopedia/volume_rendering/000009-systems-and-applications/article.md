# Systems and applications


## Overview
This family encompasses the software architectures, hardware accelerators, and display technologies that map abstract volumetric data $I(x,y,z)$ to perceptible outputs [G]. It solves the problem of computational and physical constraints that prevent standard mathematical volume rendering algorithms from being interactive or physically visible [G]. Unlike [Image-order rendering](16-image-order-rendering.md) and [Object-order rendering](22-object-order-rendering.md), which define the mathematical traversal of the volume, systems and applications focus on the distribution of work across parallel hardware, the management of spatial data structures, and the physical generation of light fields [G].

## Shared principles
The articles in this family share the goal of mapping abstract volumetric data $I(x,y,z)$ to a perceptible output through specific system constraints [G]. Common mechanisms include:
1. **Hardware Acceleration Mapping**: Offloading computationally intensive tasks (ray casting, splatting, sorting) to parallel execution units (GPUs, multi-core CPUs) to achieve real-time or near-real-time performance [G].
2. **Data Structure Optimization**: Storing volumetric data in formats optimized for the target hardware, such as 3D/4D textures for coalesced memory access on GPUs or sparse structures (e.g., OpenVDB) for memory efficiency [G].
3. **Depth Management**: Handling the ordering of contributions for alpha-blended rendering, often requiring GPU-based sorting algorithms (radix sort, linked lists) to ensure correct compositing [G].
4. **Physical-to-Digital Mapping**: In the case of volumetric displays, transforming 3D voxel coordinates into 2D control signals (pixel buffers, SLM patterns) synchronized with mechanical or optical processes to create a physical 3D light field [G].

## Subtopics

### [Voxel engines and games](47-voxel-engines-and-games.md)
This family encompasses hardware architectures and software systems designed to manipulate, store, and render volumetric data directly as voxels, rather than converting them to polygons or ray-marching implicit surfaces [G]. They solve the problem of real-time interaction with 3D spatial data by offloading volume-specific operations (clipping, compositing, voxelization) from the main CPU to dedicated processors or optimized pipelines [G]. Unlike [Film and production rendering](48-film-and-production-rendering.md) which prioritizes offline quality, or [Scientific and medical visualization](49-scientific-and-medical-visualization.md) which prioritizes analytical accuracy, voxel engines prioritize direct spatial manipulation of 3D primitives and hardware-accelerated room management [G].

### [Film and production rendering](48-film-and-production-rendering.md)
Not given in the sources.

### [Scientific and medical visualization](49-scientific-and-medical-visualization.md)
Not given in the sources.

### [GPU, web and parallel renderers](50-gpu-web-and-parallel-renderers.md)
This family encompasses rendering architectures that map volumetric data to perceptible outputs by leveraging parallel hardware (GPUs, multi-core CPUs) or distributed networks to overcome the computational limits of sequential processing [G]. It differs from its siblings by focusing on the system-level distribution of work—whether across GPU queues, CPU threads, network nodes, or web clients—rather than the specific mathematical volume rendering algorithm used within those units [G].

### [Volumetric displays and holography](51-volumetric-displays-and-holography.md)
Volumetric displays and holography generate three-dimensional images that occupy physical space, allowing viewers to perceive depth and volume without stereoscopic glasses or head-mounted displays [G]. Unlike standard ray casting which maps data to a 2D pixel buffer, these systems map abstract volumetric data $I(x,y,z)$ to a perceptible output through specific system constraints, such as mechanical motion, optical interference, or physical emission [G]. They are distinguished from sibling methods like [Voxel engines and games](47-voxel-engines-and-games.md) and [Scientific and medical visualization](49-scientific-and-medical-visualization.md) by their reliance on physical light fields or scattering media to create true 3D geometry visible from multiple angles, rather than simulating depth on a planar surface [G].

## Background
The development of systems and applications in volume rendering is driven by the exponential growth of volumetric data acquisition and the need for real-time or physically accurate visualization [G]. Early systems relied on CPU-based ray casting, which was limited by the sequential nature of the algorithm [G]. The advent of GPU computing enabled the parallelization of volume rendering, leading to the development of GPU-based renderers and voxel engines [G]. Concurrently, the need for efficient storage and manipulation of large sparse datasets led to the creation of data structures like OpenVDB, which are now standard in film and scientific visualization [G]. The field of volumetric displays and holography represents a distinct branch, focusing on the physical generation of 3D light fields rather than their simulation on 2D screens [G].

## Sources
