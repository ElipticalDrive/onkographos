# Elementary building blocks
## Overview
This family encompasses the fundamental geometric, algorithmic, and hardware-level primitives required to construct any volume rendering or ray-tracing pipeline [G]. It solves the problem of defining the initial state (rays) and the execution environment (parallelism) before any specific rendering technique (such as ray casting or surface extraction) is applied [G]. It is distinguished from its siblings by focusing exclusively on the lowest-level abstractions: the mathematical definition of rays, the hardware mapping of computations, and the geometric intersection tests, rather than the integration of light transport or the visualization of data [G].

## Shared principles
The shared principles of this family are the geometric definition of rays and the parallel execution model [G].

**Ray Definition**
Rays are defined by an origin $\mathbf{o}$ and a direction $\mathbf{d}$ [G]. The direction is typically normalized. The origin is often the camera eye position, but can vary based on the camera model [G].

**Parallel Execution**
Computations are mapped to parallel threads [G]. Each thread typically processes one or more pixels or samples [G]. Memory access patterns are optimized for coalescing [G]. Synchronization is used to manage data dependencies between threads [G].

## Subtopics

### [Ray-primitive intersection](769-ray-primitive-intersection.md)
Ray-primitive intersection determines the geometric relationship between a parametric ray and scene primitives, returning intersection parameters (distance $t$, barycentric coordinates, normals) or boolean hit status. It solves the fundamental problem of mapping 2D screen samples to 3D scene geometry, enabling shading, compositing, and visibility tests. It is distinguished from [Intersection using Rasterization](8072-intersection-using-rasterization.md) by performing explicit analytic or numerical geometric tests rather than leveraging GPU rasterization hardware, and from [Implicit Surface and SDF Intersection](2795-implicit-surface-and-sdf-intersection.md) by typically relying on closed-form algebraic solutions for analytic primitives rather than iterative root-finding for implicit fields [G].

### [Ray generation and camera models](770-ray-generation-and-camera-models.md)
Ray generation and camera models define the geometric mapping from discrete pixel coordinates or light source positions to continuous 3D rays (origin $\mathbf{o}$ and direction $\mathbf{d}$) that traverse a volume or scene [G]. This family solves the problem of translating camera parameters (intrinsics, extrinsics, projection type) into a set of rays suitable for volume integration or intersection testing [G]. It sets itself apart from downstream integration methods (like [Ray Casting](6080-ray-casting.md)) by focusing exclusively on the geometric definition and sampling distribution of the rays themselves, rather than the accumulation of radiance or density along them [G].

### [Parallel and GPU primitives](771-parallel-and-gpu-primitives.md)
This family provides the foundational parallel execution model and memory hierarchy for mapping volume rendering tasks to modern GPUs and distributed systems [G]. It is distinguished from algorithm-specific siblings by its focus on hardware constraints, thread mapping, and low-level synchronization primitives required for efficient parallel processing [G].

## Background
The concepts of ray definition and parallel execution are foundational to computer graphics, originating with the introduction of ray tracing in the 1980s [G]. The shift to GPU-based parallel execution became standard in the 2000s with the advent of programmable shaders and later compute shaders [G]. These primitives are used in all modern real-time and offline rendering engines [G].

## Sources
