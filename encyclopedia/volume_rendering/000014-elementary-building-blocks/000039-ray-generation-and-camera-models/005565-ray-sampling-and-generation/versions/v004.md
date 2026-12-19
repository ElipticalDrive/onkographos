# Ray Sampling and Generation


## Overview
Ray Sampling and Generation is the family of methods responsible for constructing the initial set of rays (origins $\mathbf{o}$ and directions $\mathbf{d}$) that traverse a volume or scene for rendering [G]. It solves the problem of mapping discrete camera parameters, pixel coordinates, or light source geometries into continuous 3D geometric rays suitable for volume integration or intersection testing [G]. It sets itself apart from downstream integration methods (like [Ray Casting](6080-ray-casting.md) or [Ray Sample Generation](12271-ray-sample-generation.md)) by focusing exclusively on the geometric definition and sampling distribution of the rays themselves, rather than the accumulation of radiance or density along them [G].

## Shared principles
The shared principles of this family are the geometric definition of rays and the parallel execution model [G].

**Ray Definition**
Rays are defined by an origin $\mathbf{o}$ and a direction $\mathbf{d}$ [G]. The direction is typically normalized. The origin is often the camera eye position, but can vary based on the camera model [G].

**Parallel Execution**
Computations are mapped to parallel threads [G]. Each thread typically processes one or more pixels or samples [G]. Memory access patterns are optimized for coalescing [G]. Synchronization is used to manage data dependencies between threads [G].

## Subtopics

### [Uniform Sphere Sampling](1669-uniform-sphere-sampling.md)
Uniform Sphere Sampling generates a random direction vector uniformly distributed over the surface of a unit sphere. It solves the problem of isotropic ray generation, ensuring that every direction on the sphere has an equal probability density function (PDF) of $1/4\pi$. It sets itself apart from [Random Hemisphere Sampling](2034-random-hemisphere-sampling.md) by covering the full $4\pi$ steradians rather than restricting samples to a half-space, and from [Rejection Sampling for Uniform Sphere Sampling](3286-rejection-sampling-for-uniform-sphere-sampling.md) by using direct spherical coordinate conversion which avoids the computational overhead and variance of rejection loops [G].

### [Grid Ray Sampler](3930-grid-ray-sampler.md)
The Grid Ray Sampler generates a set of primary camera rays by sampling a 2D pixel grid, optionally applying a reparameterization function to enable differentiable rendering with respect to camera or scene parameters. It supports both uniform coverage of the full grid and random subsampling of pixels. It differs from its siblings, such as [Uniform Sphere Sampling](1669-uniform-sphere-sampling.md) or [Ray Casting](6080-ray-casting.md), by explicitly handling the mapping from discrete pixel coordinates to continuous ray origins and directions, including support for jittering and border sampling.

### [Ray Casting](6080-ray-casting.md)
Ray casting is a volume rendering technique that generates an image by casting primary viewing rays from the camera through each pixel into the 3D volume data and accumulating contributions along the ray path. Unlike full ray tracing, which recursively traces secondary rays for reflections, refractions, and shadows to achieve photorealism, ray casting considers only primary rays and aims to visualize internal structures and features of volumetric datasets. It is distinguished from rasterization by its scaling with the number of pixels and primitives to intersect, whereas rasterization scales with visible vertices.

### [Camera Ray Generation](7456-camera-ray-generation.md)
Camera Ray Generation computes the 3D world-space ray origin $\mathbf{o}$ and direction $\mathbf{d}$ for each pixel in a 2D image, mapping discrete screen coordinates to continuous geometric rays defined by a camera model. It solves the problem of converting raster indices into rays suitable for volume rendering, ensuring the rendered volume aligns with the rest of the scene by mimicking the OpenGL camera or using explicit intrinsic/extrinsic parameters. It differs from [Grid Ray Sampler](3930-grid-ray-sampler.md) by generating rays from camera parameters rather than sampling a grid directly, and from [Orthographic (Parallel) Camera Ray Generation](1319-orthographic-parallel-camera-ray-generation.md) by supporting perspective projection with diverging rays.

### [Ray Sample Generation](12271-ray-sample-generation.md)
Ray Sample Generation constructs `RaySamples` from a `RayBundle` and bin boundaries, projecting points along ray directions to create frustums for volume rendering. It discretizes the ray path into segments with associated geometric properties, unlike [Camera Ray Generation](7456-camera-ray-generation.md) which defines origins and directions [G].

### [RaySamples](20122-raysamples.md)
RaySamples is a data structure used in volume rendering and neural rendering pipelines to store geometric and radiometric attributes for a batch of ray samples. It serves as the primary container for intermediate results during ray marching, holding origins, directions, and predicted scene properties such as signed distance fields, density, or color for each sample point along the ray. Unlike sibling methods that focus on generation or specific sampling patterns, RaySamples focuses on the storage and manipulation of these samples, enabling efficient batched operations for integration and gradient computation.

### [Abstract Light Source Interface](21359-abstract-light-source-interface.md)
The Abstract Light Source Interface defines an abstract base class for light sources, requiring a bounding shape for backward ray tracing and methods for sampling rays and plotting. It distinguishes itself from sibling samplers like [Camera Ray Generation](7456-camera-ray-generation.md) by focusing on emission geometry rather than camera projection, requiring implementations to define how rays originate from a light volume [G].

### Interaction-Aware Language Embedding
- **Definition**: A method to efficiently store language features in lightweight planes by indexing them according to maximum probability sampling, adapting to interactive variable changes via bilinear interpolation [S1, unofficial].
- **Step**: For any sampling point $p$, project it onto $p_u = [x|\kappa(u)]$ [S1, unofficial]. Retrieve a local language feature group by index $d$ [S1, unofficial]. Perform bilinear interpolation using $\kappa_u$ to obtain a language embedding that adapts to interactive variable changes from surrounding clip features [S1, unofficial].
- **Formula**: Storage complexity is $O(C \times \alpha \times \text{dim})$, where $C$ is feature dimension, $\alpha$ is number of interactable objects, and $\text{dim}$ is CLIP feature dimension [S1, unofficial].
- **Parameter**: $\text{dim}$: dimension of CLIP feature [S1, unofficial].

### Training Ray Sampling
- **Step**: Foreground Object Rendering: Uniformly sample 5000 rays for object center alone, render on 320x180 canvas [S2]. Background Shadow Rendering: Render 160x90 resolution shadow map [S2]. Sample 50 rays for each scene pixel, aggregate 8-neighbors to obtain 450 rays total [S2]. Inference: Sample rays for each object pixel using per-pixel importance sampling. Sample 1024 rays for diffuse component and 256 rays for specular component [S2].
- **Pitfall**: Ray-mesh query function is a CPU implementation using trimesh, which is the efficiency bottleneck [S2].
- **Number**: Average rendering time for foreground objects: 0.2s [S2]. Average rendering time for background shadows: 2s [S2]. GPU memory consumption during training: 12G (including forward and backward pass) [S2].

### DepthSamples Data Structure
- **Layout**: DepthSamples inherits all fields from RaySamples and adds three torch::Tensor fields: xyz, depth, and ray_sdf. It reuses RaySamples' index, index_select, slice, cat, to, contiguous, and clone methods while applying the same numel() > 0 guards to the additional fields [S3, unofficial].

## Background
Ray sampling and generation are fundamental components of volumetric rendering pipelines [G]. Early methods focused on simple grid-based ray casting to visualize scalar fields [G]. With the advent of neural rendering and differentiable rendering, ray generation incorporates camera intrinsics, extrinsics, and differentiable sampling strategies to allow gradient backpropagation through the ray generation process [G].

## Sources
[S1] LiveScene: Language Embedding Interactive Radiance Fields for Physical Scene Rendering and Control, https://doi.org/10.48550/arXiv.2406.16038, fetched 2026-10-29 (unofficial)
[S2] Neural Light Field Estimation for Street Scenes with Differentiable Virtual Object Insertion, https://doi.org/10.1007/978-3-031-20086-1_22, fetched 2026-10-30
[S3] hku-mars/GS-SDF, https://github.com/hku-mars/GS-SDF, fetched 2026-10-27 (unofficial)
