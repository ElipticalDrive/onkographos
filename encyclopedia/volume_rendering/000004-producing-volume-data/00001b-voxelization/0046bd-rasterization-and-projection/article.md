# Rasterization and Projection
## Overview
This family covers methods that map continuous 3D geometry or volumetric data onto discrete representations (voxel grids or 2D projection planes) using rasterization principles or geometric projection. It solves the problem of converting vector or analytic inputs into grid-based formats suitable for volume rendering, tomographic simulation, or neural rendering initialization [G]. It differs from [Voxel Carving](1213-voxel-carving.md) by typically using direct geometric intersection or shader-based coverage rather than multi-view silhouette intersection, and from [Implicit Surface Voxelization](2379-implicit-surface-voxelization.md) by operating on explicit polygonal meshes or discrete samples rather than evaluating implicit fields [G].
## Shared principles
All methods in this family map a conceptual or physical source into a discrete or analytic volumetric representation suitable for rendering [G]. The core mechanism involves three steps [G]:
1. **Domain Definition**: Establishing a spatial domain, typically a 3D grid with resolution $(N_x, N_y, N_z)$ and bounding box, or an infinite analytic space [G].
2. **Value Assignment**: Determining the value (density, distance, color) for each point in the domain based on the source method (geometric intersection, function evaluation, or physical state) [G].
3. **Storage/Access**: Either storing the result in a discrete array (voxelization, simulation) or providing an interface to compute it on-the-fly (procedural) [G].
## Subtopics

### [Rasterization and GPU Shaders](11755-rasterization-and-gpu-shaders.md)
A family of techniques that converts continuous 3D geometry into discrete volumetric data (voxels) by leveraging the GPU's fixed-function rasterization pipeline and programmable shaders [G]. It solves the problem of efficiently generating voxel grids from triangle meshes or other geometric primitives for real-time applications [G]. It differs from [Multi-Plane Projection Voxelization and Aggregation](12100-multi-plane-projection-voxelization-and-aggregation.md) by typically using a single pass or fewer passes with direct shader-based grid mapping, and from [Simplicial Covering Voxelization](14628-simplicial-covering-voxelization.md) by relying on standard rasterization coverage or explicit shader logic rather than explicit simplicial decomposition [G].

### [Multi-Plane Projection Voxelization and Aggregation](12100-multi-plane-projection-voxelization-and-aggregation.md)
Multi-Plane Projection (MPP) Voxelization and Aggregation is a pre-processing method that converts multi-view RGB-D images into a 3D volume representation by projecting point clouds onto a fixed set of parallel planes and aggregating them with distance-based weights. It is distinguished from sibling methods by its explicit discretization of space into a configurable number of planes and its two-stage weighting scheme (horizontal and vertical distance) to handle depth uncertainty during neural rendering initialization.

### [Simplicial Covering Voxelization](14628-simplicial-covering-voxelization.md)
Simplicial Covering Voxelization is a method to rasterize and voxelize 3D solids by decomposing their surface into tetrahedra connected to an origin, then using a presence buffer (P-buffer) to toggle voxel states. Unlike boundary-only methods such as [Voxel Carving](1213-voxel-carving.md) or [Sramek's method](1213-voxel-carving.md), this approach produces a complete solid voxelization in a single pass by exploiting the parity of tetrahedron coverage. It differs from [Implicit Surface Voxelization](2379-implicit-surface-voxelization.md) by operating directly on polygonal meshes without requiring implicit field evaluation.

### [Feature Volume Rendering](17562-feature-volume-rendering.md)
Feature Volume Rendering projects a 3D voxel grid containing high-level semantic or structural feature vectors onto a 2D feature map using volumetric integration, rather than directly rendering RGB colors. It solves the problem of decoupling scene representation from appearance, allowing a downstream 2D convolutional neural network (CNN) to decode the final image. It differs from standard NeRF by outputting a feature map instead of an RGB image, relying on an explicit voxel grid for feature storage rather than implicit MLPs.

### [Forward Projection](18234-forward-projection.md)
Forward projection maps 3D volumetric data (voxels) onto a 2D detector plane to simulate or compute synthetic X-ray projections (sinograms). It solves the problem of generating 2D views from a 3D volume for tomographic reconstruction, simulation, or differentiable rendering. It sets itself apart from sibling methods by explicitly computing the geometric mapping from 3D coordinates to 2D detector pixels, supporting both parallel and cone-beam geometries with arbitrary detector orientations. Unlike [Multi-Plane Projection Voxelization and Aggregation](12100-multi-plane-projection-voxelization-and-aggregation.md) which aggregates slices, or [Scanline Projection (Nearest Neighbor)](19549-scanline-projection-nearest-neighbor.md) which uses nearest-neighbor binning, forward projection typically calculates precise ray-voxel intersections or Fourier-space sampling.

### [Scanline Projection (Nearest Neighbor)](19549-scanline-projection-nearest-neighbor.md)
Scanline Projection (Nearest Neighbor) renders a 2D projection slice of a 3D voxel grid by sampling voxel values along scanlines defined by a 3D affine transformation. It processes one depth slice at a time using nearest-neighbor interpolation along the scanline direction [G].

### [Cylindrical Projection for Volumetric Approximation](22715-cylindrical-projection-for-volumetric-approximation.md)
Cylindrical Projection for Volumetric Approximation is a two-step technique for representing large volumetric medical datasets (such as CT images) in a compact form suitable for real-time rendering. It solves the problem of efficiently visualizing internal structures like vasculature by projecting volume samples onto a cylindrical surface centered on a region of interest, which is then texture-mapped onto a 3D cylinder for real-time display with parallax effects. Unlike direct ray casting which requires re-casting for different viewpoints, this method constructs a static cylindrical body map that can be viewed from different points of view without re-casting. It differs from simple orthographic projection onto a rectangle by accounting for the final direction of view, which is necessary because anatomical landmarks are both in front of and behind the vasculature and the camera moves via rotation and translation along the body's longitudinal axis.

### Nearest Neighbor Splatting
#### definition
- [S1, unofficial] A splatting method where a value at a continuous position is written to the single nearest voxel by rounding coordinates to integers.
#### code
- [S1, unofficial] Implementation using continuousToDiscrete:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def write_point(vs_p, value, buffer):
    i = int(round(vs_p[0]))
    j = int(round(vs_p[1]))
    k = int(round(vs_p[2]))
    if 0 <= i < buffer.width and 0 <= j < buffer.height and 0 <= k < buffer.depth:
        buffer.data[k][j][i] += value
```
#### pitfall
- [S1, unofficial] This method suffers from obvious aliasing problems.

### Pixar Volume Rendering Algorithm
#### definition
- [S2, unofficial] A forward mapping, volumetric projection rendering technique that creates an image by projecting each voxel onto the image plane.
#### step
- [S2, unofficial] The projection is from the 3D stereotactic frame coordinate system present in the volumetric data set to 2D image plane coordinates.
#### parameter
- [S2, unofficial] Assumes the sampling frequency of the signal satisfies the Nyquist criteria.
- [S2, unofficial] Assumes the data set has isotropic resolution (cubic voxels).
- [S2, unofficial] The PIXAR projection algorithm provides only for orthographic projections.
#### code
- [S2, unofficial] The algorithm uses the PIXAR Chap Volume software library which contains subroutines to manipulate rectangular arrays of pixels called pixel windows.
#### pitfall
- [S2, unofficial] Medical imaging often violates the isotropic assumption because in-plane resolution is much higher than slice thickness, creating oblong voxels.
- [S2, unofficial] Aliasing in the projection image occurs if Nyquist sampling is not possible and no low-pass filter is incorporated before sampling.

### 2D Input Voxelization (Surfaces)
#### definition
- [S3] For 2D inputs (surfaces/triangles), the 6-Connected Intersection Target consists of the 12 edges of a voxel cube.
- [S3] For 2D inputs (surfaces/triangles), the 26-Connected Intersection Target consists of a 3D crosshair centred at the voxel cube made of lines going through face centres along X, Y, and Z axes.
#### step
- [S3] Decompose surface inputs into triangles (primitives).
- [S3] Iterate over the triangle primitives.
- [S3] For each voxel, check if the triangle intersects the defined Intersection Target for the desired connectivity.
- [S3] If the intersection occurs, add the voxel to the output collection.

### Shearing-based Forward Projection
#### definition
- [S4, unofficial] An approach that transforms the volume from voxel-space to pixel-space by decomposing the 3D affine transformation into five 1D shearing transformations.
#### step
- [S4, unofficial] Decompose the 3D affine transformation into five 1D shearing transformations.
- [S4, unofficial] Project the transformed voxel onto the screen in an FTB order, supporting the blending of voxels with the projection formed by previous (farther) voxels.
#### complexity
- [S4, unofficial] Replaces the 3D transformation by five 1D transformations which require only one floating-point addition each.
#### comparison
- [S4, unofficial] Overcomes some sampling problems causing low quality images using simple averaging techniques, unlike the basic Z-buffer method.

## Background
The term "rasterization" in the context of volume rendering refers to mapping continuous geometry to discrete grid cells, borrowing concepts from surface rendering. Early medical imaging visualization, such as the PIXAR volume rendering algorithm, established forward mapping techniques for projecting volumetric data to 2D planes [S2, unofficial]. GPU shaders are now widely used for voxelization in real-time applications, leveraging the fixed-function rasterizer for coverage determination [G]. In tomography, forward projection generates sinograms from 3D volumes, employing methods from simple ray casting to shearing-based transformations [S4, unofficial].

## Sources
[S1] Production Volume Rendering, https://cg.informatik.uni-freiburg.de/intern/seminar/volumeRenderingProductionFundamentals2011.pdf, fetched 2026-10-27 (unofficial)
[S2] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S3] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S4] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
