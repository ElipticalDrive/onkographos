# Flow and Trajectory Visualization
## Overview
Flow and Trajectory Visualization is a family of illustrative volume rendering techniques for visualizing vector fields and time-varying particle systems [S1][S2, unofficial][S3]. It enhances the perception of flow characteristics by mapping flow data into explicit geometric or volumetric primitives, such as billboards with convoluted textures, advected stream surfaces, or distance-modulated volumes [S1][S2, unofficial][S3]. The family is distinguished from sibling methods by its direct integration of flow-dependent geometry or auxiliary scalar fields to represent motion and density [S1][S2, unofficial][S3].

## Shared principles
Builds on the shared principles of [Illustrative and non-photorealistic volume rendering](40-illustrative-and-non-photorealistic-volume-rendering.md).

## Subtopics

### [Trajectory Arrow Rendering](13928-trajectory-arrow-rendering.md)
Trajectory Arrow Rendering is an illustrative volume rendering technique that overlays trajectory arrows (speed lines) onto a volume-rendered point cloud to visualize feature movement over time. Unlike sequential volume renderings which make it difficult to track features visually, this method provides temporal context in a single image. It is distinguished from sibling methods like [Flow Volumes](19010-flow-volumes.md) by explicitly rendering geometric arrow primitives that interact with the volume raycaster via depth buffering, rather than encoding flow information directly into the volume texture or using purely volumetric primitives.

### [Flow Volumes](19010-flow-volumes.md)
Flow Volumes is a technique for visualizing flow fields by generating volumetric primitives (prisms and tetrahedra) from advected streamlines, rendered using volume rendering to simulate the appearance of smoke or dye. It solves the occlusion and sorting issues inherent in rendering semi-transparent stream surfaces by converting the flow into a volume of tetrahedra that can be composited in any order without affecting the final color.

### Line Integral Convolution Billboard Enhancement
**step**
- [S1] Enhance splatting of modeled clouds by employing line integral convolution to form various types of convoluted and asymmetric textures, mapped on billboards.

### Age-Based Coloring for Flow Volumes
**definition**
- [S2, unofficial] Coloring the flow volume based on the time particles were released (age) to provide a depth cue and visualize flow history.
**step**
- [S2, unofficial] Particles in dynamic flows record the time they were released.
- [S2, unofficial] Assign colors to vertices using the recorded release time as a scalar value, similar to other scalar fields like pressure or temperature.
**usage**
- [S2, unofficial] Demonstrated in Figure 9 with simulated wind data over Indonesia, colored by age after 72 time steps.

### Blood Flow Animation
**definition**
- [S3] A technique to animate blood flow characteristics by rendering multiple volumes simultaneously: one raw volume with standard shading, and a second volume containing distance information modulated by a time-varying sinusoid to color the first volume.
**step**
- [S3] Sample the second volume (distance data) at the current position: `vec4 volumeSample = SampleVolume (volumeIndex, pos);`
- [S3] Compute a time-varying sine wave along vessels: `float sineVal = .75 + sin (1000.0 * volumeSample.x + time * float(5.0)) / 4;`
- [S3] Multiply the color of the first volume by the sine wave: `sampleRGBA.rgb * = sineVal;`
**parameter**
- [S3] time: Built-in variable representing time, used to offset the sinusoid.
- [S3] volumeSample.x: Contains the distance within vessels between the entry of blood and the current voxel.

## Background
The concept of visualizing flow using volumetric primitives was introduced in the paper "Unsteady flow volumes" [S2, unofficial]. This work demonstrated the interactive exploration of vector fields by constructing flow volumes from advected streamlines [S2, unofficial]. The technique has been applied to various datasets, including simulated wind data over Indonesia and aerodynamic data for delta wings with oscillating flaps [S2, unofficial]. The use of line integral convolution on billboards for cloud modeling was documented in a survey of cloud modeling and rendering, which cited the work of Yu and Wang [S1]. This approach enhances the splatting of modeled clouds by employing line integral convolution to form various types of convoluted and asymmetric textures mapped on billboards [S1]. Further extensions include the "Blood Flow Animation" technique described in the context of the PRISM framework [S3]. This method utilizes multiple volume rendering passes to animate blood flow in angiographic data, modulating the appearance of the raw volume with a sinusoidal wave derived from distance-to-vessel data [S3].

## Sources
[S1] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S2] Unsteady flow volumes, https://digital.library.unt.edu/ark:/67531/metadc628169/?q=flow visualization volume rendering, fetched 2026-10-29 (unofficial)
[S3] PRISM: An open source framework for the interactive design of GPU volume rendering shaders., https://doi.org/10.1371/journal.pone.0193636, fetched 2026-10-26
