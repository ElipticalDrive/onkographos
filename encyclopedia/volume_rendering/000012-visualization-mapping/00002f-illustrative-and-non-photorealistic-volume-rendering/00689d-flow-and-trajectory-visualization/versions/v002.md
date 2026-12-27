# Flow and Trajectory Visualization


## Overview
Flow and Trajectory Visualization is a family of illustrative volume rendering techniques that visualize vector fields and time-varying particle systems by mapping flow data into explicit geometric or volumetric primitives [S1][S2, unofficial]. It addresses the difficulty of perceiving flow direction, convergence, and recirculation in standard scalar volume renderings or sequential image sets [S1][S2, unofficial]. The family is distinguished from sibling methods by its explicit construction of flow-dependent geometry (arrows or tetrahedra) rather than relying solely on scalar shading or post-processing effects [S1][S2, unofficial].

## Shared principles
Builds on the shared principles of [Illustrative and non-photorealistic volume rendering](40-illustrative-and-non-photorealistic-volume-rendering.md).

## Subtopics

### [Trajectory Arrow Rendering](13928-trajectory-arrow-rendering.md)
Trajectory Arrow Rendering is an illustrative technique that overlays directional arrows on volume renderings of time-varying particle systems to visualize feature movement and provide temporal context within a single static image. Unlike viewing sequential volume renderings, which makes it difficult to track features visually, this method integrates pathline geometry into the volumetric depth buffer to highlight flow properties such as separation, convergence, and recirculation. It sets itself apart from standard volume rendering by explicitly decoupling the representation of particle trajectories from the scalar field density, using a multi-pass approach to ensure arrows are correctly occluded by and blended with the volume interior.

### [Flow Volumes](19010-flow-volumes.md)
Flow Volumes is a technique for visualizing flow fields by generating volumetric primitives (prisms and tetrahedra) from advected streamlines, rendered using volume rendering to simulate the appearance of smoke or dye. It solves the occlusion and sorting issues inherent in rendering semi-transparent stream surfaces by converting the flow into a volume of tetrahedra that can be composited in any order without affecting the final color. Unlike [Trajectory Arrow Rendering](13928-trajectory-arrow-rendering.md), which uses discrete glyphs, Flow Volumes provides a continuous, organic representation of the flow's density and structure.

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
The concept of visualizing flow using volumetric primitives was introduced in the paper "Unsteady flow volumes" [S2, unofficial]. This work demonstrated the interactive exploration of vector fields by constructing tetrahedral volumes from advected streamlines [S2, unofficial]. The technique has been applied to various datasets, including simulated wind data over Indonesia and aerodynamic data for delta wings with oscillating flaps [S2, unofficial].

The use of trajectory arrows for volume rendering was documented in a survey of cloud modeling and rendering, which cited the work of Yu and Wang [S1]. This approach focuses on enhancing the perception of flow direction and structure within volumetric data, such as clouds, by integrating explicit geometric cues [S1].

Further extensions include the "Blood Flow Animation" technique described in the context of the PRISM framework [S3]. This method utilizes multiple volume rendering passes to animate blood flow in angiographic data, modulating the appearance of the raw volume with a sinusoidal wave derived from distance-to-vessel data [S3].

## Sources
[S1] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S2] Unsteady flow volumes, https://digital.library.unt.edu/ark:/67531/metadc628169/?q=flow visualization volume rendering, fetched 2026-10-29 (unofficial)
[S3] PRISM: An open source framework for the interactive design of GPU volume rendering shaders., https://doi.org/10.1371/journal.pone.0193636, fetched 2026-10-26
