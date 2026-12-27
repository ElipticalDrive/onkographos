# Domain-Specific Optimization Pipelines
## Overview
Domain-Specific Optimization Pipelines are specialized training procedures that adapt the general differentiable optimization loop to solve distinct inverse problems in volume rendering and volumetric additive manufacturing [G]. They distinguish themselves from generic radiance-field optimizers by integrating domain-specific constraints, such as mesh topology management, spatial camera clustering, or antagonistic light-field interactions, directly into the optimization trajectory [G].
## Shared principles
All methods in this family adhere to the fundamental differentiable optimization loop [Optimization Loops and Training Procedures](5622-optimization-loops-and-training-procedures.md) [S1].
## Subtopics

### [Shape-from-Projections Optimization Pipeline](13355-shape-from-projections-optimization-pipeline.md)
An iterative optimization pipeline that initializes a mesh, refines it through subdivision and mesh cleaning, runs differentiable rendering optimization, and saves results. It is chosen when the target representation is an explicit mesh rather than a neural field or implicit volume.

### [Camera Group Optimization Pipeline](18643-camera-group-optimization-pipeline.md)
A domain-specific training procedure for differentiable volume rendering that optimizes camera parameters and scene geometry simultaneously by processing cameras in parallel groups. It distinguishes itself from global optimization by heuristically clustering spatially proximate cameras to minimize inter-group occlusions, and from single-camera methods by enabling parallel gradient updates for efficiency. It is chosen when multi-view reconstruction suffers from unstable joint optimization due to occlusion conflicts.

### [Antagonistic Dual-Wavelength Optimization](19675-antagonistic-dual-wavelength-optimization.md)
A domain-specific training procedure for volumetric additive manufacturing that computes inhibition projector patterns to sculpt a target 3D polymerization volume using a fixed set of activation patterns. It distinguishes itself from general differentiable volume rendering by optimizing only the emission patterns of the inhibition projector while holding the activation projector constant, evaluating loss on the effective volume resulting from the antagonistic interaction of two wavelengths. It is chosen when complex internal geometries in resin printing require precise dose sculpting.

### Object-Space Model Optimization (OSMO)
Object-Space Model Optimization (OSMO) is a feedback algorithm used to produce optimized tomographic projections by replacing standard Radon/inverse Radon functions with custom tomographic projection and dose computation functions [S1]. It replaces the Radon and inverse Radon functions with custom functions that compute tomographic projections and dose computation, adds a histogram equalization step after the final projection calculation but before the final dose simulation to improve contrast relative to the projector black level, and clips projection values exceeding three standard deviations from the mean projection value before rescaling within the 8-bit greyscale range [S1]. Optimization terminates when the absolute relative error between the target dose and the simulated dose is below 0.5 percent [S1].

## Background
The Object-Space Model Optimization (OSMO) feedback algorithm was introduced by Rackson et al. [10] and adapted in [S1] for use with 3D ray tracing (3DRT) in volumetric additive manufacturing. The adaptation involved replacing standard Radon functions with custom dose computation functions and adding histogram equalization to improve contrast relative to the projector black level [S1].
## Sources
[S1] Versatile volumetric additive manufacturing with 3D ray tracing, https://opg.optica.org/abstract.cfm?uri=oe-31-4-5531, fetched 2026-10-25
