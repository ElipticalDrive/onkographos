# Domain-Specific Optimization Pipelines


## Overview
Domain-Specific Optimization Pipelines adapt differentiable volume rendering to physical or geometric constraints by modifying the optimization loop, scene representation, or loss formulation [G]. They solve the problem of generic optimizers failing under domain-specific constraints like mesh manifold validity, sparse-view occlusion, or multi-wavelength polymerization physics [G]. They are distinguished from general radiance-field optimization by explicitly integrating external domain tools or structured data partitioning, and are implemented via [Shape-from-Projections](13355-shape-from-projections-optimization-pipeline.md), [Camera Group](18643-camera-group-optimization-pipeline.md), [Antagonistic Dual-Wavelength](19675-antagonistic-dual-wavelength-optimization.md), and [OSMO](#object-space-model-optimization-osmo).

## Shared principles

## Subtopics

### [Shape-from-Projections Optimization Pipeline](13355-shape-from-projections-optimization-pipeline.md)
An iterative pipeline that initializes a 3D mesh, refines geometry through subdivision and cleaning, and optimizes differentiable rendering to align the mesh with projection data [G]. It is distinguished by its explicit mesh-based representation and use of external mesh-cleaning tools to maintain manifold validity [G]. Choose it when optimizing physical 3D prints or CAD-like geometries from projection data rather than continuous radiance fields [G].

### [Camera Group Optimization Pipeline](18643-camera-group-optimization-pipeline.md)
A training strategy that partitions camera datasets into disjoint spatial groups to enable parallel optimization and reduce occlusion-related ambiguities [G]. It minimizes conflicting gradient signals from self-occlusion by processing localized clusters [G]. Choose it for sparse-view reconstruction or unstructured camera networks where global optimization suffers from occlusion conflicts [G].

### [Antagonistic Dual-Wavelength Optimization](19675-antagonistic-dual-wavelength-optimization.md)
A training procedure for volumetric additive manufacturing that synthesizes inhibition projector patterns against fixed activation patterns to achieve a target polymerization state [G]. It explicitly models the antagonistic interaction of two wavelengths to define an effective volume [G]. Choose it for 3D printing workflows requiring precise control over polymerization boundaries using dual-wavelength projectors [G].

### Object-Space Model Optimization (OSMO)
A feedback algorithm used to produce optimized tomographic projections by replacing standard Radon/inverse Radon functions with custom tomographic projection and dose computation functions [S1]. It replaces Radon transforms with custom dose computation functions, adds histogram equalization after projection calculation to improve contrast relative to the projector black level, and clips projection values exceeding three standard deviations from the mean before rescaling to the 8-bit greyscale range [S1]. It is chosen for tomographic additive manufacturing where standard back-projection fails to account for complex projector physics and dose distribution [S1]. Optimization terminates when the absolute relative error between the target dose and the simulated dose falls below 0.5 percent [S1].

## Background
The Object-Space Model Optimization (OSMO) feedback algorithm was originally described by Rackson et al. [10] and adapted for volumetric additive manufacturing in [S1] to handle complex physical constraints that generic radiance field optimizers cannot address directly [S1]. The adaptation replaced standard Radon transforms with custom dose computation functions and added histogram equalization to handle projector black levels [S1]. These methods highlight a shift from purely mathematical optimization of neural fields to physically constrained optimization loops that incorporate domain-specific tools and constraints [G].

## Sources
[S1] Versatile volumetric additive manufacturing with 3D ray tracing, https://opg.optica.org/abstract.cfm?uri=oe-31-4-5531, fetched 2026-10-25
