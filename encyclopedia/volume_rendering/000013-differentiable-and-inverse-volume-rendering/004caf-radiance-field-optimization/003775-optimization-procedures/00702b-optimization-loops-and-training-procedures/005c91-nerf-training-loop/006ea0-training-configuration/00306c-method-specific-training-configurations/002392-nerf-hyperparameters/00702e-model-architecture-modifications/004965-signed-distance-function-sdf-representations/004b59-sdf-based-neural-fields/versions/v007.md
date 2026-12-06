# SDF-based Neural Fields
Also called: SDF NeRF, Signed Distance Function Neural Fields
## Overview
SDF-based Neural Fields replace the traditional volumetric density prediction of NeRF with a continuous scalar field representing the signed distance to the nearest surface [S1, unofficial]. This approach addresses the geometric inaccuracy and surface holes typical of density-based NeRFs by providing a more explicit and smooth formulation of surfaces [S1, unofficial]. It is distinguished from its siblings by its foundational reliance on the zero-level set of the SDF for geometry definition, whereas variants like ProbeSDF or SRDF introduce specific generalization or probe-based mechanisms [G].
## Shared principles
The method replaces the implicit density field with a continuous scalar field representing distance to the nearest surface [S1, unofficial]. The surface is defined as the zero-level set $\{\mathbf{x} \mid s(\mathbf{x}) = 0\}$ [S1, unofficial]. To enable volumetric rendering, the predicted SDF value is converted into a density $\sigma(\mathbf{x})$ using a differentiable mapping that concentrates density near the zero-level set [G]. The surface normal $\mathbf{n}$ is derived from the SDF gradient $\nabla s(\mathbf{x})$ [G].
## Subtopics

### [ProbeSDF](11363-probesdf.md)
Uses probe points to regularize the SDF field, improving reconstruction quality in sparse regions [G].

### [Generalizable Implicit Reconstruction with SRDF](14760-generalizable-implicit-reconstruction-with-srdf.md)
Focuses on generalizable reconstruction using Signed Radial Distance Fields [G].

### [SDF-based Neural Volume Rendering with PBR](15009-sdf-based-neural-volume-rendering-with-pbr.md)
Integrates physically based rendering with SDF representations for photorealistic results [G].

### [RS-Recon](15321-rs-recon.md)
A specific reconstruction method leveraging SDFs for robust scene recovery [G].

## Background
The concept emerged as a response to the limitations of standard NeRFs, which often produce blurry or incomplete surfaces due to the ambiguity of density fields [S1, unofficial]. By combining NeRF with Signed Distance Functions, researchers aimed to provide a more explicit and smooth formulation of surfaces [S1, unofficial]. This direction has been prominent in recent research [130, 196, 177, 95, 179] as cited in [S1, unofficial].
## Sources
[S1] From reconstruction to reasoning : neural radiance fields for comprehensive 3D scene understanding, https://theses.hal.science/tel-05693528v1, fetched 2026-10-26 (unofficial)
