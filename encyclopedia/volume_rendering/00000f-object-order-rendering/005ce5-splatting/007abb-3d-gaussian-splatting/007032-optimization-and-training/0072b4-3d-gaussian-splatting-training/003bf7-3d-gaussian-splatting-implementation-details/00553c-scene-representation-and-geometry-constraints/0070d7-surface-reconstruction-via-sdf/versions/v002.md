# Surface Reconstruction via SDF


## Overview
This family of methods reconstructs high-quality, watertight 3D meshes from multi-view RGB images by coupling the explicit 3D Gaussian Splatting (3DGS) representation with an implicit Signed Distance Field (SDF) [G]. Standard 3DGS lacks explicit geometric structure, requiring post-processing for mesh extraction; these methods solve this by jointly optimizing Gaussians and an SDF to enforce surface constraints during training [17501-3d-gaussian-splatting-for-surface-reconstruction.md]. They differ from siblings like [Mesh Extraction and Representation](14095-mesh-extraction-and-representation.md) by integrating geometry regularization directly into the differentiable rendering loop rather than relying on separate reconstruction pipelines [G].

## Shared principles
All methods in this family jointly optimize a set of Gaussian primitives and a neural SDF network to enforce geometric consistency during differentiable rendering [15776-neural-sdf-inference-via-gaussian-pulling.md, 17501-3d-gaussian-splatting-for-surface-reconstruction.md, 20857-gsurf.md]. The SDF constrains Gaussian centroids to the zero-level set and aligns their principal axes with the SDF gradient (surface normal) [15776-neural-sdf-inference-via-gaussian-pulling.md, 17501-3d-gaussian-splatting-for-surface-reconstruction.md]. Photometric loss from Gaussian rasterization supervises appearance, while geometric losses (Eikonal regularization, distance-to-surface, opacity binarization, and tangency constraints) regularize the SDF and prevent floating artifacts [15776-neural-sdf-inference-via-gaussian-pulling.md, 17501-3d-gaussian-splatting-for-surface-reconstruction.md, 20857-gsurf.md]. The final mesh is extracted via Marching Cubes on the optimized SDF zero-level set [17501-3d-gaussian-splatting-for-surface-reconstruction.md].

## Subtopics

### [Neural SDF Inference via Gaussian Pulling](15776-neural-sdf-inference-via-gaussian-pulling.md)
Infers a neural SDF by dynamically aligning 3D Gaussians to the SDF's zero-level set using a differentiable 'pulling' operation. It sets itself apart by using "pulling to disks" to avoid overfitting to Gaussian centers, which is a common issue in other pulling methods. Choose when multi-view consistency and explicit geometric constraints (thin disks, tangency) are needed to refine the SDF near the surface [15776-neural-sdf-inference-via-gaussian-pulling.md].

### [3D Gaussian Splatting for Surface Reconstruction](17501-3d-gaussian-splatting-for-surface-reconstruction.md)
Incorporates a neural SDF within the 3DGS framework to enable joint optimization of geometry and appearance. It sets itself apart by unifying optimization end-to-end and leveraging explicit Gaussian rasterization for rendering alongside implicit volumetric rendering for geometric regularization. Choose when high-fidelity surfaces with intricate details are required while maintaining 3DGS rendering efficiency [17501-3d-gaussian-splatting-for-surface-reconstruction.md].

### [GSurf](20857-gsurf.md)
A single-branch framework that jointly optimizes discrete 2D Gaussian primitives and a continuous SDF without an additional volume-rendering branch. It sets itself apart by eliminating the computational intensity of neural implicit surfaces through direct centroid supervision and opacity entropy regularization for a compact surface shell. Choose when faster convergence and sharper geometric detail are prioritized over heavy volumetric sampling [20857-gsurf.md].

## Background
Originating from the need to extract explicit geometry from the inherently volumetric 3D Gaussian Splatting representation, these methods bridge the gap between explicit splatting and implicit neural fields [G]. The approach builds on [Scene Representation and Geometry Constraints](15421-scene-representation-and-geometry-constraints.md) by introducing specific SDF-based constraints [G].

## Sources
