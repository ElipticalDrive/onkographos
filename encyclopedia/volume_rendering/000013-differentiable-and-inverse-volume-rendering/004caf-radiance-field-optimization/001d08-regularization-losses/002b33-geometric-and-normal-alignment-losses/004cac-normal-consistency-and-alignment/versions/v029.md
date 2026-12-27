# Normal Consistency and Alignment
## Overview
Normal Consistency and Alignment losses are geometric regularization terms in differentiable volume rendering that penalize deviations between predicted surface normals and geometric constraints [G]. They address ambiguous normal orientations that manifest as semi-transparent artifacts in rendered scenes [G]. This family is distinct from sibling losses like [Distortion Loss](2755-distortion-loss.md) and [Curvature Loss](2911-curvature-loss.md) by directly supervising first-order surface orientation rather than ray traversal irregularities or second-order derivatives [G].

## Shared principles
All methods in this family share the mechanism and mathematical structure described in [Regularization losses](1413-regularization-losses.md). They operate on unit normal vectors $\mathbf{n}$ and minimize an angular deviation metric [G]. The core mechanism computes the dot product between two normal vectors (e.g., predicted vs. target, or predicted vs. ray direction) and applies a penalty function that is zero when aligned and positive when misaligned [G]. Common penalty functions include the squared hinge loss $\max(0, \mathbf{n}_1 \cdot \mathbf{n}_2)^2$, the linear angular error $\cos^{-1}(\mathbf{n}_1 \cdot \mathbf{n}_2)$, or the cosine distance $1 - \mathbf{n}_1 \cdot \mathbf{n}_2$ [G]. All implementations require normals to be normalized to unit length before comparison to ensure the dot product accurately reflects the angle [G].

## Subtopics

### [Normal Ray Alignment Loss](4202-normal-ray-alignment-loss.md)
A regularization term that penalizes surface normals facing backward relative to the viewing ray to prevent semi-transparent floaters. It is distinct from other alignment losses as it uses the viewing ray direction as the sole geometric prior rather than ground truth or rendered normals. Choose when explicit geometric labels are unavailable and ray-consistent orientation is required.

### [Normal Ground Truth Alignment Loss](4232-normal-ground-truth-alignment-loss.md)
A regularization loss that encourages predicted surface normals at sample points to align with provided ground truth normals by minimizing the angular deviation between the two vectors. It is distinct from self-supervised or ray-based variants by relying on explicit geometric labels. Choose when dense normal maps or geometric labels are available for direct supervision.

### [Predicted Normal Loss](7713-predicted-normal-loss.md)
A regularization term that supervises predicted surface normals using rendered normals to ensure consistency between the two. It is distinct from external supervision methods by relying on internal consistency within the same optimization pipeline. Choose for self-supervised geometric alignment without external priors.

### [Normal Alignment Regularization](14624-normal-alignment-regularization.md)
A geometric regularization technique used in differentiable volume rendering and 3D Gaussian Splatting to align the underlying scene representation with physical surface geometry. It is distinct from direct normal-to-normal comparisons by incorporating multi-modal geometric constraints like planar constraints, depth buffers, or normal priors. Choose when integrating depth buffers or planar constraints into the optimization.

## Background
Normal regularization in differentiable rendering emerged alongside neural radiance fields (NeRF) and 3D Gaussian Splatting, where explicit surface representations are absent [G]. Early implementations identified that unregularized volume rendering produces artifacts in empty space due to ambiguous normal orientations [G]. Subsequent variations incorporated ground truth supervision and multi-modal priors like depth buffers and planar constraints [G].

## Sources
Not given in the sources.
