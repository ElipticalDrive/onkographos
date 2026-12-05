# Surface and Geometry Alignment
## Overview
Surface and Geometry Alignment methods augment the standard photometric rendering loss of 3D Gaussian Splatting with geometric constraints to enforce surface consistency, normal accuracy, and structural coherence [G]. While vanilla 3DGS produces high-fidelity novel views, it lacks explicit geometric structure, resulting in floating, semi-transparent ellipsoids that are difficult to extract into watertight meshes or use for physics-based applications [G]. This family solves that by aligning Gaussian centers to implicit distance fields, explicit meshes, or metric depth estimates, and aligning their orientations to surface normals [G]. Unlike [SuGaR](9191-sugar.md), which operates as a post-hoc optimization on a trained model, methods like [Geo-Splatting](9201-geo-splatting.md) and [Surface-guided Gaussian Re-initialization](9199-surface-guided-gaussian-re-initialization.md) integrate geometric priors directly into the training or re-initialization pipeline to resolve issues like unbalanced aggregation and noisy material decomposition [G].

## Shared principles
All methods in this family augment the standard photometric rendering loss $\mathcal{L}_{rgb}$ with geometric loss terms [G]. The core mechanism involves two types of consistency constraints:

1. **Positional Consistency ($\mathcal{L}_{geo}$):** Encourages Gaussian centers $\mathbf{c}_i$ to lie on the zero-level set of a distance function (SDF or UDF) or to align with metric depth estimates [G]. For SDF/UDF priors, this is typically formulated as minimizing the absolute distance value at the Gaussian center:
$$ \mathcal{L}_{geo} = \sum_i |S(\mathbf{c}_i)| $$
where $S(\mathbf{x})$ is the distance field value at position $\mathbf{x}$ [G]. For depth priors, this involves minimizing the difference between rendered depth and estimated depth [G].

2. **Normal Consistency ($\mathcal{L}_{norm}$):** Aligns the orientation of the Gaussians with the surface normal derived from the geometric prior [G]. The Gaussian normal $\mathbf{n}_{gs,i}$ is typically derived from the principal axis of its covariance matrix $\Sigma_i$ (the eigenvector corresponding to the smallest eigenvalue, representing the normal to the Gaussian's plane) [G]. The prior normal $\mathbf{n}_{prior}$ is computed as the normalized gradient of the distance function:
$$ \mathbf{n}_{prior} = \frac{\nabla S(\mathbf{c}_i)}{\|\nabla S(\mathbf{c}_i)\|} $$
The loss minimizes the angular difference:
$$ \mathcal{L}_{norm} = \sum_i (1 - \mathbf{n}_{gs,i} \cdot \mathbf{n}_{prior}) $$
[G].

The total loss function generally takes the form:
$$ \mathcal{L}_{total} = \mathcal{L}_{rgb} + \lambda_{geo} \mathcal{L}_{geo} + \lambda_{norm} \mathcal{L}_{norm} $$
where $\lambda_{geo}$ and $\lambda_{norm}$ are hyperparameters balancing photometric fidelity against geometric accuracy [G].

## Subtopics

### [SuGaR](9191-sugar.md)
A post-hoc surface alignment method that converts discrete 3DGS into a continuous mesh via Poisson reconstruction. It sets itself apart by operating on pre-trained models rather than during training. Choose it when explicit mesh extraction is required for downstream applications like animation or physics. [SuGaR](9191-sugar.md)

### [Surface-guided Gaussian Re-initialization](9199-surface-guided-gaussian-re-initialization.md)
A training strategy that anchors Gaussians to a canonical mesh to resolve unbalanced aggregation caused by densification. It sets itself apart by re-initializing positions rather than optimizing from scratch. Choose it for human avatar reconstruction where maintaining strict surface fidelity is critical. [Surface-guided Gaussian Re-initialization](9199-surface-guided-gaussian-re-initialization.md)

### [Geo-Splatting](9201-geo-splatting.md)
A physically-based inverse rendering method that differentiably constructs surface-aligned Gaussians from an explicit mesh. It sets itself apart by leveraging well-defined mesh normals and opaque surfaces for accurate material decomposition and relighting under strong shadows. Choose it for high-fidelity inverse rendering and relighting tasks. [Geo-Splatting](9201-geo-splatting.md)

### [GeoCE Loss](17334-geoce-loss.md)
A geometric regularization term for ZipSplat that aligns token similarity with 3D proximity. It sets itself apart by explicitly encouraging cross-view merging of tokens corresponding to the same geometric surface rather than anchoring to specific observations. Choose it for token-based Gaussian representations to enforce latent geometric consistency. [GeoCE Loss](17334-geoce-loss.md)

## Background
The integration of geometric priors into 3D Gaussian Splatting emerged to address the inherent lack of explicit surface representation in the original method [G]. Early works like [GSDF](9205-gsdf.md) and [NeuSG](9172-neusg.md) introduced SDF-based constraints to regularize the Gaussian distribution [G]. Subsequent methods such as [SuGaR](9191-sugar.md) demonstrated that post-hoc alignment could yield high-quality meshes, while others like [Geo-Splatting](9201-geo-splatting.md) and [Surface-guided Gaussian Re-initialization](9199-surface-guided-gaussian-re-initialization.md) focused on integrating geometry during training for specific applications like inverse rendering and human avatars [G].

## Sources
