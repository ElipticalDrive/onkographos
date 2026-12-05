# Sparse-view Tomographic Reconstruction
## Overview
Sparse-view Tomographic Reconstruction is a family of deep learning methods that reconstruct 3D volumetric data (e.g., CT or SPECT volumes) from a limited number of 2D projection views [G]. It solves the ill-posed inverse problem where insufficient angular sampling causes severe artifacts (streaks, blurring) in traditional analytical or iterative reconstruction [G]. It distinguishes itself from siblings like [Generalizable Radiance Fields via Transformer Attention](8996-generalizable-radiance-fields-via-transformer-attention.md) by focusing on medical/computed tomography data structures (sinograms, voxel grids, or Plücker embeddings) rather than natural image radiance fields, and from [Transformer-based Tomographic Reconstruction](11047-transformer-based-tomographic-reconstruction.md) by encompassing both pure transformer architectures and hybrid iterative approaches [G].

## Shared principles
All methods in this family rely on the differentiability of the forward projection operator $\mathcal{P}$ and its adjoint (back-projection) $\mathcal{P}^T$ [G]. The core optimization problem is generally formulated as minimizing a loss function $\mathcal{L}$ between the measured sinogram $p$ and the rendered projection $\hat{p} = \mathcal{P}(x)$ of the current volume estimate $x$:

$$
\min_x \mathcal{L}(\mathcal{P}(x), p) + \lambda R(x)
$$

where $R(x)$ is a regularizer (e.g., Total Variation, neural prior) and $\lambda$ is a weighting factor [G].

The gradient of the loss with respect to the volume $x$ is computed via the chain rule:

$$
\frac{\partial \mathcal{L}}{\partial x} = \mathcal{P}^T \left( \frac{\partial \mathcal{L}}{\partial \hat{p}} \right)
$$

The term $\frac{\partial \mathcal{L}}{\partial \hat{p}}$ is the residual gradient in projection space (e.g., $p - \hat{p}$ for MSE), and $\mathcal{P}^T$ is the back-projection operator [G].

Key shared components include:
1.  **Forward Projection:** Ray marching through the volume representation (voxels, octrees, or neural fields) to compute line integrals of density/absorption coefficients [G].
2.  **Backward Projection (Adjoint):** Distributing the error from the 2D detector plane back into the 3D volume [G]. This is mathematically the transpose of the forward operator, ensuring stable convergence in iterative methods [G].
3.  **Optimization Loop:** An iterative process (e.g., SGD, Adam) that updates the volume parameters (voxel values, neural network weights, or Gaussian parameters) to reduce the projection error [G].

## Subtopics

### [DuDoTrans](1409-dudotrans.md)
A dual-domain transformer architecture using Swin Transformer blocks with window-based multi-head self-attention (W-MSA) to model local structures efficiently. It reduces computational complexity from $O(N^2)$ to $O(N \cdot W_s^2)$ by restricting attention to local windows. Choose when computational efficiency on high-resolution sinograms is critical.

### [Transformer-based Tomographic Reconstruction](11047-transformer-based-tomographic-reconstruction.md)
Uses a slice-by-slice transformer network (SSTrans-3D) for 3D SPECT reconstruction. It differs from siblings like [DuDoTrans](1409-dudotrans.md) by relying on a pure transformer architecture rather than combining deep learning with iterative optimization. Choose for SPECT-specific applications requiring slice-wise contextual modeling.

### [X-ray Reconstruction Transformer](13077-x-ray-reconstruction-transformer.md)
A feedforward architecture that encodes sparse-view X-ray projections into compact latent tokens using Plücker ray embeddings for spatial reasoning. It supports an arbitrary number of input projections, addressing the rigidity of fixed-view architectures. Choose when input view counts vary or when precise geometric reasoning via Plücker coordinates is required.

## Background
The problem of sparse-view tomography arises in medical imaging (CT, SPECT) where reducing radiation dose or scan time limits the number of available projections [G]. Traditional methods like Filtered Back Projection (FBP) fail under these conditions, producing severe artifacts [G]. Iterative methods (e.g., SIRT, MLEM) improve quality but are computationally expensive [G]. Recent work applies Transformer architectures to exploit long-range dependencies in projection data, moving beyond CNNs which struggle with global context [G].

## Sources
