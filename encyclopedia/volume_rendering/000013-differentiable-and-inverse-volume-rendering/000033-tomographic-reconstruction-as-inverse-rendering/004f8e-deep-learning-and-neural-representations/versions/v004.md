# Deep Learning and Neural Representations


## Overview
This family solves the ill-posed inverse problem of tomographic reconstruction by replacing explicit regularization or analytical inversion with learned mappings or continuous neural priors [G]. It distinguishes itself from sibling methods like [Iterative Solvers](10781-iterative-solvers.md) by embedding the reconstruction prior directly into network weights or diffusion processes, and from [Neural Radiance Fields and Implicit Neural Representations](13341-neural-radiance-fields-and-implicit-neural-representations.md) by encompassing a broader range of architectures including explicit Gaussian primitives and GAN-based image synthesis [G].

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
2.  **Backward Projection (Adjoint):** Distributing the error from the 2D detector plane back into the 3D volume. This is mathematically the transpose of the forward operator, ensuring stable convergence in iterative methods [G].
3.  **Optimization Loop:** An iterative process (e.g., SGD, Adam) that updates the volume parameters (voxel values, neural network weights, or Gaussian parameters) to reduce the projection error [G].

## Subtopics

### [Deep Learning and Neural Architectures](8282-deep-learning-and-neural-architectures.md)
Encompasses neural network architectures designed to solve the inverse problem of tomographic reconstruction by learning a mapping from sinogram data to volumetric density fields [G]. Unlike traditional analytical methods (e.g., FDK) or iterative optimization techniques that rely on explicit regularization, these architectures embed the reconstruction prior directly into the network weights or structure [G]. They distinguish themselves from sibling methods like [GAN-based Volume Rendering](8825-gan-based-volume-rendering.md) by focusing on deterministic reconstruction mappings rather than generative distribution matching, and from [Neural Radiance Fields and Implicit Neural Representations](13341-neural-radiance-fields-and-implicit-neural-representations.md) by typically operating on discrete voxel grids or explicit geometric primitives (Gaussians) rather than continuous coordinate-to-color functions [G].

### [GAN-based Volume Rendering](8825-gan-based-volume-rendering.md)
Treats volume rendering as a computational process that maps viewpoint and transfer function (TF) parameters directly to a color image, bypassing the explicit use of the volumetric scalar field data. It distinguishes itself from traditional ray-casting methods by learning a generative mapping from visualization parameters to images using a Generative Adversarial Network (GAN), allowing for the synthesis of novel views and TFs without re-rendering the volume. Unlike implicit neural representations that model the volume density, this approach models the final image synthesis as a conditional generative task.

### [Neural Radiance Fields and Implicit Neural Representations](13341-neural-radiance-fields-and-implicit-neural-representations.md)
Represents 3D volumetric data (density, refractive index, or color) as the output of a continuous neural network, enabling differentiable volume rendering for tomographic reconstruction [G]. It solves the inverse problem of reconstructing 3D geometry from 2D projections by optimizing network weights to minimize the difference between rendered projections and measured data [G]. It is distinguished from sibling methods by its explicit use of continuous coordinate encoding and differentiable ray marching [G].

### [Deconvolutional Neural Network for Tomographic Reconstruction](17350-deconvolutional-neural-network-for-tomographic-reconstructio.md)
Reconstructs a 2D plasma radiation profile (image) from 1D line-integrated bolometer measurements (vector) by acting as the logical inverse of a standard Convolutional Neural Network (CNN). Unlike traditional algebraic reconstruction techniques that explicitly invert the line-integral forward model, this approach learns the inverse mapping directly from data, enabling full-pulse reconstruction in seconds rather than days.

### [Stretched Sinograms for Neural Tomographic Reconstruction](18225-stretched-sinograms-for-neural-tomographic-reconstruction.md)
A direct reconstruction method for limited-angle electron tomography that preprocesses tilt views by stretching them perpendicular to the tilt axis by a factor of $\sec(\theta)$, then feeds the stretched views into a 2-D U-Net to directly output a 3-D reconstruction, avoiding backprojection. It differs from sibling methods by incorporating a geometric preprocessing step specifically designed to compensate for the missing wedge in limited-angle tomography before the neural network processes the data.

### [Diffusive INR (DINR)](19429-diffusive-inr-dinr.md)
A sparse-view computed tomography (CT) reconstruction method that regularizes an Implicit Neural Representation (INR) using a pretrained diffusion model prior to suppress noise and artifacts in raw projection data. It addresses the ill-posed inverse problem of sparse-view CT, where insufficient projection views cause severe artifacts in traditional methods like Filtered Back Projection (FBP). Unlike standard INRs, which suffer from spectral bias toward low-frequency components and instability under sparse supervision, DINR incorporates a proximal formulation that integrates denoised diffusion outputs into the INR loss. It differs from sibling methods like DD3IP by replacing the UNet-based volume representation with an INR, enabling resolution-independent and memory-efficient posterior mean estimation.

### [HiGDiff](19600-higdiff.md)
A feed-forward hierarchical Gaussian diffusion framework for constrained Computed Tomography (CT) reconstruction that decomposes the recovery process spatially and hierarchically from global structure to local detail. It addresses the problem of joint degradations—where sparse-view sampling aliasing, limited-angle directional incompleteness, and low-dose photon noise are coupled—by using separate Gaussian banks for attenuation geometry and residual boundaries, conditioned on acquisition metadata. Unlike sibling methods that use a single shared representation for all features, HiGDiff establishes an explicit functional hierarchy where a structure diffusion stage recovers global geometry and conditions a subsequent detail diffusion stage for tissue transitions.

### HybridCT
**Definition:** HybridCT is a computationally efficient method for practical cloud tomography that combines deep learning and linear algebra to reconstruct cloud extinction volumes from multi-angle imaging observations [S1, unofficial]. It combines a retrieval emulator with a reconstruction stage: (1) the retrieval is emulated using a deep learning U-Net architecture which is trained to map multi-angle radiance measurements into optical thickness values. (2) the reconstruction stage takes these multi-angle optical thickness values as input and uses SART (Simultaneous Algebraic Reconstruction Technique) to computationally reconstruct the cloud extinction volume [S1, unofficial].

**Steps:**
1.  Stage 1: Emulate retrieval using a deep learning U-Net architecture trained to map multi-angle radiance measurements into optical thickness values [S1, unofficial].
2.  Stage 2: Take the multi-angle optical thickness values as input and use SART to computationally reconstruct the cloud extinction volume [S1, unofficial].

**Parameters:**
*   Wavelength: 670 nm (red channel) [S1, unofficial].

**Usage:**
*   The synthetic multi-angle images represent the viewing angle geometry of the Multi-angle Imaging Spectroradiometer (MISR) onboard the Terra spacecraft [S1, unofficial].

### Neural X-ray 4D Reconstruction Pipeline
**Steps:**
1.  Stage 1: Train forward and backward canonical NeRFs to represent the 3D volume at the initial ($\mu_0$) and final ($\mu_1$) deformation states [S2, unofficial].
2.  Stage 2: Fix canonical volumes and train a velocity field that maps points from the initial and final states to intermediate states [S2, unofficial]. Use progressively higher resolution control points (6→9→15→27→51) for complex deformations [S2, unofficial]. Iteratively alternate between forward and backward velocity field integration [S2, unofficial].
3.  Stage 3: Fix both canonical volumes and velocity fields, and learn a spatiotemporal mixing coefficient $\alpha(x,t)$ to combine information from forward and backward velocity field integration [S2, unofficial].
4.  Stage 4: Use the learned model to export 3D volumes at any time point during the deformation for visualization and analysis [S2, unofficial].

**Parameters:**
*   Batch size: 2048 for canonical training, 256 for velocity field training [S2, unofficial].
*   NeRF samples per ray: 256 [S2, unofficial].
*   Control point resolution progression: 6→9→15→27→51 [S2, unofficial].

**Usage:**
*   Applied to high-speed 4D X-ray computed tomography in materials engineering, medical imaging, and industrial component inspection [S2, unofficial].

### Image-based Reconstruction via Geometric INR
**Steps:**
1.  Assume the existence of a projection invertible matrix transformation $W_j$ for each image $I_j$, mapping from screen to world coordinates [S3].
2.  Define a differentiable rendering function $I(\theta, W_j)$ for the camera corresponding to each posed image $(I_j, W_j)$ [S3].
3.  Define the data constraint loss $L_{data}$ by forcing the rendered image to match the input image: $I(\theta, W_j) = I_j$ [S3].

## Background
The application of deep learning to tomographic reconstruction emerged as a response to the limitations of analytical methods (like Filtered Back Projection) in handling sparse, noisy, or limited-angle data [G]. Early approaches focused on using CNNs as post-processing filters or direct end-to-end mappings from sinograms to volumes [G]. The introduction of Implicit Neural Representations (INRs) allowed for continuous, resolution-independent volume representations that could be optimized directly against projection data [G]. More recently, diffusion models have been integrated as powerful priors for regularizing ill-posed inverse problems, leading to methods like DINR and HiGDiff that achieve state-of-the-art results in sparse-view and limited-angle CT [G].

## Sources
[S1] lforster/hybridCT, https://github.com/lforster/hybridCT, fetched 2026-10-27 (unofficial)
[S2] igrega348/neural_xray, https://github.com/igrega348/neural_xray, fetched 2026-10-27 (unofficial)
[S3] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
