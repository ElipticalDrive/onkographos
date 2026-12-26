# Sparse-view Tomographic Reconstruction


## Overview
Sparse-view Tomographic Reconstruction addresses the ill-posed inverse problem of reconstructing 3D volumetric data from a limited number of 2D projections, where traditional analytical methods (e.g., FBP) produce severe streak artifacts due to insufficient angular sampling [G]. Unlike sibling methods that may rely on fixed view counts or specific CNN backbones, this family leverages Transformer architectures to model global dependencies across sparse views, enabling robust reconstruction from arbitrary or variable numbers of input projections [G]. It distinguishes itself from iterative optimization hybrids (e.g., DIOR) by relying purely on deep learning mappings from projection space to volume space [G].

## Shared principles
Builds on [Transformer-based Architectures](13148-transformer-based-architectures.md) for core mechanisms. The family shares the fundamental goal of learning a mapping $f: \mathcal{P} \rightarrow \mathcal{V}$, where $\mathcal{P}$ is the space of sinograms/projections and $\mathcal{V}$ is the space of reconstructed volumes [G]. All methods rely on the differentiability of the forward projection operator $\mathcal{P}$ (or its approximation) to enable gradient-based optimization, either during training (supervised) or inference (unsupervised/implicit) [G].

## Subtopics

### [DuDoTrans](1409-dudotrans.md)
A dual-domain transformer for sparse-view CT reconstruction that uses Swin Transformer blocks with window-based multi-head self-attention (W-MSA) and shifted windows. It restricts attention to local windows, reducing computational complexity from $O(N^2)$ to $O(N \cdot W_s^2)$ compared to standard global attention. Choose it for high-resolution CT reconstruction where global attention is computationally prohibitive.

### [Transformer-based Tomographic Reconstruction](11047-transformer-based-tomographic-reconstruction.md)
A deep learning technique for reconstructing 3D SPECT images from incomplete or limited-angle projection data. It processes 2D slices into tokens and leverages global context to mitigate artifacts caused by sparse sampling, differing from CNNs that suffer from limited receptive fields. Choose it for SPECT reconstruction where traditional methods fail due to incomplete data.

### [X-ray Reconstruction Transformer](13077-x-ray-reconstruction-transformer.md)
Also known as X-former, it encodes sparse-view X-ray projections into compact latent tokens and fuses them across views to reconstruct a 3D CT volume density field. It addresses scaling limitations of CNN-based methods by processing an arbitrary number of input projections through parallel tokenization and global self-attention, and is tailored for variable-view processing. Choose it when handling variable numbers of input views or when camera geometry injection (e.g., Plücker coordinates) is required.

## Background
The challenge of sparse-view tomography arises in medical imaging (CT, SPECT) and industrial CT, where reducing radiation dose or scan time necessitates fewer projections [G]. Traditional filtered back-projection (FBP) fails under these conditions, producing streak artifacts [G]. While iterative reconstruction methods (e.g., SIRT) improve quality, they are computationally expensive [G]. Recent developments leverage deep learning, specifically Transformers, to learn the inverse mapping directly from data [G]. This family builds on [Transformer-based Architectures](13148-transformer-based-architectures.md) by applying self-attention mechanisms to the geometric constraints of tomographic data, enabling the capture of long-range dependencies that CNNs miss [G].

## Sources
Not given in the sources.
