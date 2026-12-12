# Sparse-view Tomographic Reconstruction
## Overview
Sparse-view Tomographic Reconstruction reconstructs 3D volumes from a limited number of 2D projections, addressing severe artifacts and resolution loss caused by insufficient angular sampling [DuDoTrans](1409-dudotrans.md). It distinguishes itself from sibling methods by focusing on volumetric density fields derived from X-ray physics rather than radiance fields, and by encompassing architectures that handle variable view counts and windowed attention mechanisms [X-ray Reconstruction Transformer](13077-x-ray-reconstruction-transformer.md)[DuDoTrans](1409-dudotrans.md).

## Shared principles
The family applies deep learning priors to regularize the reconstruction, replacing or augmenting traditional regularization terms with neural networks [DuDoTrans](1409-dudotrans.md). A core shared mechanism is the use of self-attention to model long-range dependencies in projection or volume data, mitigating artifacts caused by sparse sampling [DuDoTrans](1409-dudotrans.md).

## Subtopics

### [DuDoTrans](1409-dudotrans.md)
A dual-domain transformer architecture designed for sparse-view CT reconstruction [DuDoTrans](1409-dudotrans.md). It addresses severe artifacts from limited angular sampling by leveraging self-attention in both projection and volume domains [DuDoTrans](1409-dudotrans.md). Unlike standard Multi-Head Self-Attention with $O(N^2)$ complexity, it uses Window-based Multi-Head Self-Attention (W-MSA) to restrict attention to local windows, reducing complexity to $O(N \cdot W_s^2)$ while maintaining global context through shifted windows [DuDoTrans](1409-dudotrans.md). Choose this when computational efficiency on high-resolution volumes is critical.

### [Transformer-based Tomographic Reconstruction](11047-transformer-based-tomographic-reconstruction.md)
A deep learning technique that reconstructs 3D single-photon emission computed tomography (SPECT) images from incomplete projection data [Transformer-based Tomographic Reconstruction](11047-transformer-based-tomographic-reconstruction.md). It addresses considerable artifacts from sparse sampling by utilizing vision transformers to overcome the local receptive field limitations of convolutional neural networks (CNNs) [Transformer-based Tomographic Reconstruction](11047-transformer-based-tomographic-reconstruction.md). Choose this for Single-Photon Emission Computed Tomography applications.

### [X-ray Reconstruction Transformer](13077-x-ray-reconstruction-transformer.md)
A feedforward deep learning architecture that encodes sparse-view X-ray projections into compact latent tokens and fuses them across views to reconstruct a 3D CT volume density field [X-ray Reconstruction Transformer](13077-x-ray-reconstruction-transformer.md). It addresses the scaling limitations of CNN-based methods by using a Transformer-based encoder tailored for variable-view processing, allowing it to handle an arbitrary number of input X-ray projections [X-ray Reconstruction Transformer](13077-x-ray-reconstruction-transformer.md). Choose this when handling arbitrary view counts and explicit camera conditioning is required.

## Background
Not given in the sources.

## Sources
Not given in the sources.
