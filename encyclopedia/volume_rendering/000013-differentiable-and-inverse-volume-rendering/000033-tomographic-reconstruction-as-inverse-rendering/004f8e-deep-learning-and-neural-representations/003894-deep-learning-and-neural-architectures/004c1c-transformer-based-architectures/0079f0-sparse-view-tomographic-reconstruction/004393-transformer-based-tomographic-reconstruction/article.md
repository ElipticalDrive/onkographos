# Transformer-based Tomographic Reconstruction

Also called: SSTrans-3D, Slice-by-slice transformer network

## Overview
Transformer-based Tomographic Reconstruction is a deep learning technique that reconstructs 3D single-photon emission computed tomography (SPECT) images from incomplete projection data [S1][S2, unofficial]. It addresses the considerable artifacts caused by incomplete projection data by utilizing vision transformers to overcome the local receptive field limitations of convolutional neural networks (CNNs) [S1][S2, unofficial]. Builds on [Sparse-view Tomographic Reconstruction](24333-sparse-view-tomographic-reconstruction.md) by applying transformer priors to regularize reconstruction [S1][S2, unofficial]. Unlike Deep Iterative Optimization-based Residual-learning (DIOR), which combines deep learning with iterative optimization, this method relies purely on a transformer-based architecture to improve generalization [S1][S2, unofficial]. Siblings include [DuDoTrans](1409-dudotrans.md) and [X-ray Reconstruction Transformer](13077-x-ray-reconstruction-transformer.md).

## How it works
The method reconstructs 3D volumes slice-by-slice using a transformer network [S1][S2, unofficial]. Specific architectural details, data structures, and training procedures are not provided in the sources [S1][S2, unofficial].

## Operating characteristics
Not given in the sources [S1][S2, unofficial].

## Background
The technique was proposed to address the limitations of CNNs in image reconstruction, where the receptive field is smaller than the image size, preventing the model from understanding the whole image [S1][S2, unofficial]. It is compared against DIOR, a method for reconstructing limited-angle CT that combines deep learning and iterative optimization [S1][S2, unofficial].

## Sources
[S1] A Novel Implicit Neural Representation for Volume Data, https://doi.org/10.3390/app13053242, fetched 2026-10-26
[S2] Bournemouth University Research Online [BURO] - A Novel Implicit Neural Representation for Volume Data., https://eprints.bournemouth.ac.uk/38355/, fetched 2026-10-29 (unofficial)
