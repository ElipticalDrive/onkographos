# Model Variants

Also called: FWD-D, FWD-U

## Overview
This family defines three specific configurations for the Forward Warping Depth (FWD) framework [S1], distinguished by their depth supervision strategy and the training state of the Monocular Depth Estimation (MDE) module [S1]. They address the problem of how to integrate depth priors into the NeRF optimization loop when varying levels of ground-truth depth availability exist [S1]. FWD-U represents a fully unsupervised baseline where the MDE network is randomly initialized and trained end-to-end with the renderer [S1]. FWD utilizes a pre-trained MVS module that is fine-tuned during training [S1]. FWD-D bypasses the MVS module entirely, using sensor depths as direct inputs [S1].

## Shared principles
Not given in the sources.

## Background
The FWD framework [S1] supports real-time novel view synthesis [S1]. Three model variants were evaluated to assess performance under different accessibility to depth information during training and testing [S1]. These variants were tested on 13 ShapeNet categories, with each instance containing 24 fixed views of 64x64 resolution [S1]. The FWD variant's PatchmatchNet was pre-trained following typical MVS settings using the same data splitting as Novel View Synthesis (NVS) [S1].

## Sources
[S1] FWD: Real-time Novel View Synthesis with Forward Warping and Depth, https://doi.org/10.1109/cvpr52688.2022.01526, fetched 2026-10-29
