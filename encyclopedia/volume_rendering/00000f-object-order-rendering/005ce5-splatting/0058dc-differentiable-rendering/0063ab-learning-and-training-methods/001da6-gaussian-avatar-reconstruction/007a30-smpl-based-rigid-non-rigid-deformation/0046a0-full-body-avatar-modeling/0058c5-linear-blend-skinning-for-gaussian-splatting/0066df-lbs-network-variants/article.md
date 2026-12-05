# LBS Network Variants

Also called: Backward LBS, Deterministic SMPL skinning, Learned forward LBS

## Overview
This family defines neural or deterministic methods for predicting Linear Blend Skinning (LBS) weights for 3D points in canonical space [S1]. Among its variants, the Learned Forward LBS achieves the highest quantitative performance (PSNR 31.6), outperforming Backward LBS (29.5) and Deterministic SMPL weights (30.5) [S1].

## Shared principles
Not given in the sources.

## Subtopics

### [Forward LBS Network](19756-forward-lbs-network.md)
A neural network (MLP) that predicts LBS weights for canonical points. It is chosen when highest reconstruction accuracy is required and artifacts from fixed priors must be avoided.

### Backward LBS
A variant that conditions the LBS network on local body poses and canonicalizes query points using SMPL global translation and rotation before querying the network [S1]. It is chosen as a pose-conditioned baseline but is avoided when points far from the surface are present, as it suffers from difficulties learning skinning weights for those regions, resulting in artifacts under specific poses, and yields a lower PSNR of 29.5 [S1].

### Deterministic SMPL weights
A non-learned variant using nearest neighbor SMPL skinning weights [S1]. It is chosen for simplicity but avoided when cloth surface smoothness is critical, as it causes discretized artifacts and achieves a PSNR of 30.5 [S1].

## Background
The variants are evaluated in the context of animatable volume rendering of articulated human SDFs, specifically within the ARAH framework [S1]. The comparison highlights the trade-offs between learned differentiable approaches and deterministic or pose-conditioned baselines [S1].

## Sources
[S1] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
