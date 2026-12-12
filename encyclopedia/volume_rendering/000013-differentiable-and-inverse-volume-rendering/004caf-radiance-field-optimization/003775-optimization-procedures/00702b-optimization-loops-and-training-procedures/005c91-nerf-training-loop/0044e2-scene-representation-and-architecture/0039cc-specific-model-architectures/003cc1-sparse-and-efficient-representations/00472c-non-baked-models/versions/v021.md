# Non-Baked Models

Also called: Hybrid Representations, Learning separate scene features from MLP parameters

## Overview
Non-baked models optimize scene representations by decoupling static geometric features from neural network parameters, typically using a hybrid representation where features are learned separately from MLP weights [S1]. This approach enables smaller MLPs, improving both training and inference speed at the cost of increased memory usage compared to dense baked models [S1]. It sets itself apart from siblings like [KiloNeRF](8942-kilonerf.md) and [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) by learning explicit scene features rather than relying purely on spatial partitioning or distributed network inference [G].

## Shared principles
This family builds on the shared mechanism of [Sparse and Efficient Representations](9326-sparse-and-efficient-representations.md) [G].

## Background
The concept emerged as a response to baked models, which improve inference speed but do not affect training time [S1]. Non-baked models include innovations like learning separate scene features from MLP parameters via hybrid representations [S1]. This allows smaller MLPs, improving both training and inference speed at the cost of increased memory [S1]. Some methods push this further by omitting neural networks entirely and using purely explicit scene representations, included here due to their relevance and similarity to NeRF [S1]. Other techniques often combined with these models include ray termination, space skipping, and hierarchical sampling using coarse and fine MLPs [S1].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
