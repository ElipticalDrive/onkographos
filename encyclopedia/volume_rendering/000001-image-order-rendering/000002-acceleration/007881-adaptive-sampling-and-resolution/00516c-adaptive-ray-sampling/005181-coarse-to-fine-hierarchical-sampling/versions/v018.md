# Coarse-to-Fine Hierarchical Sampling
## Overview
Coarse-to-Fine Hierarchical Sampling is a family of adaptive ray sampling strategies that improve rendering efficiency by decoupling coarse scene exploration from fine detail modeling [G]. It addresses the inefficiency of uniform sampling in scenes with large empty spaces by concentrating queries in opaque regions [G]. See [Coarse-to-Fine NeRF](3406-coarse-to-fine-nerf.md) for the canonical two-network implementation, [TermiNeRF](8828-terminerf.md) for a lightweight sampling network approach, and [Two-Stage Sampling with Occupancy Grid and Nonlinear Function](9146-two-stage-sampling-with-occupancy-grid-and-nonlinear-functio.md) for grid-based skipping.
## Shared principles

## Subtopics

### [Coarse-to-Fine NeRF](3406-coarse-to-fine-nerf.md)
Uses a coarse network to estimate density and guide a fine network's samples via inverse-transform sampling. Choose when high-frequency detail recovery is prioritized over training simplicity.

### [Context-Based Adaptive Ray Sampling with Quadtree Subdivision](8164-context-based-adaptive-ray-sampling-with-quadtree-subdivisio.md)
Adapts ray distribution in image space using a quadtree based on rendering error. Choose when training time reduction via image-space subdivision is needed.

### [TermiNeRF](8828-terminerf.md)
Uses a lightweight sampling network to predict importance weights directly, replacing heuristic density lookups. Choose when minimizing color network evaluations per pixel is critical.

### [NeRF-ID](8867-nerf-id.md)
Replaces heuristic sampling with a differentiable proposer module for end-to-end training. Choose when view synthesis quality improvement via learnable sampling is desired.

### [Two-Stage Sampling with Occupancy Grid and Nonlinear Function](9146-two-stage-sampling-with-occupancy-grid-and-nonlinear-functio.md)
Uses an occupancy grid to skip empty space and a nonlinear function to bias samples toward surfaces. Choose for neural implicit surface reconstruction efficiency.

### Simple Sampling
A sampling scheme proposed by the authors that preserves rendering quality while significantly increasing runtime efficiency compared to Hierarchical Sampling [S1].

## Background
The specific variant known as simple sampling was proposed to improve runtime efficiency over hierarchical sampling while preserving rendering quality [S1]. Not given in the sources.
## Sources
[S1] Learning Compositional Radiance Fields of Dynamic Human Heads, https://arxiv.org/abs/2012.09955v1, fetched 2026-10-26
