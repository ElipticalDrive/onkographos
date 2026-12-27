# Propagation Modes for OGN

Also called: Prop-known, Prop-pred propagation modes, Prop-pred

## Overview
Propagation modes define two training and testing regimes for Octree Generating Networks (OGN) based on whether the output octree structure is known at inference time [S1]. Builds on [PlenOctree Conversion](1359-plenoctree-conversion.md). **Prop-known** uses the ground-truth structure during both training and testing [S1]. **Prop-pred** simulates an unknown structure by predicting which cells are "mixed" and propagating features accordingly [S1]. Fine-tuning with Prop-pred teaches the network to handle erroneous propagations when the ground-truth structure is unavailable at test time [S1].

## How it works
**Inputs:** Trained OGN weights, input data, and network architecture definition (specifically convolutional filter sizes and strides) [S1].
**Outputs:** Refined OGN weights (if fine-tuning) and the final octree structure [S1].
**Data Structures:** Not given in the sources.
**Steps:**
1. Determine the propagation regime based on whether the output octree structure is known at test time [S1].
2. Train the network with Prop-known until convergence [S1].
3. If the structure is unknown at test time, fine-tune the converged network with Prop-pred [S1].
4. If the structure is known at test time, test directly with Prop-known without fine-tuning [S1].
5. Training with Prop-pred and testing with Prop-known yields suboptimal performance compared to Prop-known training [S1].
**Formulas:** Not given in the sources.
**Parameters:** Propagation mode (Prop-known or Prop-pred) [S1]. Subsequent convolutional filter sizes and strides determine the number of neighbors to propagate [S1].
**Typical values:** Not given in the sources.
**Pitfalls:** Using Prop-pred fine-tuning when the structure is known at test time hurts performance [S1]. Failing to propagate the required number of neighboring features causes incorrect computation in subsequent layers [S1].

## Subtopics

### OGNProp Feature Propagation Rule
A rule to determine how many neighboring features must be propagated alongside a 'mixed' cell's features during an OGNProp layer, based on subsequent convolutional filter sizes [S1]. The number of neighbors is calculated automatically before training based on the network architecture [S1]. For a $2^3$ up-convolution with stride 2, propagate 0 neighbors [S1]. For a $4^3$ up-convolution with stride 2 followed by a $3^3$ convolution with stride 1, propagate 2 neighbors [S1]. Failing to propagate the required neighboring features causes incorrect computation in subsequent convolutional or up-convolutional layers [S1].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources.

**Measured Performance:** Performance is measured using a metric across configurations with 3 filters, 4 filters, and IntConv [S1]. Known/Known: 0.904, 0.907, 0.907 [S1]. Known/Pred: 0.862, 0.804, 0.823 [S1]. Pred/Known: 0.898, 0.896, 0.897 [S1]. Pred/Pred: Data incomplete in source [S1].

**Strengths and Limitations:** Prop-pred fine-tuning improves performance when the structure is unknown at test time, especially with larger filters, because the network learns to handle erroneous propagations [S1]. Fine-tuning with Prop-pred hurts performance when the structure is known at test time [S1].

**When to Use:** Use Prop-known for training and testing when the output structure is known [S1]. Use Prop-pred fine-tuning only when the output structure is unknown at test time [S1].

## Background
Described in the Octree Generating Networks (OGN) paper [S1]. The method addresses the challenge of training neural networks to generate sparse octree structures where the final topology may not be known during inference [S1]. The distinction between Prop-known and Prop-pred allows for robust handling of structural uncertainty in 3D output generation [S1].

## Sources
[S1] Octree Generating Networks: Efficient Convolutional Architectures for High-resolution 3D Outputs, https://doi.org/10.1109/iccv.2017.230, fetched 2026-10-26
