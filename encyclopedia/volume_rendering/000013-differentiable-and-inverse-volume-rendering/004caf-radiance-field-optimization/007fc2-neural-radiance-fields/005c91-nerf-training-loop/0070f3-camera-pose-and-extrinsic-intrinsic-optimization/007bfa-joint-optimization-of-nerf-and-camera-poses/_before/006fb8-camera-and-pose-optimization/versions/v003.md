# Camera and Pose Optimization
## Overview
This family of methods jointly optimizes camera poses (extrinsics and intrinsics) alongside the neural radiance field (NeRF) parameters during training, bypassing the need for Structure-from-Motion (SfM) preprocessing for forward-facing scenes [S1, unofficial]. It distinguishes itself from prior approaches by treating camera parameters as differentiable variables updated via gradient descent alongside the scene representation [S1, unofficial].

## Shared principles
The core mechanism treats camera parameters (extrinsics $P$, intrinsics $f$, or time offsets $\delta$) as trainable variables optimized jointly with the NeRF weights $\Theta$ [S1, unofficial]. Rays are regenerated each optimization step based on the current pose estimates [G]. The optimization minimizes a loss function comparing rendered outputs (RGB, depth) to ground truth, updating both scene and camera parameters via gradient descent [S1, unofficial]. It distinguishes itself by removing the SfM dependency entirely for specific scene types [S1, unofficial]. Specific implementations vary: multi-sensor spatiotemporal calibration with reference trajectories is detailed in [Joint Optimization of Scene and Calibration Parameters](21724-joint-optimization-of-scene-and-calibration-parameters.md), while residual-based optimization from prior SfM estimates is covered in [Trainable Camera Parameters](21772-trainable-camera-parameters.md).

## Subtopics

### [Joint Optimization of Scene and Calibration Parameters](21724-joint-optimization-of-scene-and-calibration-parameters.md)
Performs multi-sensor spatiotemporal calibration by jointly optimizing implicit neural scene parameters and sensor calibration parameters (extrinsics and time offsets) using multimodal data, specifically RGB images and LiDAR depth [Joint Optimization of Scene and Calibration Parameters](21724-joint-optimization-of-scene-and-calibration-parameters.md). It distinguishes itself from methods that optimize all frame poses independently (such as BARF) by leveraging a known reference sensor trajectory to constrain the optimization to only the relative extrinsics and time offsets between sensors, thereby reducing the number of optimized parameters [Joint Optimization of Scene and Calibration Parameters](21724-joint-optimization-of-scene-and-calibration-parameters.md). Choose this when calibrating multiple sensors (e.g., RGB-LiDAR) with a known reference trajectory.

### [Trainable Camera Parameters](21772-trainable-camera-parameters.md)
Optimizes camera intrinsic and extrinsic parameters jointly with the neural radiance field (NeRF) during training to handle scenarios where Structure-from-Motion (SfM) pipelines like COLMAP fail, such as small camera motion videos or narrow-baseline structured light fields [Trainable Camera Parameters](21772-trainable-camera-parameters.md). Unlike methods that train camera parameters from scratch, this approach initializes residuals from a prior estimate (e.g., RCVD) and optimizes additive or multiplicative corrections [Trainable Camera Parameters](21772-trainable-camera-parameters.md). Choose this when SfM fails but a rough prior exists.

### Self-Calibrating NeRF
A method that jointly optimizes the NeRF MLP and input camera poses, bypassing the need for structure-from-motion preprocessing for forward facing scenes [S1, unofficial]. It distinguishes itself by removing the SfM dependency entirely for specific scene types. Choose this for forward-facing scenes where SfM is unnecessary or unreliable [S1, unofficial].

## Background
The concept of jointly optimizing camera poses with NeRF was introduced by Self-Calibrating Neural Radiance Fields [JAC∗ 21] and NeRF [WWX∗ 21], which bypassed SfM preprocessing for forward-facing scenes [S1, unofficial]. Bundle-Adjusting Neural Radiance Fields (BARF) [LMTL21] extended this by applying a coarse-to-fine annealing schedule to positional encoding frequencies to smooth the optimization trajectory [S1, unofficial]. However, these early methods struggled with wide-baseline 360-degree captures, leading to approaches like GNeRF [MCL∗ 21] that use cycle-consistent networks [S1, unofficial]. Recent developments focus on multi-sensor calibration and robust initialization for challenging baselines [S1, unofficial].

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
