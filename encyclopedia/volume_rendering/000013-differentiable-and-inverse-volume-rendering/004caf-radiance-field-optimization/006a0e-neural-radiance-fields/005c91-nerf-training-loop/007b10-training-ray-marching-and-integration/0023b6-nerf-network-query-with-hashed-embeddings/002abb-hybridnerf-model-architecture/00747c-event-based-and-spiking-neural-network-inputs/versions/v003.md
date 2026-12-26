# Event-based and Spiking Neural Network Inputs
## Overview
This family extends NeRF training procedures by integrating asynchronous event camera data or spiking neural network (SNN) architectures to address challenges in high-speed motion, low-light conditions, and neuromorphic hardware efficiency [S1]. Unlike standard pixel-based NeRFs, these methods leverage the high temporal resolution of event streams or the multiplication-free nature of spiking neurons to improve rendering clarity and reduce energy consumption [S1].

## Shared principles
All methods in this family build on the standard differentiable volume rendering integral, adapting the input representation and optimization objectives to handle non-standard data modalities [S1]. Event-based variants incorporate asynchronous intensity-change streams or color event channels into the rendering loss [S1]. Spiking variants map spatial ray samples to temporal SNN inputs to enable multiplication-free color prediction [SpikingNeRF](21749-spikingnerf.md).

## Subtopics

### [SeaThru-NeRF](11884-seathru-nerf.md)
SeaThru-NeRF is designed for visualizing scenes in scattering media such as fog, haze, and subaquatic environments [SeaThru-NeRF](11884-seathru-nerf.md). It distinguishes between object density/color and medium density/color, allowing the restoration of scene hue in obscured areas [SeaThru-NeRF](11884-seathru-nerf.md). It is chosen when the scene contains semi-transparent scattering volumes that standard NeRF cannot separate from opaque geometry [SeaThru-NeRF](11884-seathru-nerf.md).

### [NAN (Noise-Aware NeRFs for Burst-Denoising)](20287-nan-noise-aware-nerfs-for-burst-denoising.md)
NAN performs burst denoising by operating in 3D space rather than the 2D image plane [NAN](20287-nan-noise-aware-nerfs-for-burst-denoising.md). It leverages inter-view and spatial information from a burst of noisy images to handle high noise and large camera motion [NAN](20287-nan-noise-aware-nerfs-for-burst-denoising.md). It is chosen when dealing with high-noise bursts where optical flow-based 2D methods fail due to large parallax or occlusions [NAN](20287-nan-noise-aware-nerfs-for-burst-denoising.md).

### [SpikingNeRF](21749-spikingnerf.md)
SpikingNeRF aligns the temporal dimension of SNNs with radiance rays to enable multiplication-free rendering, targeting neuromorphic hardware efficiency [SpikingNeRF](21749-spikingnerf.md). It uses a hybrid representation (voxel grids for density/features, sMLP for color) and maps ray points to spike time steps [SpikingNeRF](21749-spikingnerf.md). It is chosen when energy efficiency and hardware acceleration via SNNs are prioritized over standard GPU-based differentiable rendering [SpikingNeRF](21749-spikingnerf.md).

### E2NeRF
E2NeRF learns sharp neural 3D representations from blurred images and event data by combining bio-inspired event camera and standard RGB camera inputs [S1]. It introduces blur rendering loss and event rendering loss to guide the network by modeling the actual blurring and event generation processes [S1]. It is chosen for complex, low-light scenes where standard RGB inputs are insufficient due to motion blur or low light [S1].

### EventNeRF
EventNeRF is the inaugural method for synthesizing consistent 3D views using a singular color event stream as input [S1]. It maintains the clarity of the initial color event channel and uses a tailored light sampling approach for events [S1]. It is chosen for scenarios requiring resilience to rapid movement and dim lighting, though it struggles with shadows and dynamic obstructions [S1].

## Background
Event-based and spiking inputs in NeRFs emerged to address the limitations of standard RGB cameras in high-speed and low-light scenarios [S1]. Event cameras provide asynchronous, high-temporal-resolution data, while SNNs offer energy-efficient, event-driven processing [G].
*   **EventNeRF** (2023) was introduced as the first method to use a singular color event stream for 3D synthesis, demonstrating resilience in rapid movement and dim lighting [S1].
*   **E2NeRF** (2023) combined event and RGB data to handle blurred images, introducing specific losses for event generation and blur modeling [S1].
*   **SpikingNeRF** utilizes spiking neural networks to replace standard MLPs in NeRF, aligning ray geometry with temporal spike sequences to reduce energy consumption on neuromorphic hardware [SpikingNeRF](21749-spikingnerf.md).
*   **NAN** applies NeRF principles to burst denoising, moving beyond 2D image-plane methods to 3D space to handle high noise and motion [NAN](20287-nan-noise-aware-nerfs-for-burst-denoising.md).
*   **SeaThru-NeRF** extends NeRF to scattering media, a common challenge in underwater and atmospheric vision [SeaThru-NeRF](11884-seathru-nerf.md).

## Sources
[S1] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
