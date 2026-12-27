# Neural Radiance Fields and Implicit Neural Representations


## Overview
This family represents 3D volumetric data (density, refractive index, or color) as the output of a continuous neural network, enabling differentiable volume rendering for tomographic reconstruction [G]. It solves the inverse problem of reconstructing 3D geometry from 2D projections by optimizing network weights to minimize the difference between rendered projections and measured data [G]. It is distinguished from sibling methods by its explicit use of continuous coordinate encoding and differentiable ray marching [G].

## Shared principles
All methods in this family share the following core mechanism:
1. **Implicit Representation:** The 3D scene is represented by a neural network $f_\omega(\mathbf{x})$ (or $f_\omega(\mathbf{x}, \mathbf{d})$) that maps spatial coordinates $\mathbf{x} \in \mathbb{R}^3$ (and optionally viewing direction $\mathbf{d}$) to a scalar value (density $\sigma$, attenuation coefficient $\mu$, or complex refractive index) [G].
2. **Differentiable Volume Rendering:** The forward model computes the expected measurement by integrating the implicit representation along rays. For X-ray tomography, this follows the Beer-Lambert law:
$$ I = I_0 \exp \left( - \int_{t_n}^{t_f} \mu(\mathbf{r}(t)) dt \right) $$
The integral is approximated via discrete sampling:
$$ I \approx I_0 \exp \left( - \sum_{i=1}^{N} \mu_i \Delta t_i \right) $$ [G]
3. **Gradient-Based Optimization:** Network parameters $\omega$ are updated using gradient descent (e.g., Adam) to minimize a loss function $\mathcal{L}$ between the rendered measurement and the ground truth measurement. Gradients flow through the volume rendering operator to the network weights [G].

## Subtopics

### [Neural Adaptive Tomography (NeAT)](1862-neural-adaptive-tomography-neat.md)
Neural Adaptive Tomography (NeAT) is an adaptive, hierarchical neural rendering pipeline for multi-view inverse rendering, designed specifically for the tomographic reconstruction of semi-transparent volumetric scenes from X-ray images. It sets itself apart from purely implicit representations or hybrid methods by using a purely explicit hierarchical octree structure optimized via differentiable volume rendering. Choose it for ill-posed geometric configurations such as sparse views or limited angular coverage.

### [HoloINR](4745-holoinr.md)
HoloINR solves the coupled inverse problem of holotomography using Implicit Neural Representations for near-field setups where Fresnel propagation models the physics between object and detector. It differs from standard tomographic INRs by integrating wave-optics propagation into the forward model, allowing reconstruction from holographic measurements rather than simple line integrals. Choose it for near-field holographic tomography.

### [Canonical Neural Radiance Field for X-ray Tomography](11451-canonical-neural-radiance-field-for-x-ray-tomography.md)
Canonical Neural Radiance Field for X-ray Tomography reconstructs the 3D density field of a static object (canonical volume) using a Neural Radiance Field, trained on rich projection data to serve as a prior for dynamic reconstruction. It differs from full spatio-temporal networks by decoupling the static canonical volume representation from the time-dependent deformation field, addressing poor performance when adding time as a direct input. Choose it for dynamic tomography reconstruction.

### [VolumeNeRF](13110-volumenerf.md)
VolumeNeRF is a neural radiance field-based method that reconstructs 3D Computed Tomography volumes from a single 2D X-ray projection view. It addresses the ill-posed nature of single-view reconstruction by integrating prior anatomical knowledge and explicit projection relationships via Projection Attention Modules. Choose it for single-view reconstruction where structural priors are essential.

### [Online Monocular Neural 3D Reconstruction with Geometric Priors](16855-online-monocular-neural-3d-reconstruction-with-geometric-pri.md)
Online Monocular Neural 3D Reconstruction with Geometric Priors (MonoNeuralFusion) is an incremental surface mapping system that reconstructs 3D geometry from monocular RGB sequences by maintaining and refining a sparse feature volume. It solves the problem of real-time, globally coherent 3D reconstruction by decoupling the pipeline into parallel mapping and optimization threads, using geometric priors for high normal consistency. Choose it for real-time monocular RGB reconstruction.

## Background
Not given in the sources.

## Sources
