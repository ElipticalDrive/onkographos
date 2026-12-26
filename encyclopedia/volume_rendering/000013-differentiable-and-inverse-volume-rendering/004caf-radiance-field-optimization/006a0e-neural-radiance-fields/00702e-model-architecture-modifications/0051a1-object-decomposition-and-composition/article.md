# Object Decomposition and Composition


## Overview
Object Decomposition and Composition methods address the limitation of monolithic NeRFs in handling individual objects within a scene, enabling instance-level editing, segmentation, and interpolation [S1]. Unlike standard NeRFs that treat the scene as a single continuous field, these methods decompose the representation into distinct components (foreground/background, object instances, or articulated parts) and compose them for rendering [S1]. This family is distinguished from sibling methods like [Feature Fields](12995-feature-fields.md) or [Conditional and Latent Representations](15989-conditional-and-latent-representations.md) by its explicit focus on structural separation of scene entities rather than just feature augmentation or conditional generation [S1].

## Shared principles
The family shares the core principle of splitting the scene representation into multiple, distinct radiance fields or latent codes that correspond to semantic or geometric entities [S1].
1. **Decomposition:** The scene is partitioned into object instances and a background component, often achieved by representing the scene as a composition of multiple NeRFs optimized locally for specific entities [S1].
2. **Composition:** The final radiance $(\sigma, \mathbf{c})$ is computed by combining the outputs of the decomposed components using a composition module that maintains entity distinctiveness while ensuring global scene coherence [S1].
3. **Supervision & Editing:** Training and manipulation vary by approach, ranging from unsupervised attention-based segmentation to proxy manipulation for editing without additional fine-tuning, often utilizing an object manipulator to handle collisions and occlusions [S1].

## Subtopics

### [Fig-NeRF](12006-fig-nerf.md)
Fig-NeRF decomposes the scene into a foreground object and a background, modeling the object as a deformable template conditioned on a latent code $z$. It enables shape interpolation and amodal segmentation by learning a deformation field $T(x, z)$ that maps a template shape to the observed instance. It is chosen when shape variation explanation and object-background separation are required.

### [DM-NeRF](13525-dm-nerf.md)
DM-NeRF introduces an explicit "object field" that predicts a one-hot object code for every 3D point, enabling instance-level decomposition and manipulation (translation, rotation, scaling) from 2D images alone. It distinguishes itself by supporting simultaneous reconstruction, decomposition, and *manipulation* of objects, including handling occlusions during editing. It is chosen when interactive object editing is a primary goal.

### [Unified Decompositional and Compositional NeRF](14413-unified-decompositional-and-compositional-nerf.md)
UDC-NeRF unites global synthesis and local editing in a single pipeline using a coarse global field to guide sampling for a fine-grained stage that decomposes the scene into distinct object and background components. It uses Gumbel-Softmax for composition and 3D one-hot density regularization to separate objects from the background. It is chosen when joint novel view synthesis and object editing are needed without separate training stages.

### [Detail-based Segmentation](15935-detail-based-segmentation.md)
This method decomposes a scene into multiple NeRFs based on the detail frequency of detected objects, assigning high-frequency objects to dedicated NeRFs and low-frequency objects to a joint NeRF. It reduces the learning burden by scaling up high-frequency objects during training. It is chosen when computational efficiency for complex scenes with varying object detail levels is prioritized.

### [Neural Articulated Radiance Field (NARF)](18597-neural-articulated-radiance-field-narf.md)
NARF models articulated objects by decomposing them into rigid parts, each represented by a separate RT-NeRF, and combines them using a differentiable softmax weighting scheme based on density. It solves part dependency by explicitly estimating rigid transformations via forward kinematics. It is chosen for modeling articulated objects with known kinematic structures.

#### Dual-Payway NeRF
A division of NeRF into a dual-pathway architecture comprising a scene (background) branch for encoding scene geometry/appearance and an object (foreground) branch for individual object encoding [S1]. It eliminates the need for separate training per object by assigning activation codes to training rays for each object [S1]. For view generation with manipulation, it renders transformed objects using the conditioned object branch and the background from the scene branch together, using an object manipulator to handle collisions and occlusions [S1].

#### CompoNeRF / Set-the-Scene
Methods that address guidance collapse in scene-level editing by representing scenes as compositions of multiple locally optimized NeRFs integrated globally [S1]. They decompose and reassemble scenes through proxy manipulation for editing without additional fine-tuning, ensuring entity distinctiveness while maintaining scene coherence [S1].

## Background
The concept of decomposing NeRFs emerged from the need to edit individual objects within a scene, a task difficult for monolithic representations [S1]. Early works like [Fig-NeRF](12006-fig-nerf.md) focused on figure-ground separation and shape deformation [S1]. Subsequent research developed dual-pathway architectures for simultaneous object encoding by assigning activation codes to training rays for each object [S1]. For view generation with manipulation, these models render transformed objects using the conditioned object branch and the background from the scene branch together, employing an object manipulator to handle collisions and occlusions [S1]. More recent methods like [CompoNeRF](12492-activation-feature-density-approximation.md) and [Set-the-Scene](12492-activation-feature-density-approximation.md) address guidance collapse in text-guided editing by composing multiple local NeRFs [S1]. Through proxy manipulation, scenes can be decomposed and reassembled for editing without the need for additional fine-tuning [S1].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
