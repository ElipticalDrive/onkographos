# RePaint-NeRF Limitations
Also called: NeRF editing constraints

## Overview
This article documents the specific failure modes, computational bottlenecks, and geometric artifacts inherent to the RePaint-NeRF method [S1]. It addresses the problem of understanding why text-guided NeRF editing fails under conditions of drastic shape change, restricted viewing angles, or high-resolution demands [S1].

## Shared principles
Not given in the sources.

## Subtopics

### Computational Complexity
RePaint-NeRF is both time and memory intensive [S1]. The optimization process requires more than 30 minutes to generate a relatively high-quality 3D model at the object level [S1]. Consequently, the method cannot scale to larger resolutions or larger scenes [S1].

### Shape Fidelity
The training process struggles when the target object shape differs drastically from the source object [S1]. In such cases, the model fails to completely replace the original geometry, leading to incomplete edits where remnants of the source object persist [S1].

### View Angle Constraints
Geometric artifacts arise when generated content is placed at the periphery of the view angle [S1]. Objects generated at the image edges may incorrectly combine features from multiple source objects, whereas objects in the central location remain normal [S1].

## Background
RePaint-NeRF is a NeRF editing framework based on pre-trained 2D diffusion model guidance [S1]. The method regenerates masked parts of a scene using gradient guidance from the diffusion model, supplemented by background prompts and CLIP loss to handle invisible backgrounds [S1]. The limitations described herein were identified during the evaluation of this specific framework [S1].

## Sources
[S1] RePaint-NeRF: NeRF Editting via Semantic Masks and Diffusion Models, https://doi.org/10.24963/ijcai.2023/201, fetched 2026-10-26
