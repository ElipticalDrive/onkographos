# Neural Scene Graph Representation and Rendering


## Overview
Neural Scene Graph Representation and Rendering is a hierarchical scene representation that decomposes dynamic scenes into static and dynamic components without additional supervision, representing each object as an individual node [S1]. It solves the temporal inconsistency and ghosting artifacts inherent in single-representation methods like SRNs and NeRF by reconstructing objects individually, thereby improving temporal consistency and enabling novel view synthesis with physically accurate shadows and reflections [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of images from a stereo camera setup, potentially accompanied by automatically generated object trajectories from tracking algorithms [S1].
*   **Outputs:** A rendered image of the scene, or isolated renderings of static and dynamic components [S1].

**Data Structures:**
The scene is represented as a directed acyclic graph $S = (W, C, F, L, E)$ [S1].
*   $C$: Camera leaf node [S1].
*   $F$: Representation leaf nodes, partitioned into static (background) and dynamic (objects) [S1].
*   $L$: Latent object code leaf nodes [S1].
*   $E$: Edges defining the hierarchy [S1].
*   $W$: Weights or parameters associated with the nodes [S1].

**Steps:**
1.  **Graph Construction:** Construct the scene graph where the background is a single static node and each dynamic object is a separate dynamic node [S1]. The structure naturally decomposes the scene into these components without explicit supervision [S1].
2.  **Training:** Train the neural representations for each node [S1]. The method assigns the shadow of each object to its dynamic representation [S1]. This ensures that shadows are visible when rendering dynamic-only components and are correctly occluded by the background when rendering the full scene [S1].
3.  **Rendering Isolated Static Components:** To render only the static background, remove all dynamic nodes from the graph [S1]. Render the image from the scene graph containing only the camera node $C$ and the background node [S1].
4.  **Rendering Isolated Dynamic Components:** To render only the dynamic objects, exclude the static background node [S1]. Render the remaining graph containing the camera node and all dynamic object nodes [S1].
5.  **Full Scene Rendering:** Render the complete graph including the camera, background, and all dynamic nodes [S1]. The method accurately reconstructs the target image by combining these components [S1].

**Parameters:**
*   **Resolution:** Evaluated on images of size $1242 \times 375$ [S1].
*   **Sequence Length:** Up to 90 time steps or 9 seconds [S1].
*   **Object Count:** Up to 12 unique dynamic objects [S1].

**Edge Cases and Pitfalls:**
*   **Tracking Noise:** When using automatically generated object trajectories instead of manual annotations, the input data contains noise [S1].
*   **Ghosting:** Unlike NeRF, which suffers from ghosting due to camera pose changes, this method avoids this by reconstructing each object individually [S1].

## Subtopics

### [Learning from Noisy Tracker Outputs](14704-learning-from-noisy-tracker-outputs.md)
Enables training using automatically generated object trajectories from tracking algorithms instead of manual annotations. It solves the cost of manual labeling. Choose it when manual annotations are unavailable or prohibitively expensive.

### [Scene Graph Manipulation and Illumination Preservation](14707-scene-graph-manipulation-and-illumination-preservation.md)
Preserves global illumination cues (specular highlights, shadows) during geometric manipulations (rotation, translation) by implicitly encoding the relationship between object location, viewing direction, and scene lighting. It sets itself apart by following physical light transport rather than copying pixels. Choose it when editing object positions while maintaining realistic lighting.

### [Novel Scene Composition and View Synthesis](14710-novel-scene-composition-and-view-synthesis.md)
Synthesizes novel views and compositions by leveraging the decomposed structure. It handles occlusions from background and other objects, correctly synthesizing shadows and reflections even without changing viewing direction. Unlike NeRF variants that cannot reason about scene dynamics, it handles dynamic occlusions correctly. Choose it for dynamic scene composition and view synthesis.

### [DyNFL](21328-dynfl.md)
A neural field-based approach for re-simulating LiDAR scans in dynamic driving scenes. It processes LiDAR measurements and bounding boxes to construct an editable neural field with separately reconstructed static background and dynamic objects. Unlike static neural fields, it enables composition of multiple neural assets through a ray drop test to manage occlusions and transparent surfaces. Choose it for high-fidelity LiDAR re-simulation and dynamic scene editing.

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Evaluated on KITTI dataset sequences with up to 90 time steps, 9 seconds duration, $1242 \times 375$ resolution images from two perspectives, and up to 12 unique dynamic objects [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:** Outperforms baselines on temporal metrics [S1]. Accurately reconstructs dynamic scenes without ghosting [S1]. Naturally decomposes scenes into static and dynamic components [S1]. Shadows are correctly assigned to dynamic objects [S1].
*   **Limitations:** Not given in the sources [S1].
*   **When to use:** Not given in the sources [S1].
*   **When not:** Not given in the sources [S1].

## Background
The method was introduced in "Neural Scene Graphs for Dynamic Scenes" [S1]. It addresses the limitations of Single Representation Networks (SRNs), which optimize to a single static representation for all frames, and NeRF, which suffers from ghosting due to camera pose changes [S1]. The approach builds on the Neural Scene Graph structure [S1].

## Sources
[S1] Neural Scene Graphs for Dynamic Scenes, https://doi.org/10.1109/cvpr46437.2021.00288, fetched 2026-10-26
