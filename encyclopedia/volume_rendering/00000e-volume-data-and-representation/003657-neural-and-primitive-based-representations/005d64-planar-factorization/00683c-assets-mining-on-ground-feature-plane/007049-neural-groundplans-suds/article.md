# Neural Groundplans / SUDS
## Overview
Neural Groundplans and SUDS are unsupervised methods that derive object-centric 3D representations from dynamic fields by applying connected-component labeling in feature space [S1]. They identify individual objects and compute their 3D bounding boxes without relying on semantic labels [S1].

## How it works
**Inputs:** A dynamic field representation and associated cumulative density values [S1].
**Outputs:** A set of 3D bounding boxes, each enclosing a detected object [S1].

**Data Structures:**
*   **Dynamic Field:** A representation of scene features that varies over time or across views [S1].
*   **Feature Space:** The latent space where connected-component labeling is performed [S1].
*   **Density Values:** Scalar values associated with spatial locations, used to determine component validity [S1].

**Steps:**
1.  **Initialize Dynamic Field:** Obtain a dynamic field representation [S1]. For Neural Groundplans, this involves conditioning a self-supervised NeRF on ground-aligned 2D feature grids trained from multi-view videos [S1].
2.  **Compute Cumulative Density:** Calculate cumulative density values for the dynamic field [S1].
3.  **Connected-Component Labeling:** Apply traditional connected-component labeling in the feature space, considering the cumulative density values to identify distinct clusters [S1].
4.  **Identify Objects:** Each connected component is identified as an individual object [S1].
5.  **Compute Bounding Boxes:** For each connected component, compute the smallest box enclosing it to result in a 3D bounding box for every detected object [S1].

**Parameters:**
*   Density threshold for component labeling: Not given in the sources [S1].
*   CNN architecture for feature disentanglement: Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** The accuracy of bounding boxes depends on the granularity of the connected-component labeling in feature space [G].
*   **Boundaries:** The method assumes that objects can be separated by distinct clusters in the feature space [G]. Overlapping features may lead to merged components [G].
*   **Degenerate Input:** If the dynamic field does not exhibit clear feature separation, connected-component labeling may fail to identify distinct objects [G].

## Subtopics

### Neural Groundplans
A method that disentangles static and dynamic features by processing ground-aligned 2D feature grids through a 2D CNN [S1]. It conditions a self-supervised NeRF on these grids, which are trained from multi-view videos [S1]. This approach achieves clear disentanglement of static and dynamic representations [S1].

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources [S1].
**Measured Performance:** Not given in the sources [S1].
**Scaling:** Not given in the sources [S1].
**Strengths and Limitations:** The method provides unsupervised object-centric 3D representations and disentangles static/dynamic features [S1]. Limitations include reliance on connected-component labeling, which may struggle with complex feature overlaps [G], and the need for multi-view video training data for Neural Groundplans [S1].
**When to Use:** Use when unsupervised object detection and static/dynamic disentanglement are required from multi-view data [G].
**When Not to Use:** Avoid when semantic segmentation labels are available (supervised methods may be more accurate) or when real-time inference on single views is required without pre-trained multi-view data [G].

## Background
Neural Groundplans and SUDS are techniques that use feature field clustering to derive object-centric 3D representations in an unsupervised manner [S1]. They are discussed in the context of semantically-aware Neural Radiance Fields for visual scene understanding [S1].

## Sources
[S1] Semantically-aware Neural Radiance Fields for Visual Scene Understanding: A Comprehensive Review, https://link.springer.com/article/10.1007/s11263-025-02663-5, fetched 2026-10-27
