# Query-Driven Visualization


## Overview
Query-Driven Visualization (QDV) integrates database technologies with visualization strategies to address the increasing size and complexity of scientific datasets [S2, unofficial]. It uses user-specified selection queries to identify spatial regions of interest, thereby reducing the data subset required for efficient analysis and visualization [S2, unofficial]. Unlike general out-of-core methods that manage memory hierarchy, QDV focuses on semantic reduction: selection is used as the main means to reduce the amount of data that needs to be processed [S1].

## Shared principles
This family shares the core mechanisms of [Out-of-core, streaming and distributed data](8-out-of-core-streaming-and-distributed-data.md). Specifically, QDV relies on the **Decomposition Strategy** to partition data into queryable units and **Work Assignment** to process only the subsets identified by the query. The **Compositing Order** must be preserved for the selected subsets to ensure correct alpha compositing, while **Communication Overhead** is minimized by transferring only the relevant data subsets rather than the entire volume [G].

## Subtopics

### DEX Framework
The DEX framework is a prominent implementation of QDV that focuses on the query-driven scientific visualization of large datasets [S1]. It utilizes bitmap indexing to enable the rapid querying of data within the DEX architecture [S1]. This approach allows for the efficient extraction of function field features, such as golf courses, water bodies, and pollution areas, from hyperspectral and air quality simulation data [S2, unofficial].

### ConnectomeExplorer
ConnectomeExplorer is a framework that implements visual queries on top of a large-scale, visualization-driven system [S1]. It is designed for the context of neuroscience, specifically to analyze the connectivity between individual neurons within electron microscopy volumes [S1]. This application demonstrates the use of QDV for high-dimensional brushing and linking to explore complex structural data [S1].

### Sliding Thin Slab Visualization
Sliding Thin Slab (STS) visualization is a method designed to limit the amount of data needed for any current view [S1]. Introduced by Turlington et al., this technique restricts the rendering volume to a thin slab that slides through the dataset, thereby reducing computational load [S1].

### Stylized Volume Visualization of Streamed Sonar Data
#### Definition
A system for the instantaneous volume visualization of streamed scans from 2D sonars without prior resampling to a voxel grid [S3, unofficial].

#### Steps
1. The volume is formed by a set of the most recent scans which are being stored [S3, unofficial].
2. Each scan is transformed using its associated transformations into the view-space [S3, unofficial].
3. The bounding box of each transformed scan is sliced by view-aligned planes [S3, unofficial].
4. Each slicing plane is reconstructed from the underlying scans and directly used for slice-based volume rendering [S3, unofficial].
5. A low frequency illumination model is integrated to enhance the depth perception of noisy acoustic measurements [S3, unofficial].
6. Temporal outlines are introduced to intuitively communicate the temporal dimension, which is visualized as 3D volumes alongside 2D data [S3, unofficial].

## Background
The concept of Query-Driven Visualization was first presented by Stockinger et al., who demonstrated the coupling of visualization with high-performance query technology [S2, unofficial]. The term "dynamic queries" was introduced by Shneiderman, providing an introduction to visual analysis and information seeking [S1]. Prominent techniques in this field include dynamic queries [AWS92], high-dimensional brushing and linking [MW95], and interactive visual queries [DKR97] [S1]. The DEX framework utilizes bitmap indexing to enable rapid querying of large datasets [S1]. In the context of volume rendering, QDV approaches have been introduced in neuroscience to analyze neuron connectivity in electron microscopy volumes [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Scientific visualization techniques for volume fraction data and function fields, https://escholarship.org/uc/item/41x9x1gm, fetched 2026-10-27 (unofficial)
[S3] Publications – Visualization Research Group, https://vis.uib.no/publications/Solteszova12Stylized/, fetched 2026-10-28 (unofficial)
