# Query-Driven Visualization


## Overview
Query-Driven Visualization (QDV) integrates database technologies with visualization strategies to address the increasing size and complexity of scientific datasets [S2, unofficial]. It uses user-specified selection queries to identify spatial regions of interest, thereby reducing the data subset required for efficient analysis and visualization [S2, unofficial]. QDV is considered a special kind of on-demand processing where selection is the main means to reduce the amount of data that needs to be processed [S1].

## Shared principles

## Subtopics

### DEX Framework
A QDV implementation focusing on scientific visualization of large datasets using bitmap indexing for rapid data querying [S1]. Chosen when interactive exploration of high-dimensional data is required [S2, unofficial].

### ConnectomeExplorer
A framework implementing visual queries on a large-scale, visualization-driven system for neuroscience [S1]. Chosen to analyze connectivity between individual neurons in electron microscopy volumes [S1].

### Sliding Thin Slab Visualization
A method to limit the amount of data needed for any current view by restricting rendering to a thin slab that slides through the dataset [S1]. Chosen when computational load must be reduced for large volumes [S1].

### Stylized Volume Visualization of Streamed Sonar Data
A system for instantaneous volume visualization of streamed scans from 2D sonars without prior resampling to a voxel grid [S3, unofficial]. The volume is formed by storing the most recent scans, transforming each to view-space, and slicing their bounding box with view-aligned planes [S3, unofficial]. Each slicing plane is reconstructed from the underlying scans and directly used for slice-based volume rendering [S3, unofficial]. A low frequency illumination model enhances depth perception of noisy acoustic measurements, and temporal outlines intuitively communicate the time dimension visualized as 3D volumes alongside 2D data [S3, unofficial].

## Background
The concept of Query-Driven Visualization was first presented by Stockinger et al., who demonstrated the coupling of visualization with high-performance query technology [S2, unofficial]. The term "dynamic queries" was introduced by Shneiderman, providing an introduction to visual analysis and information seeking [S1]. Prominent techniques in this field include dynamic queries [AWS92], high-dimensional brushing and linking [MW95], and interactive visual queries [DKR97] [S1]. The DEX framework utilizes bitmap indexing to enable rapid querying of large datasets [S1]. In the context of volume rendering, QDV approaches have been introduced in neuroscience to analyze neuron connectivity in electron microscopy volumes [S1].

## Sources
[S1] State-of-the-Art in GPU-Based Large-Scale Volume Visualization, https://vcg.seas.harvard.edu/publications/20150513-stateof-the-art-in-gpu-based-large-scale-volume-visualization/paper, fetched 2026-10-24
[S2] Scientific visualization techniques for volume fraction data and function fields, https://escholarship.org/uc/item/41x9x1gm, fetched 2026-10-27 (unofficial)
[S3] Publications – Visualization Research Group, https://vis.uib.no/publications/Solteszova12Stylized/, fetched 2026-10-28 (unofficial)
