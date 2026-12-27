# Slice-by-slice processing
## Overview
Slice-by-slice processing reorders ray casting computation to process volume data one horizontal slice (or slab) at a time, rather than marching along individual rays from the camera [G]. It solves the memory bottleneck of traditional ray casting by ensuring that only the necessary volume data for the current slice is loaded into memory, making it suitable for large datasets that exceed available RAM [G]. Unlike [Texture slicing](25-texture-slicing.md), which rasterizes proxy geometry to leverage hardware blending, some variants perform explicit ray marching and compositing in software, maintaining precise control over the integration order and sample values [G].

## Shared principles
The slice-by-slice family shares the following mechanism, terms, and mathematical foundations:

1.  **Slab Definition:** The volume is divided into a series of parallel slabs (slices) along a principal axis (typically Z or depth) [G]. These slabs are defined by the volume's bounding box and a chosen step size [G].
2.  **Data Locality:** The core algorithm iterates through slabs sequentially [G]. For each slab, the relevant volume data is loaded into memory [G]. Rays are processed only while they intersect the current slab [G].
3.  **Ray State Management:** Rays maintain state (position, accumulator, etc.) and are organized into queues associated with the slabs they currently occupy [G]. When a ray exits the current slab, it is moved to the queue of the next slab it will intersect [G].
4.  **Compositing:** Samples are accumulated using front-to-back or back-to-front blending equations, either in software or via hardware blending [G]. The standard blending equation is:
    $$ C_{dest} = C_{src} \cdot A_{src} + C_{dest} \cdot (1 - A_{src}) $$
    where $C_{src}$ and $A_{src}$ are the color and opacity from the sample, and $C_{dest}$ is the current accumulated color [G].

## Subtopics

### [VolumePro Ray-Casting with Slice-by-Slice Processing](1865-volumepro-ray-casting-with-slice-by-slice-processing.md)
A specialized hardware architecture that combines object-space ray-casting with parallel slice-by-slice processing. It solves the performance bottleneck of traditional ray-casting by reading each voxel exactly once per frame and recirculating data through a pipelined ASIC. Unlike texture-mapping approaches, it supports real-time gradient estimation and per-sample Phong illumination. It builds on the Shear-warp method to ensure uniform data access.

### [Slice-by-Slice Backprojection](13591-slice-by-slice-backprojection.md)
Reorganizes the backprojection integral into a single sweep through the volume, processing it one horizontal slice at a time. It is designed for cloud-like volumes illuminated by parallel light rays, such as sunlight. It builds on [Texture slicing](25-texture-slicing.md) by reordering the computation to march rays through the volume slice-by-slice.

### [Slice-by-Slice Ray Tracing](22901-slice-by-slice-ray-tracing.md)
An object-order volume rendering algorithm that inverts the standard ray-tracing loop to be driven by data locality rather than ray traversal. It solves the memory bottleneck of random-access ray casting by loading only the necessary volume slices (slabs) into memory at any given time, making it suitable for large datasets that exceed available RAM. Unlike [Texture slicing](25-texture-slicing.md), which rasterizes proxy geometry to leverage hardware blending, this method performs explicit ray marching and compositing in software, maintaining precise control over the integration order and sample values.

## Background
Not given in the sources.

## Sources
Not given in the sources.
