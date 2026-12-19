# Custom Hardware Units

Also called: Special-purpose hardware

## Overview
Custom Hardware Units are specialized, non-standard graphics hardware architectures designed to perform volume rendering tasks using dedicated processing elements rather than general-purpose processors [S1, unofficial]. They address the need for high-speed volume visualization by offloading computations like resampling, shading, and compositing to fixed-function or reconfigurable hardware blocks [G]. Unlike software-based approaches or standard GPU pipelines, these systems achieve high throughput through highly regular, parallel computation, though they typically require significant development effort and are tailored to specific rendering algorithms [G].

## Shared principles
This family inherits the shared principles of [Hardware-Accelerated Volume Rendering](5616-hardware-accelerated-volume-rendering.md).

## Subtopics

### [Hardware-based Geometry Unit Resampling](3139-hardware-based-geometry-unit-resampling.md)
Implements the geometry processing stage of the VIRIM pipeline, handling perspective, gradients, and resampling. Solves the 80% computation bottleneck of geometry operations by offloading to hardware. Uses backward mapping and precalculated interpolation weights. Choose when high-throughput geometry processing is needed.

### [Hardware-based Direct Volume Ray Casting](5442-hardware-based-direct-volume-ray-casting.md)
Uses programmable DSPs for ray casting and shading. Decouples geometric resampling from flexible shading, prioritizing image quality over raw throughput. Relies on bus-mediated transfer of pre-computed samples. Choose when illumination flexibility (e.g., shadows) is required.

### [Custom Hardware Rendering](5746-custom-hardware-rendering.md)
Direct volume rendering via dedicated, non-standard hardware. Achieves interactive frame rates through fixed-function computation but has high development costs. Choose for regular datasets requiring maximum throughput.

### [ATLANTIS FPGA Volume Rendering Architecture](16510-atlantis-fpga-volume-rendering-architecture.md)
Uses FPGAs to implement special-purpose processors for distinct pipeline stages. Reconfigures logic on-the-fly to minimize footprint and maximize throughput. Integrates with a RISC processor via CompactPCI. Choose when reconfigurability and tight integration with a RISC processor are needed.

### Physician's Workstation (VDP)
An early special-purpose volume visualization system proposing real-time medical volume viewing using a custom hardware accelerator called the Voxel Display Processor (VDP), a set of parallel processing elements [S1, unofficial]. A $64^3$ prototype generated 16 arbitrary projections each second by implementing depth-only-shading [S1, unofficial].

## Background
The earliest proposed volume visualization system was the "Physician's Workstation," which proposed real-time medical volume viewing using a custom hardware accelerator [S1, unofficial]. The Voxel Display Processor (VDP) was a set of parallel processing elements [S1, unofficial]. Another system which presented a scalable method was the SCOPE architecture, also implementing the depth-only shading scheme [S1, unofficial]. The VOGUE architecture was developed at the University of Tübingen, Germany, implementing the conventional volume rendering ray casting pipeline [S1, unofficial]. The design of VERVE (Voxel Engine for Real-time Visualization and Examination) was reconsidered in the context of a low cost PCI coprocessor board [S1, unofficial].

## Sources
[S1] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
