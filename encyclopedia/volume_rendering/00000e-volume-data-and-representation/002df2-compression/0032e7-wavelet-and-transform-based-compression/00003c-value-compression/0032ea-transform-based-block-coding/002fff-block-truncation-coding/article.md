# Block Truncation Coding
Also called: BTC, ETC2
## Overview
Block Truncation Coding (BTC) is a transform-based block coding method. Adaptations of BTC support hardware-accelerated random access, specifically texture compression using invalid combinations (e.g., ETC2) and 3D extensions (e.g., VTC) [S1]. Compressed representations address limited memory bandwidth for real-time rendering of time-varying volumetric datasets [S1]. Unlike sibling methods that rely on entropy coding or learned transforms, BTC variants prioritize direct hardware decoding for random access [S1].
## How it works
**Inputs and outputs:** Not given in the sources. [G]
**Data structures:** Not given in the sources. [G]
**Steps:** Not given in the sources. [G]
**Formulas:** Not given in the sources. [G]
**Parameters:** Not given in the sources. [G]
**Edge cases and pitfalls:** Not given in the sources. [G]
**Pseudocode:** Not given in the sources. [G]
## Subtopics

### [Neural Texture Compression (BCF1 Variants)](16542-neural-texture-compression-bcf1-variants.md)
Neural Texture Compression (BCF1) is a method for compressing physically-based rendering (PBR) texture sets by storing latent features in BC1 format and decoding them using a Multi-Layer Perceptron (MLP) accelerated by hardware cooperative vectors. It solves the storage and memory bandwidth bottleneck of high-resolution PBR assets by leveraging existing block compression hardware for random access while using neural inference to reconstruct high-dimensional material properties. Unlike its sibling [Block Truncation Coding](6187-block-truncation-coding.md) which supports general hardware accelerated random access, BCF1 specifically targets PBR texture sets and uses low dynamic range (LDR) BC1 compression instead of high dynamic range (HDR) BC6, allowing for higher compression ratios or improved quality at the same footprint.

## Operating characteristics
- **Time and memory complexity:** Not given in the sources. [G]
- **Measured performance:** Not given in the sources. [G]
- **Scaling:** Not given in the sources. [G]
- **Strengths and limitations:** Supports hardware accelerated random access via adaptations like ETC2 and VTC [S1]. Addresses limited memory bandwidth for real-time rendering of time-varying volumetric datasets [S1].
- **When to use it and when not:** Not given in the sources. [G]
## Background
BTC has been adapted for volume rendering in the context of hardware-accelerated texture compression standards such as ETC2 and VTC [S1]. ETC2 specifically uses invalid combinations to support hardware accelerated random access [S1]. VTC serves as a 3D extension of S3TC [S1]. Additional adaptations handle segmented datasets by quantizing small blocks to one or two components, encoding the block type and splitting plane [S1].
## Sources
[S1] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
