# Hardware and Format Specific Compression


## Overview
Hardware and Format Specific Compression leverages specific data formats, hardware texture units, or proprietary file structures to achieve compression [G]. It is distinct from general entropy coding or sparse structures by relying on the semantic meaning of the data layout (e.g., RGB packing, specific escape markers) rather than statistical redundancy alone [G].

## Shared principles
All compression methods in this family share the mechanisms defined in [Compression](4-compression.md) [G].

## Subtopics

### [16-bit Floating Point Format for Spectra](1163-16-bit-floating-point-format-for-spectra.md)
This method defines a custom 16-bit floating point data type used to store the frequency domain spectrum of a volume during frequency-domain volume rendering. It solves the problem of excessive memory consumption associated with standard 64-bit double precision representations of spectral data, while maintaining sufficient numerical precision to avoid visible artifacts in the final rendered image. It is distinct from sibling methods like [Color Packing (RGBA)](5142-color-packing-rgba.md) and [ELSCINT1/PMSCT_RLE1 Delta Decoding](11897-elscint1-pmsct-rle1-delta-decoding.md).

### [Color Packing (RGBA)](5142-color-packing-rgba.md)
Color Packing (RGBA) compresses a 4-component floating-point color vector into a 4-byte unsigned integer array with 8-bit precision per channel. It serves as a basic quantization step for storing volumetric color data in formats compatible with standard 8-bit texture units or network transmission.

### [ELSCINT1/PMSCT_RLE1 Delta Decoding](11897-elscint1-pmsct-rle1-delta-decoding.md)
Decodes a custom Run-Length Encoding (RLE) and Delta compression byte stream used by ELSCINT1/PMSCT medical imaging devices into a sequence of 16-bit unsigned integers. It differs from standard RLE or Delta encoding by using specific escape markers (`0xa5` for RLE, `0x5a` for 16-bit delta values) and operating on a two-pass process (RLE expansion followed by delta reconstruction) to handle 16-bit pixel data compressed into a byte stream.

### RGB Channel Packing (VTC)
This variant packs three time steps of volumetric data into the Red, Green, and Blue channels of a 3D texture, then applies standard Video Texture Compression (VTC) algorithms designed for 3D-RGB data [S1]. This approach exploits temporal redundancy by treating time as a spatial dimension within the texture structure, allowing hardware-accelerated compression of time-varying volumes [G].

## Background
The concept of format-specific compression in volume rendering emerged alongside the need to transfer large volumetric datasets to GPUs with limited memory bandwidth and strict texture format requirements [G]. Early work by Nagayasu et al. [NIH08] demonstrated packing time steps into RGB channels for VTC compression [S1]. Other approaches, such as the ELSCINT1/PMSCT format, require custom decoding logic for legacy data [G]. The 16-bit spectral format addresses the precision needs of frequency-domain rendering [G].

## Sources
[S1] A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
