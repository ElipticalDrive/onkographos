# Data Layout and Storage
## Overview
Data Layout and Storage defines the memory organization, serialization, and buffer management strategies for 3D Gaussian primitives in rendering engines [G]. It solves the problem of efficiently transferring per-primitive attributes from high-level scene objects to GPU-ready buffers for rendering and optimization [G].

## Shared principles
The family shares the following mechanisms for managing $N$ Gaussian splats:
1. **Structure-of-Arrays (SoA):** Attributes are stored in separate, contiguous flat arrays (e.g., `FloatBuffer`) rather than an Array-of-Structs (AoS) [G].
2. **Log-Scale Storage:** Scales are stored internally in log-space [S1, unofficial]. When writing to buffers, linear values are converted to log-space via $\log(s)$ [S1, unofficial]. When reading for rendering or optimization, log-space values are converted to linear via $\exp(s)$ [S1, unofficial]. Linear scale is recovered from stored log-scale: $s_{linear} = \exp(s_{log})$ [S1, unofficial]. A minimum epsilon floor must be applied before taking the logarithm to prevent numerical underflow when scales are near zero [G].
3. **Quaternion Ordering:** Rotations are stored as 4-component quaternions in scalar-last order $(x, y, z, w)$ [S1, unofficial]. Quaternions must be normalized to unit length after optimization steps [G].
4. **Dynamic Buffer Growth:** Buffers are pre-allocated with a capacity $C$ [G]. If the number of splats $N$ exceeds $C$, buffers are grown to ensure amortized constant time for appends [G]. The growth logic typically sets the next capacity $C_{next}$ as:
$$ C_{next} = \max(C_{req}, \max(4096, C_{curr} \times 2)) $$
[G].
5. **Spherical Harmonics (SH) Indexing:** SH coefficients are stored in a flat buffer [G]. For degree $L$, the number of coefficients per channel is $D$ [G]. The standard indexing for a splat $i$, coefficient $d$, and RGB channel $c$ is:
$$ \text{index} = (i \times D + d) \times 3 + c $$
[S1, unofficial], where $i \in \{0, \dots, N-1\}$, $d \in \{0, \dots, D-1\}$, and $c \in \{0, 1, 2\}$ [S1, unofficial].

## Subtopics

### [Splat Data Buffer Layout](5568-splat-data-buffer-layout.md)
[Splat Data Buffer Layout](5568-splat-data-buffer-layout.md) defines the memory layout for storing $N$ 3D Gaussian splats as a collection of contiguous, homogeneous arrays. It solves the problem of efficiently transferring per-primitive attributes from high-level scene objects to GPU-ready buffers for rendering and optimization. It builds on the shared principles of the parent family [6235-data-layout-and-storage.md].

### [Spherical Harmonics Coefficient Layout](5570-spherical-harmonics-coefficient-layout.md)
[Spherical Harmonics Coefficient Layout](5570-spherical-harmonics-coefficient-layout.md) defines the memory organization for Spherical Harmonics (SH) coefficients in 3D Gaussian Splatting, storing per-splat color variation data in a contiguous `FloatBuffer`. It groups data by splat index, then coefficient index, then spatial dimension (x, y, z), optimizing for sequential coefficient retrieval during rendering.

### [Covariance Splat Reading](6840-covariance-splat-reading.md)
[Covariance Splat Reading](6840-covariance-splat-reading.md) decodes a single 3D Gaussian Splat from two `usampler2DArray` textures into a `CovSplat` struct. It differs from raw buffer layouts by packing covariance matrix components (derived from scale and quaternion rotation) into texture texels, requiring a specific unpacking routine to reconstruct the diagonal and off-diagonal elements.

### [Dynamic Gaussian Splatting Scene Management](6907-dynamic-gaussian-splatting-scene-management.md)
[Dynamic Gaussian Splatting Scene Management](6907-dynamic-gaussian-splatting-scene-management.md) handles the lifecycle of 3D Gaussian primitives in a rendering engine, enabling real-time scene updates by queuing and draining incoming Gaussian batches to the GPU renderer. It solves the problem of static scene loading by allowing continuous, batched additions of splats without full re-initialization, while managing device memory growth and camera parameter synchronization. It differs from static loading methods by maintaining a mutable, capacity-grown device buffer that supports incremental appends and global scale modifications during runtime.

### [WASM Data Packing](7761-wasm-data-packing.md)
[WASM Data Packing](7761-wasm-data-packing.md) is a method for managing WebAssembly memory allocation and data packing for 3D Gaussian splat attributes to prepare them for GPU upload or WASM-side processing. It differs from standard CPU-side buffer management by handling the serialization of JavaScript objects into contiguous typed arrays within the WebAssembly linear memory heap, ensuring efficient binary transfer to the GPU or internal WASM computations.

### Log-Scale Storage
Scales are stored internally in log-space [S1, unofficial]. When writing to buffers, linear values are converted to log-space via $\log(s)$ [S1, unofficial]. When reading for rendering or optimization, log-space values are converted to linear via $\exp(s)$ [S1, unofficial]. Linear scale is recovered from stored log-scale: $s_{linear} = \exp(s_{log})$ [S1, unofficial]. Conversion from linear buffer to log-scale object storage is performed during initialization [S1, unofficial].

### Rotation Quaternion Ordering
Rotations are stored as 4-component quaternions in scalar-last order $(x, y, z, w)$ within a FloatBuffer of size $N \times 4$ [S1, unofficial]. For each splat $i$, the quaternion components are written sequentially to indices $i \times 4 + 0$ through $i \times 4 + 3$ [S1, unofficial].

### GaussianSplatWorld v2 Format
GaussianSplatWorld v2 is a file format for storing HLOD Gaussian splat worlds, extending v1 with HLOD flags, extended headers, and strict bounds validation rules [S2, unofficial]. The header's world AABB must enclose the root node's world AABB [S2, unofficial]. During load, validate header bounds: refuse if non-finite, negative size, or failing to enclose the root's world AABB [S2, unofficial]. Perform bounds validation using double precision to avoid floating-point edge cases [S2, unofficial]. The world importer version is 4 (3 handles v1->v2 bake, 4 handles header-bounds rule); PLY/SPZ importer versions remain unchanged from v1 [S2, unofficial]. The header contains an 80-byte extension block [S2, unofficial]. Each node/instance record is exactly 128 bytes [S2, unofficial]. Data is organized into bounded, non-overlapping sections [S2, unofficial]. Disjoint noncanonical ordering is permitted in the file layout [S2, unofficial]. Malformed headers containing NaN, infinite position/size, negative size, zero size, half extent, disjoint bounds, one float ULP inside the root's low edge, or widened positive controls must be rejected or handled safely [S2, unofficial].

## Background
The data layout strategies described herein are derived from implementations in open-source Gaussian Splatting engines and file format specifications [G]. The Structure-of-Arrays approach and log-scale storage are standard in GPU-accelerated renderers to minimize memory bandwidth and improve numerical stability [G]. The GaussianSplatWorld v2 format specification originates from HLOD (Hierarchical Level of Detail) extensions for large-scale scene management [S2, unofficial].

## Sources
[S1] JSplat, https://github.com/javagl/JSplat, fetched 2026-10-30 (unofficial)
[S2] gaussian_splatting: HLOD S1a: .gsplatworld v2 node table and the world-aligned octree bake (Refs #1131), https://github.com/klausi3D/godotGS/pull/1149, fetched 2026-10-27 (unofficial)
