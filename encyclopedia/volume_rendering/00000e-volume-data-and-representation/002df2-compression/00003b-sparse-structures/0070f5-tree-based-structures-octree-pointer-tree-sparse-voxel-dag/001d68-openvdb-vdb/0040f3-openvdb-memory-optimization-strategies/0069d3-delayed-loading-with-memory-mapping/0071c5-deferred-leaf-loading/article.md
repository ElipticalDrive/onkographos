# Deferred Leaf Loading

Also called: Out-of-core streaming with deferred leaf loading

## Overview
Deferred Leaf Loading is a memory optimization strategy for OpenVDB that delays the loading of compressed voxel data (`mLeafDAT`) from disk into RAM until the actual voxel values are required for computation [S1, unofficial]. It builds on [Delayed Loading with Memory Mapping](20437-delayed-loading-with-memory-mapping.md) by encoding file offsets directly into the tree structure, allowing the system to maintain grid topology in memory while keeping the bulk of the data on storage [S1, unofficial]. This approach significantly reduces the in-memory footprint, particularly for large volumes that are partially culled by the camera frustum or dominated by early ray termination [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An OpenVDB file mapped into virtual memory; a `Grid` object containing `LeafNodes`.
*   **Output:** A `LeafNode` instance where the data buffer (`mLeafDAT`) is populated on demand.

**Data Structures:**
*   **LeafNode:** Contains a pointer to the data buffer (`mLeafDAT`) and a flags field (`mFlags`) [S1, unofficial].
*   **mFlags:** Encodes the state of the leaf node, including whether it is bit-mask compressed, Zip compressed, bit quantized, or out-of-core [S1, unofficial].
*   **File Offsets:** Stored within the `LeafNode` structure to locate the compressed data block in the memory-mapped file [S1, unofficial].

**Steps:**
1.  **Initialization:** When a `LeafNode` is created, its `mLeafDAT` pointer is initialized to `None` and `mFlags` is set to indicate the out-of-core state [S1, unofficial].
2.  **Offset Encoding:** During file loading, the byte offset of each leaf's compressed data within the memory-mapped file is stored in the `LeafNode` [S1, unofficial].
3.  **Access Request:** When a rendering or simulation step requires voxel values, the algorithm requests access to a specific `LeafNode` [S1, unofficial].
4.  **Deferred Load:** If `mLeafDAT` is `None`, the system reads the compressed data from the memory-mapped file at the stored offset [S1, unofficial].
5.  **Decompression:** The compressed data is decompressed into the `mLeafDAT` buffer based on the state encoded in `mFlags` [S1, unofficial].
6.  **Computation:** The voxel values are accessed from the now-loaded `mLeafDAT` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
FLAG_BITMASK = 0x1
FLAG_ZIP = 0x2
FLAG_QUANTIZED = 0x4
FLAG_OUT_OF_CORE = 0x8

def decompress_bitmask(data):
    # Implements bit-mask decompression algorithm [G]
    return data

def decompress_zip(data):
    # Implements DEFLATE/Zip decompression algorithm [G]
    return data

def decompress_quantized(data):
    # Implements bit-quantization decompression algorithm [G]
    return data

class LeafNode:
    def __init__(self, file_offset, flags):
        self.file_offset = file_offset
        self.flags = flags
        self.mLeafDAT = None

    def get_value(self, index):
        if self.mLeafDAT is None:
            compressed_data = self._read_from_mapped_file(self.file_offset)
            if self.flags & FLAG_BITMASK:
                self.mLeafDAT = decompress_bitmask(compressed_data)
            elif self.flags & FLAG_ZIP:
                self.mLeafDAT = decompress_zip(compressed_data)
            elif self.flags & FLAG_QUANTIZED:
                self.mLeafDAT = decompress_quantized(compressed_data)
            self.flags &= ~FLAG_OUT_OF_CORE
        return self.mLeafDAT[index]

    def _read_from_mapped_file(self, offset):
        # Simulates reading from a memory-mapped file region [G]
        return b""
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Demand-Driven Sparse Voxel Streaming](24559-demand-driven-sparse-voxel-streaming.md)
Extends deferred loading by adding frame-by-frame asynchronous streaming based on pixel-level visibility, enabling terabyte-scale worlds on consumer hardware.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Significantly reduced in-memory footprint [S1, unofficial].
*   **Performance:** Especially useful for large volumes culled by the camera frustum or early ray termination [S1, unofficial].
*   **Strengths:** Enables rendering of very large volumes on hardware with limited RAM [S1, unofficial].
*   **Limitations:** Not given in the sources.

## Background
This technique is part of the OpenVDB (VDB) memory optimization strategies, introduced in the "VDB: High-Resolution Sparse Volumes with Dynamic Topology" paper [S1, unofficial].

## Sources
[S1] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
