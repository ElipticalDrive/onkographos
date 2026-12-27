# Block Writer for SVO Serialization

Also called: BlockWriter class

## Overview
The Block Writer is a utility class that serializes Sparse Voxel Octree (SVO) nodes into a binary file format [S1, unofficial]. It solves the problem of persisting tree topology and leaf data by tracking the cumulative byte count and element count during the write process [S1, unofficial]. It differs from its siblings, such as [SVO Mask Mapping](5103-svo-mask-mapping.md) and [Texel-per-Node Octree Encoding](6861-texel-per-node-encoding.md), by providing the general stream interface and state management for the serialization operation rather than defining bit-level masks or specific data packing strategies [S1, unofficial].

## How it works
**Inputs and Outputs:**
* Input: An SVO node object to be serialized [S1, unofficial].
* Output: Binary data written to a stream, with internal state variables `byte_count` and `element_count` updated to reflect the serialized size [S1, unofficial].

**Data Structures:**
The class maintains two primary state variables:
1. `byte_count`: Tracks the total number of bytes written to the binary stream [S1, unofficial].
2. `element_count`: Tracks the number of elements written, calculated based on a constant block size [S1, unofficial].

**Parameters:**
* `Block::ELEMENT_SIZE`: A constant integer with a value of 4, used to calculate the element count [S1, unofficial].

**Steps:**
1. The writer receives a node via the `operator<<(node)` overload [S1, unofficial].
2. The node's data is written to the underlying binary stream [S1, unofficial].
3. The `byte_count` is incremented by the size of the written node data [S1, unofficial].
4. The `element_count` is updated based on `Block::ELEMENT_SIZE` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class BlockWriter:
    ELEMENT_SIZE = 4

    def __init__(self):
        self.byte_count = 0
        self.element_count = 0
        self.stream = []  # Abstract binary stream buffer

    def __lshift__(self, node):
        """Writes a single SVO node to the binary stream. Updates byte_count and element_count."""
        # Serialize node to bytes (exact layout not provided in sources)
        node_bytes = b''  # [G] Actual serialization logic depends on node structure
        self.stream.extend(node_bytes)
        
        self.byte_count += len(node_bytes)
        self.element_count = self.byte_count // self.ELEMENT_SIZE

    def get_byte_count(self):
        return self.byte_count

    def get_element_count(self):
        return self.element_count
```

**Edge Cases and Pitfalls:**
Not given in the sources [S1, unofficial].

## Subtopics

### [SVO Binary Serialization Format](5123-svo-binary-serialization-format.md)
Defines the complete file structure, including magic headers, versioning, and validation logic for the binary stream produced by the Block Writer. It differs from the Block Writer by handling file-level metadata and deserialization validation rather than just node-level writing.

### [WideNodeDescriptor Binary Layout](5156-widenodedescriptor-binary-layout.md)
Specifies the on-disk or in-memory layout for "wide" nodes, including topology and data offsets. It differs from the Block Writer by defining the specific binary packing of node descriptors rather than the general serialization stream management.

## Operating characteristics
* Time Complexity: Not given in the sources [S1, unofficial].
* Memory Complexity: Not given in the sources [S1, unofficial].
* Strengths and Limitations: Not given in the sources [S1, unofficial].
* When to use: Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] gabrielmuller/zazen, https://github.com/gabrielmuller/zazen, fetched 2026-10-26 (unofficial)
