# Absolute Position Node Encoding

Also called: Absolute position of nodes

## Overview
Absolute Position Node Encoding is a steganographic technique that embeds data into Sparse Voxel Directed Acyclic Graphs (SVDAG) by correlating a node's absolute memory address with the parity of its child node count [S1]. It sets itself apart from sibling methods by exploiting structural metadata (address bits and child counts) rather than appending unused pointers or modifying file-level layout gaps [S1].

## How it works
**Inputs and Outputs:**
- Input: A SVDAG data structure where nodes have defined absolute addresses in the addressing space and a known number of child nodes [S1].
- Output: A modified SVDAG where the relationship between node address bits and child node counts encodes a secret bitstream [S1].

**Data Structures:**
The SVDAG node layout is assumed to be consistent with the parent article [Extra Child Pointer Encoding](15412-extra-child-pointer-encoding.md). Each node $N$ has:
- An absolute address $A_N$ in the linear addressing space of the graph [S1].
- A child node mask or list defining the set of children $C_N = \{c_1, c_2, ..., c_k\}$ [S1].
- The size of the node $S_N$ in bits, typically ranging from 32 to 288 bits [S1].

**Steps:**
1. **Select Target Bit:** Choose a specific bit position $b$ in the absolute address $A_N$ of each node. The source cites the third least significant bit (bit index 2) as an example [S1]. Let $bit(A_N, b)$ be the value of this bit (0 or 1) [S1].
2. **Count Children:** Determine the parity of the number of valid child nodes $k$ for the current node $N$ [S1].
3. **Encode Rule:** Map even child counts to bit 0 and odd child counts to bit 1 [S1]. The encoder arranges or selects nodes so that the parity of $k$ correlates with the value of the chosen address bit to represent the secret bit [S1].
4. **Repeat:** Apply this to subsequent nodes in the addressing space to encode the bitstream [S1].

**Parameters:**
- **Bit Position:** Any bit in the address can be used. The third least significant bit is cited as an example [S1].
- **Node Size:** 32 to 288 bits [S1].

**Edge Cases and Pitfalls:**
- **Detection:** Analysis of irregularities in the addressing of nodes can identify the use of data hiding. Specifically, statistical deviations in the correlation between address bits and child node parities can reveal the payload [S1].
- **Capacity Limitation:** The method hides only one bit of information per node [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def encode_absolute_position(svdag_nodes, secret_bits):
    """
    Encodes secret_bits into the SVDAG by correlating child node count parity
    with a specific bit of the node's absolute address [S1].
    """
    bit_index = 2  # Example: third least significant bit [S1]
    bit_mask = 1 << bit_index
    encoded_bits = []
    for i, node in enumerate(svdag_nodes):
        if i >= len(secret_bits):
            break
        address = node.absolute_address
        target_bit = (address & bit_mask) >> bit_index
        child_count = len(node.children)
        parity = child_count % 2
        # Mapping: even child count -> 0, odd child count -> 1 [S1]
        encoded_bits.append(parity)
    return encoded_bits

def decode_absolute_position(svdag_nodes, num_bits):
    """
    Decodes secret bits from the SVDAG by reading child node count parity [S1].
    """
    bit_index = 2  # Example: third least significant bit [S1]
    bit_mask = 1 << bit_index
    secret_bits = []
    for i in range(num_bits):
        if i >= len(svdag_nodes):
            break
        node = svdag_nodes[i]
        address = node.absolute_address
        target_bit = (address & bit_mask) >> bit_index
        child_count = len(node.children)
        parity = child_count % 2
        # Even child count encodes 0, odd encodes 1 [S1]
        secret_bits.append(parity)
    return secret_bits
```

## Subtopics

### Relative Position Node Encoding
A variant that uses permutations of child node addresses and their relative positions to encode information [S1]. It sets itself apart by comparing addresses rather than using absolute values [S1].
- **Definition:** Encodes bits based on the relative ordering of child node addresses or parent-child address relationships [S1].
- **Steps:**
  1. Encode bit 0 if the address of the first child node is lower than the second child node, and bit 1 if higher, for child nodes of the same parent [S1].
  2. Encode bit 0 if the address of the parent node is lower than the child node, and bit 1 if the child node address is lower than the parent node address [S1].
- **Parameters:** Capacity is 0.347% to 3.125% of the node size in bits, hiding one bit per node (node size 32 to 288 bits) [S1].
- **Pitfalls:** Detection via analysis of irregularities in addressing of nodes [S1].

## Operating characteristics
- **Capacity:** Low. Hides one bit of information per node [S1]. The capacity ranges from 0.347% to 3.125% of the node size in bits, depending on the node size (32 to 288 bits) [S1].
- **Time Complexity:** Linear with respect to the number of nodes encoded, assuming constant-time address and child-count checks [G].
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Does not require modifying the node bit-field layout or appending extra pointers, preserving the standard node structure [S1].
- **Limitations:** Small capacity; vulnerable to statistical analysis of addressing irregularities [S1].
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Originated in the context of data hiding using domain-specific hierarchical data structures for geometry representation of voxelized three-dimensional scenes [S1]. The method was proposed as part of a study on SVDAG structures, exploring how structural features like node addresses and child relationships can be exploited for steganography [S1].

## Sources
[S1] ON DATA HIDING USING DOMAIN SPECIFIC HIERARCHICAL DATA STRUCTURE SVDAG FOR GEOMETRY REPRESENTATION OF VOXELIZED THREE-DIMENSIONAL SCENES, https://doi.org/10.15546/aeei-2019-0027, fetched 2026-10-26
