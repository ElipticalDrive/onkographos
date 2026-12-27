# Morton Code Generation for Octrees

Also called: Morton key construction, Z-order curve encoding

## Overview
This method generates unique hierarchical spatial keys for octree cells by concatenating octant indices to a parent's key, enabling efficient neighbor and parent lookups without global sorting [S1, unofficial]. It differs from standard bit-interleaving Morton encoding by using a path-based concatenation scheme where the root key is 1, making parent retrieval a simple right-shift operation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: The parent key (integer) and the octant index (0–7) of a child node relative to its parent [S1, unofficial].
- Output: The Morton key (integer) of the child node [S1, unofficial].

**Data Structures:**
- **Key:** A single integer representing the path from the root to the current node [S1, unofficial].
- **Octant Index:** A 3-bit integer (0–7) representing the child's position within the parent's voxel [S1, unofficial].

**Steps:**
1. **Initialize Root:** Set the root node's key to 1 [S1, unofficial].
2. **Compute Child Key:** For any child node, compute its key by concatenating the parent's key with the 3-bit binary representation of the child's octant index [S1, unofficial].
3. **Bit Expansion:** Each level of the octree adds exactly 3 bits to the key length relative to the parent level [S1, unofficial].
4. **Parent Lookup:** To find the parent key of a cell with a given key, perform a bitwise right shift by 3 bits [S1, unofficial].

**Formulas:**
Let $k_{parent}$ be the parent's key and $o$ be the octant index (0–7) [S1, unofficial].
The child's key $k_{child}$ is:
$$ k_{child} = (k_{parent} \ll 3) \mid o $$
The parent key $k_{parent}$ from a child key $k_{child}$ is:
$$ k_{parent} = k_{child} \gg 3 $$

**Parameters:**
- **Root Key:** The initial key for the octree root is the integer 1 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_child_key(parent_key: int, octant_index: int) -> int:
    """
    Generates the Morton key for a child node in an octree.
    
    Args:
        parent_key: The integer key of the parent node.
        octant_index: The 3-bit index of the child (0-7).
        
    Returns:
        The integer key of the child node.
    """
    # Concatenate parent key with 3-bit octant index via bitwise shift and OR
    child_key = (parent_key << 3) | octant_index
    return child_key

def get_parent_key(child_key: int) -> int:
    """
    Retrieves the parent key from a child's Morton key.
    
    Args:
        child_key: The integer key of the child node.
        
    Returns:
        The integer key of the parent node.
    """
    # Right shift by 3 bits removes the last 3 bits (octant index)
    parent_key = child_key >> 3
    return parent_key
```

**Edge Cases and Pitfalls:**
- **Root Node:** The root has no parent. Attempting to get the parent of the root (key 1) yields 0, which is not a valid node key in this scheme [S1, unofficial].
- **Key Size:** Keys grow by 3 bits per level. For deep octrees, keys may exceed standard integer sizes (e.g., 64-bit), requiring arbitrary-precision integers or split-key representations [G].
- **Octant Index:** Must be strictly between 0 and 7. Values outside this range result in invalid keys [S1, unofficial].

## Subtopics

### [Edge-Octree Construction for Meta-Cell Adjacency](4701-edge-octree-construction-for-meta-cell-adjacency.md)
Constructs a hierarchical adjacency structure for cells across meta-cell boundaries by modifying spatial keys to embed meta-cell identity.

### [Octree Construction via Morton Codes](9758-octree-construction-via-morton-codes.md)
Builds a sparse octree from sorted level-0 nodes using Morton codes, establishing parent-child pointers and x-neighbor adjacency without global sorting.

## Operating characteristics
- **Time Complexity:** Key generation and parent lookup are $O(1)$ per node via bitwise operations [G].
- **Memory Complexity:** Keys are stored as integers, and memory usage scales with the number of nodes and the depth of the tree (key size) [S1, unofficial].
- **Strengths:** Simple bitwise implementation, efficient parent/child traversal, and avoids global sorting for hierarchical construction [S1, unofficial].
- **Limitations:** Not directly compatible with standard bit-interleaved Morton codes used in other spatial indexing methods [S1, unofficial]. Key size grows linearly with depth, potentially requiring large integer types [G].

## Background
The method adapts Morton codes (originally by Morton [1966]) to a recursive path-based concatenation scheme for identifying cells spatially and hierarchically within octree structures [S1, unofficial]. It was applied in the context of salt dome extraction from massive binary volumes [S1, unofficial].

## Sources
[S1] EXTRAÇÃO DE ISOSUPERFÍCIES DE DOMOS DE SAL EM VOLUMES BINÁRIOS MASSIVOS, https://doi.org/10.17771/pucrio.acad.51290, fetched 2026-10-26 (unofficial)
