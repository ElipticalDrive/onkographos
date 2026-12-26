# Zero Tree Coding

Also called: Embedded Block Coding with Zero Trees, SPIHT, Set Splitting in Hierarchical Trees

## Overview
Zero Tree Coding is a progressive wavelet compression method that encodes the most significant bits of wavelet coefficients first, leveraging the spatial hierarchy of the transform [S1, S2]. It distinguishes itself from sibling methods by using a "zero tree" symbol to efficiently skip entire hierarchies of insignificant coefficients, making it particularly effective for distance-based thresholding where significant regions are spatially contiguous [S1, S2].

## How it works
**Inputs:** A set of wavelet coefficients $C$ organized in a hierarchical structure [S1, S2].
**Outputs:** A progressive bitstream [S1, S2].

**Data Structures:**
The coefficients are organized in a hierarchy based on subband ordering [S1, S2]. In 2D, this forms a quadtree-like structure; in 3D, an octree-like structure [S1, S2]. The hierarchy follows specific subband paths, such as the x-direction (subbands 1, 3, 5) and y-direction (subbands 2, 4) [S1, S2]. Each coefficient $c$ is tracked in one of two states: **Insignificant** (not yet determined to be significant) or **Significant** (determined to be significant in the current or a preceding traversal) [S1, S2].

**Definitions:**
A **zero tree** is a hierarchy of coefficients where every coefficient $c$ in the hierarchy satisfies $|c| \leq T$, where $T$ is the current significance threshold [S1, S2].

**Algorithm Steps:**
1. **Initialization:** Find the maximum absolute value $M$ among all wavelet coefficients. Set the initial threshold $T = M / 2$ [S1, S2].
2. **Traversal Loop:** While $T$ is greater than a minimum precision limit:
    a. **Zero Tree Check:** Traverse the coefficient hierarchy in a predefined order [S1, S2]. For each root of a hierarchy:
        i. Check if all coefficients in the hierarchy are insignificant with respect to $T$ (i.e., form a zero tree) [S1, S2].
        ii. If yes, encode a single "zero tree" symbol to inform the decoder that every coefficient in the hierarchy can be skipped at this stage [S1, S2].
        iii. If no, recursively traverse the children [S1, S2].
    b. **Leaf Processing:** For each leaf coefficient $c$ in the hierarchy:
        i. If $|c| \leq T$, it remains insignificant [S1, S2].
        ii. If $|c| > T$, it becomes significant. Encode a "significant" symbol, transmit the sign bit of $c$, and transmit its most significant bit (MSB) [S1, S2]. Add $c$ to the set of significant coefficients [S1, S2].
    c. **Refinement Pass:** For each coefficient $c$ already in the significant set, transmit one additional bit to its representation following this traversal [S1, S2].
    d. **Threshold Update:** Divide $T$ by two ($T \leftarrow T / 2$) [S1, S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Node:
    def __init__(self, coefficient_id=None, children=None):
        self.coefficient_id = coefficient_id
        self.children = children if children is not None else []
    def is_leaf(self):
        return self.coefficient_id is not None and len(self.children) == 0
    def get_coefficients(self):
        if self.is_leaf():
            return [self.coefficient_id]
        coeffs = []
        for child in self.children:
            coeffs.extend(child.get_coefficients())
        return coeffs

def zero_tree_coding(coefficients, hierarchy_roots):
    # coefficients: dict mapping coefficient_id -> float value
    # hierarchy_roots: list of root nodes for each hierarchy
    # state: dict mapping coefficient_id -> 'insignificant' or 'significant'
    
    state = {cid: 'insignificant' for cid in coefficients}
    
    max_val = max(abs(c) for c in coefficients.values())
    if max_val == 0:
        return []
    
    threshold = max_val / 2.0
    bitstream = []
    bit_pos = 0  # Tracks the current bit significance level
    
    while threshold > 0:
        # Main Pass: Sort and encode significant/insignificant
        for root in hierarchy_roots:
            encode_zero_tree(root, coefficients, state, threshold, bitstream)
            
        # Refinement Pass: Encode additional bits for significant coefficients
        for cid, val in coefficients.items():
            if state[cid] == 'significant':
                # Transmit the bit at the current threshold level
                bit = (abs(val) >> bit_pos) & 1
                bitstream.append(bit)
                
        threshold /= 2.0
        bit_pos += 1
        
    return bitstream

def encode_zero_tree(node, coefficients, state, threshold, bitstream):
    # Check if node is a leaf (single coefficient)
    if node.is_leaf():
        cid = node.coefficient_id
        if state[cid] == 'insignificant':
            if abs(coefficients[cid]) <= threshold:
                # Insignificant
                bitstream.append(0) # Symbol for insignificant
            else:
                # Significant
                bitstream.append(1) # Symbol for significant
                bitstream.append(1 if coefficients[cid] >= 0 else 0) # Sign bit
                bitstream.append(1) # MSB (since |c| > threshold)
                state[cid] = 'significant'
    else:
        # Check if entire subtree is a zero tree
        if is_zero_tree(node, coefficients, state, threshold):
            bitstream.append(0) # Symbol for zero tree
        else:
            # Recurse
            for child in node.children:
                encode_zero_tree(child, coefficients, state, threshold, bitstream)

def is_zero_tree(node, coefficients, state, threshold):
    # Returns True if all insignificant coefficients in the subtree are <= threshold
    for cid in node.get_coefficients():
        if state[cid] == 'insignificant':
            if abs(coefficients[cid]) > threshold:
                return False
    return True
```

**Parameters:**
- Initial Threshold $T_0 = \max(|c|) / 2$ [S1, S2].
- Threshold decay factor: 2 (halved each iteration) [S1, S2].

**Edge Cases:**
- If all coefficients are zero, the threshold remains zero or the loop terminates immediately [G].
- Precision limits: The loop continues until $T$ is smaller than the desired reconstruction precision [G].

## Operating characteristics
- **Complexity:** Not given in the sources.
- **Performance:** Efficiently compresses data with sparse significant coefficients. Particularly effective for distance-based thresholding where significant coefficients are spatially contiguous, allowing large zero trees to be skipped [S1, S2].
- **Strengths:** Progressive bitstream generation; efficient encoding of insignificant regions; simple implementation [S1, S2].
- **Limitations:** Performance depends on the decay property of the wavelet transform; less effective if child coefficients are not consistently smaller than parents [S1, S2].

## Background
Zero Tree Coding is applied in progressive surface compression and distance volume representations [S1, S2]. The algorithm relies on the observation that wavelet coefficients decay in magnitude at finer resolutions, meaning child coefficients are likely smaller than their parents [S1, S2].

## Sources
[S1] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409821/?q=volume data compression rendering, fetched 2026-10-28
[S2] Multiresolution Distance Volumes for Progressive Surface Compression, https://digital.library.unt.edu/ark:/67531/metadc1409942/?q=volume data compression rendering, fetched 2026-10-28
