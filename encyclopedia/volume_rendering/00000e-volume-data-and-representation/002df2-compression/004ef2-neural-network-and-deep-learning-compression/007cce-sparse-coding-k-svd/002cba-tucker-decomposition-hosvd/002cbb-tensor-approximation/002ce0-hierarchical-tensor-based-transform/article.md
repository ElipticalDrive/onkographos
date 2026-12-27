# Hierarchical Tensor-based Transform

Also called: Recursive tensor partitioning, Wu hierarchical tensor

## Overview
The Hierarchical Tensor-based Transform is a compression method for volume data that recursively partitions the input domain into smaller blocks, defining a truncated tensor-product basis for each block [S1][S2]. It differs from standard tensor approximations by representing the original tensor as a summation of incomplete tensor approximations across multiple resolution levels, where tensors at each level are subdivided into residual tensors passed from higher levels [S1][S2].

## How it works
**Inputs:** A 3D volume dataset represented as a tensor $\mathcal{V}$ [S1][S2].
**Outputs:** A set of hierarchical coefficients and basis definitions for each block in the partition [S1][S2].

**Data Structures:**
The method relies on a recursive partitioning structure [S1][S2]. For each block $B$ at level $l$:
1. **Basis:** A truncated tensor-product basis is defined for the block [S1][S2].
2. **Residual:** A residual tensor $\mathcal{R}_l$ containing the error passed from the parent block at level $l-1$ [S1][S2].

**Steps:**
1. **Partition:** Recursively divide the entire domain of the input volume into smaller blocks [S1][S2].
2. **Basis Definition:** For each block, define a truncated tensor-product basis [S1][S2].
3. **Residual Propagation:**
    * Start with the full volume tensor $\mathcal{V}$ as the initial residual $\mathcal{R}_0$ at the root level [S1][S2].
    * For each level $l$ from 0 to $L-1$:
        a. For each block $B$ at level $l$:
            i. Compute the incomplete tensor approximation of the current residual $\mathcal{R}_l$ restricted to block $B$ using the truncated tensor-product basis defined for $B$ [S1][S2].
            ii. Store the approximation coefficients and basis vectors [G].
            iii. Compute the new residual for the children blocks (level $l+1$) as the difference between the parent residual and the approximation [S1][S2]. This residual is passed down to the next level [S1][S2].
4. **Final Level:** At the deepest level, the residual is either stored directly or approximated with the finest available basis [G].

**Formula:**
The original tensor $\mathcal{V}$ is represented as the summation of incomplete tensor approximations at multiple levels [S1][S2]:
$$\mathcal{V} = \sum_{l=0}^{L} \mathcal{A}_l$$
where $\mathcal{A}_l$ is the approximation at level $l$. The exact mathematical formulation for the residual update is not given in the sources [S1][S2].

**Parameters:**
* **Partition Depth:** The number of recursive levels. Not given in the sources.
* **Truncation Rank:** The number of basis vectors retained per block. Not given in the sources.

**Edge Cases and Pitfalls:**
* **Boundary Effects:** When partitioning, care must be taken to handle voxel boundaries consistently, especially if the basis functions are not localized to the block [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_tensor_transform(volume_tensor, partition_tree, max_rank):
    """
    volume_tensor: The input 3D volume data as a tensor.
    partition_tree: A structure defining the recursive block partition.
    max_rank: The maximum rank for the truncated tensor-product basis.
    
    Returns:
    coefficients: A dictionary mapping block IDs to their approximation coefficients.
    bases: A dictionary mapping block IDs to their basis vectors.
    """
    coefficients = {}
    bases = {}
    
    # Initial residual is the full volume
    residuals = {partition_tree.root: volume_tensor}
    
    # Iterate through levels of the partition tree
    for level in partition_tree.levels:
        next_residuals = {}
        
        for block in level.blocks:
            # Get the residual tensor for this block from the parent level
            residual_tensor = residuals.get(block.id)
            
            if residual_tensor is None:
                continue
                
            # Define truncated tensor-product basis for this block
            # The exact method for basis computation is not given in the sources [S1][S2]
            basis_vectors = None # [G] Standard tensor basis computation (e.g., SVD/PCA)
            
            # Compute the incomplete tensor approximation of the residual restricted to the block
            # The exact approximation formula is not given in the sources [S1][S2]
            coeffs = None # [G] Projection of residual onto the truncated basis
            
            # Store results
            coefficients[block.id] = coeffs
            bases[block.id] = basis_vectors
            
            # Compute the new residual for the children blocks
            # The exact residual update formula is not given in the sources [S1][S2]
            approx_tensor = reconstruct_approximation(coeffs, basis_vectors) # [G]
            child_residual = residual_tensor - approx_tensor
            
            # Pass residual to children if they exist
            if block.has_children:
                for child in block.children:
                    next_residuals[child.id] = child_residual
            else:
                # Leaf node: residual is final error
                pass
                
        residuals = next_residuals
        
    return coefficients, bases
```

## Subtopics

### Tensor Basis Expansion
A method to express a second-order tensor $\mathbf{D}$ as a linear combination of tensor products of basis vectors, forming a dyadic [S3, unofficial]. It treats tensors as elements of a nine-dimensional vector space [S3, unofficial]. A third-order tensor $\mathcal{A}$ is expressed as a linear combination of tensor products of triples of basis vectors: $\mathcal{A} = A_{ijk}(\mathbf{b}_i \otimes \mathbf{b}_j \otimes \mathbf{b}_k)$ [S3, unofficial]. The tensor $\mathbf{D}$ is expanded as $\mathbf{D} = D_{ij}(\mathbf{b}_i \otimes \mathbf{b}_j)$, where $D_{ij} = \mathbf{b}_i \cdot \mathbf{D}\mathbf{b}_j$ are the matrix coefficients and $\mathbf{b}_i$ are orthonormal basis vectors [S3, unofficial]. The action of a third-order tensor on a vector $\mathbf{x}$ is defined as $(\mathbf{u} \otimes \mathbf{v} \otimes \mathbf{w})\mathbf{x} = (\mathbf{w} \cdot \mathbf{x})\mathbf{u} \otimes \mathbf{v}$ [S3, unofficial]. Double contraction between a third-order tensor $\mathcal{A}$ and a second-order tensor $\mathbf{D}$ produces a vector: $\mathcal{A} : \mathbf{D} = A_{ijk}D_{jk}\mathbf{b}_i$ [S3, unofficial].

## Operating characteristics
* **Time Complexity:** Not given in the sources. The complexity depends on the basis computation per block and the number of blocks [G].
* **Memory Complexity:** Not given in the sources. Depends on the storage of basis vectors and coefficients for all blocks [G].
* **Measured Performance:** Not given in the sources.
* **Strengths:** Allows for multiresolution representation, potentially enabling efficient rendering at varying levels of detail. The hierarchical structure can adapt to local data features [G].
* **Limitations:** The preprocessing (basis computation and partitioning) can be costly. The sources note that dictionary-based methods (which HTT is related to) have tedious preprocessing but easy/fast decoding [S1][S2].
* **When to use:** When multiresolution access or adaptive compression is beneficial [G].
* **When not to use:** When preprocessing time is prohibitive or when the data does not exhibit local structures amenable to tensor-product bases [G].

## Background
The Hierarchical Tensor-based Transform was proposed by Wu et al. in [WXC*08] [S1][S2]. The method leverages the idea of recursive partitioning and truncated bases to manage the complexity of high-dimensional tensor approximation [S1][S2].

## Sources
[S1] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
