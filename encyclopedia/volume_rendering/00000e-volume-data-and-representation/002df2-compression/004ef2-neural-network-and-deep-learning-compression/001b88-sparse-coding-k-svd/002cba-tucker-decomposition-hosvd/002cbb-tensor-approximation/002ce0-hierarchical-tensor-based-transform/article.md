# Hierarchical Tensor-based Transform

Also called: Recursive tensor partitioning, Wu hierarchical tensor

## Overview
The Hierarchical Tensor-based Transform (HTT) is a compression method for volume data that recursively partitions the input domain into smaller blocks, defining a truncated tensor-product basis for each block [S1][S2]. It differs from standard tensor approximations by representing the original tensor as a summation of incomplete tensor approximations across multiple resolution levels, where tensors at each level are subdivided into residual tensors passed from higher levels [S1][S2]. This approach builds on the general principles of [Tensor Approximation](5362-tensor-approximation.md) but introduces a hierarchical multiresolution structure to manage approximation errors locally.

## How it works
**Inputs:** A 3D volume dataset represented as a third-order tensor $\mathcal{V}$.
**Outputs:** A set of hierarchical coefficients and basis definitions for each block in the partition.

**Data Structures:**
The method relies on a recursive partitioning structure (e.g., an octree or grid hierarchy). For each block $B$ at level $l$:
1.  **Basis:** A truncated tensor-product basis is defined. If the full basis for a dimension of size $N$ is $\{\mathbf{u}_1, \dots, \mathbf{u}_N\}$, the truncated basis for a block of rank $r$ is $\{\mathbf{u}_1, \dots, \mathbf{u}_r\}$ where $r < N$.
2.  **Residual:** A residual tensor $\mathcal{R}_l$ containing the error passed from the parent block at level $l-1$.

**Steps:**
1.  **Partition:** Recursively divide the entire domain of the input volume into smaller blocks. The partitioning strategy (e.g., fixed grid, adaptive octree) determines the block sizes at each level [S1][S2].
2.  **Basis Definition:** For each block, define a truncated tensor-product basis. This basis is typically derived from the dominant singular vectors of the data within that block or a global basis truncated per block [S1][S2].
3.  **Residual Propagation:**
    *   Start with the full volume tensor $\mathcal{V}$ as the initial residual $\mathcal{R}_0$ at the root level.
    *   For each level $l$ from 0 to $L-1$:
        a.  For each block $B$ at level $l$:
            i.  Compute the incomplete tensor approximation of the current residual $\mathcal{R}_l$ restricted to block $B$ using the truncated tensor-product basis defined for $B$. Let this approximation be $\mathcal{A}_B$.
            ii. Store the coefficients of $\mathcal{A}_B$ and the basis vectors.
            iii. Compute the new residual for the children blocks (level $l+1$) as $\mathcal{R}_{l+1} = \mathcal{R}_l - \mathcal{A}_B$. This residual is passed down to the next level [S1][S2].
4.  **Final Level:** At the deepest level, the residual is either stored directly or approximated with the finest available basis.

**Formula:**
The original tensor $\mathcal{V}$ is represented as the summation of incomplete tensor approximations at multiple levels:
$$ \mathcal{V} = \sum_{l=0}^{L} \sum_{B \in \text{Level } l} \mathcal{A}_B $$
where $\mathcal{A}_B$ is the approximation for block $B$ at level $l$, and the residuals satisfy $\mathcal{R}_{l+1} = \mathcal{R}_l - \sum_{B \in \text{Level } l} \mathcal{A}_B$ with $\mathcal{R}_0 = \mathcal{V}$ [S1][S2].

**Parameters:**
*   **Partition Depth:** The number of recursive levels. Not given in the sources.
*   **Truncation Rank:** The number of basis vectors retained per block. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Basis Selection:** The quality of the truncated basis significantly impacts compression. If the basis is not well-adapted to the local data structure, the residual passed to lower levels may be large, requiring more levels or higher ranks to achieve the same fidelity [S1][S2].
*   **Boundary Effects:** When partitioning, care must be taken to handle voxel boundaries consistently, especially if the basis functions are not localized to the block [G].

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
            # If the block is a leaf, the residual is the data to be approximated
            # If internal, it's the error passed down
            residual_tensor = residuals.get(block.id)
            
            if residual_tensor is None:
                # No residual passed to this block (e.g., fully approximated by parent)
                continue
                
            # Define truncated tensor-product basis for this block
            # This step typically involves computing SVD/PCA on the residual_tensor
            # restricted to the block's spatial domain and selecting top max_rank vectors
            basis_vectors = compute_truncated_basis(residual_tensor, max_rank)
            
            # Compute the incomplete tensor approximation
            # A_B = sum_{k=1}^{max_rank} c_k * (u_k x v_k x w_k)
            # where u, v, w are the basis vectors for each dimension
            approx_tensor, coeffs = compute_tensor_approximation(residual_tensor, basis_vectors)
            
            # Store results
            coefficients[block.id] = coeffs
            bases[block.id] = basis_vectors
            
            # Compute residual for children
            child_residual = residual_tensor - approx_tensor
            
            # Pass residual to children if they exist
            if block.has_children:
                for child in block.children:
                    next_residuals[child.id] = child_residual
            else:
                # Leaf node: residual is final error, can be stored or discarded
                # depending on implementation requirements
                pass
                
        residuals = next_residuals
        
    return coefficients, bases
```

## Subtopics

### Tensor Basis Expansion
A method to express a second-order tensor $\mathbf{D}$ as a linear combination of tensor products of basis vectors, forming a dyadic [S3, unofficial]. It treats tensors as elements of a nine-dimensional vector space [S3, unofficial]. A third-order tensor $\mathcal{A}$ is expressed as a linear combination of tensor products of triples of basis vectors: $\mathcal{A} = A_{ijk}(\mathbf{b}_i \otimes \mathbf{b}_j \otimes \mathbf{b}_k)$ [S3, unofficial]. The tensor $\mathbf{D}$ is expanded as $\mathbf{D} = D_{ij}(\mathbf{b}_i \otimes \mathbf{b}_j)$, where $D_{ij} = \mathbf{b}_i \cdot \mathbf{D}\mathbf{b}_j$ are the matrix coefficients and $\mathbf{b}_i$ are orthonormal basis vectors [S3, unofficial]. The action of a third-order tensor on a vector $\mathbf{x}$ is defined as $(\mathbf{u} \otimes \mathbf{v} \otimes \mathbf{w})\mathbf{x} = (\mathbf{w} \cdot \mathbf{x})\mathbf{u} \otimes \mathbf{v}$ [S3, unofficial]. Double contraction between a third-order tensor $\mathcal{A}$ and a second-order tensor $\mathbf{D}$ produces a vector: $\mathcal{A} : \mathbf{D} = A_{ijk}D_{jk}\mathbf{b}_i$ [S3, unofficial]. This concept underpins the tensor-product basis used in HTT but is presented here as a distinct mathematical formulation for tensor expansion [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The complexity depends on the basis computation (e.g., SVD) per block and the number of blocks.
*   **Memory Complexity:** Not given in the sources. Depends on the storage of basis vectors and coefficients for all blocks.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Allows for multiresolution representation, potentially enabling efficient rendering at varying levels of detail. The hierarchical structure can adapt to local data features.
*   **Limitations:** The preprocessing (basis computation and partitioning) can be costly. The sources note that dictionary-based methods (which HTT is related to) have tedious preprocessing but easy/fast decoding [S1][S2].
*   **When to use:** When multiresolution access or adaptive compression is beneficial.
*   **When not to use:** When preprocessing time is prohibitive or when the data does not exhibit local structures amenable to tensor-product bases.

## Background
The Hierarchical Tensor-based Transform was proposed by Wu et al. in [WXC*08] [S1][S2]. It is part of the broader field of tensor approximation methods for volume rendering compression, which also includes techniques like Tucker Decomposition and Tensor-Train Decomposition. The method leverages the idea of recursive partitioning and truncated bases to manage the complexity of high-dimensional tensor approximation.

## Sources
[S1] PDF State-of-the-art in Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-1fe0-1a53-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S2] PDF A Survey of Compressed GPU-Based Direct Volume Rendering, https://www.ifi.uzh.ch/dam/jcr:00000000-7f10-48e5-ffff-ffff94c9f943/CompressedDVR.pdf, fetched 2026-10-27
[S3] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
