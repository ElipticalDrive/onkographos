# Octree-based Hierarchical Sampling

Also called: Octree-based hierarchical sampling optimization, octree-based importance sampling

## Overview
Octree-based Hierarchical Sampling is a technique that uses an octree to determine sampling densities for volumetric data [S1]. It achieves importance sampling by allocating different sampling densities within the intersection spaces of leaf nodes and training data blocks [S1].

## How it works
**Inputs:**
1. A training data block defined by its position and size [S1].
2. An octree structure where leaf nodes correspond to indivisible cuboid subblocks [S1].

**Outputs:**
1. A set of sample points distributed across the training data block, with density varying by location [S1].

**Data Structures:**
* Octree: A hierarchical tree structure where leaf nodes are indivisible cuboid subblocks with known positions and sizes [S1].
* Training Data Block: Defined by its position and size [S1].

**Steps:**
1. Generate an octree where leaf nodes correspond to indivisible cuboid subblocks [S1].
2. Compute $S_{leaf}$ based on the size of each indivisible cuboid subblock [S1].
3. Compute $S_{int}$ (volume of intersection space) using the position and size of the leaf node and the position and size of the training data block [S1].
4. Calculate the number of sample points $M$ for each intersection space using the formula $M = \lceil m \frac{S_{int}}{S_{leaf}} \rceil$ [S1]. Here, $m$ represents the total number of samples allocated to the region ($N_{total}$ in the notes) [S1].
5. Perform random sampling in each intersection space in turn, using the calculated count $M$ [S1].
6. Execute hierarchical sampling on the training data block, where the sampling process depth varies because leaf nodes corresponding to intersection spaces may have different depths [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def octree_hierarchical_sampling(leaf_nodes, training_block_min, training_block_max, m):
    """
    Performs octree-based hierarchical sampling on a training data block.
    
    Args:
        leaf_nodes: List of tuples (leaf_min, leaf_max) representing leaf nodes.
        training_block_min: Tuple of 3 floats for the training block's minimum coordinates.
        training_block_max: Tuple of 3 floats for the training block's maximum coordinates.
        m: Total number of samples allocated to the region (N_total) [S1].
        
    Returns:
        samples: List of sample points (tuples of 3 floats).
    """
    samples = []
    
    for leaf_min, leaf_max in leaf_nodes:
        # Step 2: Compute S_leaf (volume of leaf node)
        S_leaf = (leaf_max[0] - leaf_min[0]) * (leaf_max[1] - leaf_min[1]) * (leaf_max[2] - leaf_min[2])
        if S_leaf == 0:
            continue
            
        # Compute intersection bounds
        inter_min = tuple(max(leaf_min[i], training_block_min[i]) for i in range(3))
        inter_max = tuple(min(leaf_max[i], training_block_max[i]) for i in range(3))
        
        # Check for valid intersection
        if any(inter_min[i] >= inter_max[i] for i in range(3)):
            continue
            
        # Step 3: Compute S_int (volume of intersection space)
        S_int = (inter_max[0] - inter_min[0]) * (inter_max[1] - inter_min[1]) * (inter_max[2] - inter_min[2])
        
        # Step 4: Calculate sample count M using Equation 7
        M = math.ceil(m * S_int / S_leaf)
        
        # Step 5: Perform random sampling in the intersection space
        for _ in range(M):
            point = tuple(random.uniform(inter_min[i], inter_max[i]) for i in range(3))
            samples.append(point)
            
    return samples
```

**Parameters:**
* $m$: Total number of samples allocated to the region ($N_{total}$) [S1].
* Octree Granularity: Determines the size of leaf nodes ($S_{leaf}$) [S1].

**Edge Cases and Pitfalls:**
* Zero Intersection: If a leaf node does not intersect the training data block, $S_{int} = 0$, and no samples are generated for that leaf [S1].
* Precision: The use of the ceiling function $\lceil \cdot \rceil$ ensures at least one sample is allocated if $m \cdot S_{int} > 0$, preventing zero samples for small intersections [S1].
* Dynamic Failure: The importance sampling effectiveness degrades as training proceeds and model weights update, requiring periodic octree reconstruction [S1].

## Subtopics

### [Multi-stage Training Strategy](20860-multi-stage-training-strategy.md)
The Multi-stage Training Strategy is a training procedure for octree-based volumetric super-resolution that divides training into sequential stages, reconstructing the octree at the end of each stage to address the failure of importance sampling as model weights update. It sets itself apart from single-stage hierarchical sampling by dynamically adapting the sampling distribution to the current model's error landscape, ensuring that subsequent stages continue to benefit from importance sampling rather than converging prematurely on an outdated distribution.

## Operating characteristics
* Time Complexity: Not given in the sources. [S1]
* Memory Complexity: Not given in the sources. [S1]
* Measured Performance: Not given in the sources. [S1]
* Strengths: Achieves importance sampling by varying sampling densities within intersection spaces, potentially improving efficiency in regions of interest [S1].
* Limitations: The importance sampling distribution becomes outdated as training proceeds and weights update, necessitating a multi-stage strategy with octree reconstruction [S1].
* When to Use: When volumetric data has irregular structures or varying importance, and a hierarchical representation (octree) is available or can be constructed [S1].
* When Not to Use: When the training process cannot tolerate periodic octree reconstruction triggered by weight updates [S1].

## Background
The method is applied to the volumetric super-resolution of scientific data [S1]. It addresses the challenge of efficiently sampling irregular volumetric data by leveraging the hierarchical structure of an octree to allocate sample points based on geometric overlap between leaf nodes and training data blocks [S1]. Because importance sampling effectiveness degrades as training proceeds and model weights update, the method is typically paired with a multi-stage training strategy that reconstructs the octree at each stage [S1].

## Sources
[S1] Octree-based hierarchical sampling optimization for the volumetric super-resolution of scientific data, https://doi.org/10.1016/j.jcp.2024.112804, fetched 2026-10-26
