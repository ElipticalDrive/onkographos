# Traversal Order and Control Flow
## Overview
Traversal Order and Control Flow defines the algorithmic strategies for navigating spatial hierarchies during volume rendering, determining the visitation sequence and transition handling between cells [G]. It sets itself apart from sibling methods by focusing on the control logic of traversal (e.g., two-pass decoupling, iterative up-down transitions, or breadth-first pruning) rather than the underlying spatial data structure or shading model [G].
## Shared principles

## Subtopics

### [Two-Pass Hierarchy Traversal](3339-two-pass-hierarchy-traversal.md)
Two-Pass Hierarchy Traversal is an optimization that reduces computational cost by splitting the descent into a coarse first pass and a detailed second pass. It solves the problem of redundant intersection tests in deep hierarchies by extracting a coarse subtree in the first step and restarting traversal from that subtree in the second step. It sets itself apart from siblings like [Iterative Up-Down Tree Traversal](21243-iterative-up-down-tree-traversal.md) by explicitly decoupling the coarse culling phase from the fine traversal phase to enable tile-sharing optimizations for single scattering. Choose this method when rendering deep hierarchies where subtree extraction significantly reduces overhead [G].

### [Iterative Up-Down Tree Traversal](21243-iterative-up-down-tree-traversal.md)
Iterative Up-Down Tree Traversal is a hierarchical grid traversal algorithm for octrees that avoids restarting the search from the root node when transitioning between cells. It leverages the current node's position awareness to determine if the next cell is a sibling or child, and if not, it ascends the tree until an internal transition is found, then descends to the leaf. Unlike the standard top-down method which starts the search from the root node for every transition, this method uses local tree structure knowledge to minimize traversal distance, avoiding the overhead of root-to-leaf searches for non-internal transitions. Choose this method when transitioning frequently between adjacent cells in octrees to minimize traversal distance [G].

### BFS Hierarchy Cut Algorithm
An algorithm to cut a binary tree hierarchy along a certain condition using a breadth-first search (BFS) queue [S1, unofficial]. The procedure initializes a queue with the root of the hierarchy $\mathcal{H}$ [S1, unofficial]. It dequeues nodes one by one; if a node satisfies the condition, it is added to a cut set [S1, unofficial]. Otherwise, its children are enqueued [S1, unofficial]. This allows for efficient pruning or modification of the hierarchy based on specific criteria during training or rendering setup [S1, unofficial]. Choose this method when hierarchical restructuring based on node conditions is required [G].

## Background
The methods are discussed in the context of large-scale reconstruction and rendering [S1, unofficial]. The BFS Hierarchy Cut algorithm is presented in the context of unified training and rendering for ultra-large scale reconstruction with external memory [S1, unofficial]. These methods address the scalability challenges of rendering massive scenes by optimizing the traversal overhead associated with spatial hierarchies [G].
## Sources
[S1] A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory, https://doi.org/10.48550/arXiv.2507.01110, fetched 2026-10-28 (unofficial)
