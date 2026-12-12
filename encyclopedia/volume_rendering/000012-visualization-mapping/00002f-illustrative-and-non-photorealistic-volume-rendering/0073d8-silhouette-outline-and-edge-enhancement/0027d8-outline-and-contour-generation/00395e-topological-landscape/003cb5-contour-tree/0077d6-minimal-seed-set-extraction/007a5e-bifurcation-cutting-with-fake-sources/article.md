# Bifurcation Cutting with Fake Sources

Also called: Breaking contour tree into subtrees, Fake source method

## Overview
Bifurcation Cutting with Fake Sources is a technique for simplifying a contour tree containing bifurcations by cutting loose branches at each bifurcation node, thereby decomposing the tree into multiple subtrees that are free of bifurcations [S1]. This decomposition allows the seed set selection problem to be solved independently on simpler structures, facilitating the application of greedy strategies [S1]. It distinguishes itself from sibling methods like Minimum Size Seed Set Selection via Min-Cost Flow by using a topological decomposition approach rather than global optimization via flow networks [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A contour tree $\mathcal{T}$ representing a scalar field on a mesh, containing $b$ bifurcation nodes [S1].
*   **Output:** A set of $b+1$ subtrees, each containing no bifurcations, and a set of $b$ "fake source" nodes [S1].

**Data Structures**
The contour tree is represented as a directed graph where nodes are critical points and edges are segments [G]. Each node stores its parent, children, and a flag indicating if it is a bifurcation (has multiple children in the downward gradient direction) [G]. Segments store their upper and lower endpoints [G].

**Steps**
1. Identify all bifurcation nodes $v$ in the contour tree $\mathcal{T}$ [S1].
2. For each bifurcation node $v$, determine the branch containing the segment that starts at an ancestor of $v$ and extends deepest into the tree structure [S1].
3. Cut loose the branch starting at $v$ that does not contain this deepest choice [S1].
4. Create a copy $v'$ of $v$ to serve as a new source node (fake source) for the cut-loose branch [S1].
5. Split any segment that starts at an ancestor of $v$ and leads into the cut-loose branch into two segments: one from the upper node to $v$, and one from $v'$ to the lower node [S1].
6. Repeat for all bifurcations [S1]. The original tree $\mathcal{T}$ with $b$ bifurcations decomposes into $b+1$ subtrees without bifurcations [S1].
7. Apply a greedy seed set algorithm independently to each resulting subtree [S1].

**Formulas**
Let $S_{\text{separ}}$ be the set of segments chosen by solving the subtrees separately using the greedy strategy [S1].
Let $S_{\text{opt}}$ be the smallest possible seed set for the original tree [S1].
Let $b$ be the number of bifurcations (and thus the number of fake sources) [S1].

The approximation guarantee is given by:
$$ |S_{\text{separ}}| \leq |S_{\text{opt}}| + b $$

Furthermore, the greedy algorithm applied to the original tree yields a set $S_{\text{greedy}}$ such that:
$$ |S_{\text{greedy}}| \leq |S_{\text{separ}}| $$

Combining these, the greedy solution on the original tree is bounded relative to the optimal solution plus the number of bifurcations [S1].

**Parameters**
*   $b$: Number of bifurcations in the contour tree [S1].

**Edge Cases and Pitfalls**
*   **Bifurcation Identification:** The method relies on correctly identifying bifurcation nodes, which correspond to nodes where the tree branches such that cutting one branch isolates a subtree [S1].
*   **Segment Splitting:** When splitting segments, the split creates a new edge from $v'$ to the lower node, effectively creating a new root for the cut subtree [S1].
*   **Greedy Choice:** The "deepest choice" heuristic determines which branch to keep attached to the original node $v$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bifurcation_cutting(tree_nodes, segments):
    """
    Decomposes a contour tree with bifurcations into subtrees without bifurcations
    using fake sources.
    
    Args:
        tree_nodes: List of dicts with keys 'id', 'parent', 'children', 'is_bifurcation'.
        segments: List of tuples (upper_node_id, lower_node_id).
        
    Returns:
        subtrees: List of lists of node ids representing each subtree.
        fake_sources: List of dicts representing the created fake source nodes.
        modified_segments: List of updated segment tuples.
    """
    node_map = {n['id']: n for n in tree_nodes}
    modified_segments = []
    fake_sources = []
    
    for v in tree_nodes:
        if not v['is_bifurcation']:
            continue
        v_id = v['id']
        # Identify the child branch containing the segment chosen deepest by the greedy algorithm [G]
        deepest_child = v['children'][0]
        
        # Cut loose any branch not containing the deepest choice
        cut_loose_child = None
        for child in v['children']:
            if child != deepest_child:
                cut_loose_child = child
                break
        if cut_loose_child is None:
            continue
            
        # Create fake source v'
        v_prime_id = f"{v_id}_fake"
        v_prime = {'id': v_prime_id, 'parent': None, 'children': [], 'is_bifurcation': False}
        fake_sources.append(v_prime)
        node_map[v_prime_id] = v_prime
        
        # Update parent pointers for the cut-loose subtree to point to v' [G]
        _set_subtree_parents(cut_loose_child, v_prime_id, node_map)
        
        # Split segments from ancestors of v into the cut-loose branch
        for seg in segments:
            upper, lower = seg
            if _is_ancestor(upper, v_id, node_map) and _is_in_subtree(lower, cut_loose_child, node_map):
                modified_segments.append((upper, v_id))
                modified_segments.append((v_prime_id, lower))
            else:
                modified_segments.append(seg)
                
    # Extract resulting subtrees [G]
    subtrees = _extract_subtrees(node_map, fake_sources)
    return subtrees, fake_sources, modified_segments

def _set_subtree_parents(root_id, new_parent_id, node_map):
    """Recursively update parent pointers for the subtree rooted at root_id [G]."""
    node_map[root_id]['parent'] = new_parent_id
    for child in node_map[root_id].get('children', []):
        _set_subtree_parents(child, new_parent_id, node_map)

def _is_ancestor(node_id, target_id, node_map):
    """Check if node_id is an ancestor of target_id by traversing parent pointers [G]."""
    curr = target_id
    while curr in node_map and node_map[curr].get('parent') is not None:
        if node_map[curr]['parent'] == node_id:
            return True
        curr = node_map[curr]['parent']
    return False

def _is_in_subtree(node_id, root_id, node_map):
    """Check if node_id belongs to the subtree rooted at root_id by traversing parent pointers [G]."""
    curr = node_id
    while curr in node_map and node_map[curr].get('parent') is not None:
        if curr == root_id:
            return True
        curr = node_map[curr]['parent']
    return False

def _extract_subtrees(node_map, fake_sources):
    """Traverse from roots (nodes with no parent or fake sources) to collect components [G]."""
    fake_ids = {fs['id'] for fs in fake_sources}
    roots = [n['id'] for n in node_map.values() if n.get('parent') is None or n['id'] in fake_ids]
    subtrees = []
    for root in roots:
        component = []
        stack = [root]
        while stack:
            curr = stack.pop()
            component.append(curr)
            for child in node_map[curr].get('children', []):
                stack.append(child)
        subtrees.append(component)
    return subtrees
```

## Operating characteristics
*   **Time Complexity:** The approximation algorithm using this method runs in $O(n \log^2 n)$ time for 2D meshes and $O(n^2)$ time for $d$-space meshes, with linear storage [S1].
*   **Memory Complexity:** Linear storage [S1].
*   **Performance:** On the Heart dataset (256x256), the method produced 5631 seeds in 32.68 seconds, compared to 12214 seeds by method [4] (Bajaj et al., 1996) in 0.87 seconds [S1]. On the HIPIP dataset (64x64x64), the method produced 529 seeds in 121.58 seconds, compared to 2212 seeds by method [4] in 3.24 seconds [S1]. On the Terrain dataset (95911 cells), the method produced 188 seeds in 13.67 seconds [S1].
*   **Strengths:** Produces significantly smaller seed sets compared to previous techniques (method [4]) [S1]. Provides a provable approximation bound ($|S_{\text{greedy}}| \leq |S_{\text{opt}}| + b$) [S1].
*   **Limitations:** Slower execution time compared to method [4] [S1]. The approximation factor is dependent on the number of bifurcations $b$ [S1]. For a 2D mesh, the approximation factor is at most 2, since the number of bifurcations is exactly one smaller than the number of sinks, and a seed set must have at least as many seeds as there are sinks [S1].
*   **When to use:** When a small, provably bounded seed set is required for contour retrieval, and computational time is less critical than seed set size [S1].

## Background
*   **Origin:** The method was introduced in the paper "Contour trees and small seed sets for isosurface traversal" [S1].
*   **History:** It was proposed as an improvement over previous techniques, such as the method by Bajaj et al. (1996) [S1].
*   **Usage:** It is used in the paper's proposed algorithm for generating provably small seed sets for contour retrieval [S1].

## Sources
[S1] Contour trees and small seed sets for isosurface traversal, https://doi.org/10.1145/262839.269238, fetched 2026-10-27
