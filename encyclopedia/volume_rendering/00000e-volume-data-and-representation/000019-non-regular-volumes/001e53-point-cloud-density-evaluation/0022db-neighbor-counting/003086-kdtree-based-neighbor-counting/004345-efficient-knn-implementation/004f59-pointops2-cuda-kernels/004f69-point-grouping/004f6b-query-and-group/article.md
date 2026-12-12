# Query and Group
## Overview
Query and Group is a combined operation that finds $k$-nearest neighbors for a set of query points and groups their features and coordinates, optionally computing relative coordinates [S1, unofficial].
## How it works
**Inputs:**
- `xyz`: Source point coordinates, shape $(n, 3)$ [S1, unofficial].
- `new_xyz`: Query point coordinates, shape $(m, 3)$ [S1, unofficial].
- `feat`: Source point features, shape $(n, c)$ [S1, unofficial].
- `idx`: Neighbor indices, shape $(m, \text{nsample})$ [S1, unofficial].
- `offset`: Batch offsets, shape $(b)$ [S1, unofficial].
- `new_offset`: Batch offsets for query points, shape $(b)$ [S1, unofficial].
- `use_xyz`: Boolean flag to include coordinates in the output. Default: `True` [S1, unofficial].
- `relative`: Boolean flag to compute relative coordinates (neighbor - query). Default: `True` [S1, unofficial].

**Outputs:**
- `new_feat`: Grouped features, shape $(m, c+3, \text{nsample})$ if `use_xyz` is `True`, else $(m, c, \text{nsample})$ [S1, unofficial].

**Steps:**
1. **Index Computation**: If `idx` is `None`, compute it using `knnquery` [S1, unofficial].
2. **Coordinate Gathering**: Gather source coordinates using `idx`: `grouped_xyz = xyz[idx.view(-1).long(), :].view(m, nsample, 3)` [S1, unofficial].
3. **Relative Coordinate Calculation**: If `relative` is `True`, subtract the query point coordinates from the grouped coordinates: `grouped_xyz -= new_xyz.unsqueeze(1)` [S1, unofficial].
4. **Feature Gathering**: Gather source features using `idx`: `grouped_feat = feat[idx.view(-1).long(), :].view(m, nsample, c)` [S1, unofficial].
5. **Concatenation**: Concatenate `grouped_xyz` and `grouped_feat` along the feature dimension if `use_xyz` is `True` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def query_and_group(xyz, new_xyz, feat, idx=None, use_xyz=True, relative=True):
    """
    Args:
        xyz: (n, 3) source coordinates
        new_xyz: (m, 3) query coordinates
        feat: (n, c) source features
        idx: (m, nsample) neighbor indices. If None, computed via knnquery.
        use_xyz: bool, include coordinates in output
        relative: bool, compute relative coordinates
    Returns:
        new_feat: (m, c+3, nsample) or (m, c, nsample)
    """
    n, c = feat.shape
    m = new_xyz.shape[0]
    nsample = idx.shape[1] if idx is not None else 32  # [G] nsample must be known; default assumed for stub
    
    # Step 1: Compute indices if not provided
    if idx is None:
        # [G] knnquery is an external k-NN search routine; implementation depends on the search structure
        idx = knnquery(xyz, new_xyz, k=nsample)
        
    # Flatten idx for indexing, then reshape
    flat_idx = idx.flatten().astype(int)
    
    # Step 2: Gather coordinates
    grouped_xyz = xyz[flat_idx].reshape(m, nsample, 3)
    
    # Step 3: Relative coordinates
    if relative:
        grouped_xyz = grouped_xyz - new_xyz[:, None, :]
        
    # Step 4: Gather features
    grouped_feat = feat[flat_idx].reshape(m, nsample, c)
    
    # Step 5: Concatenate
    if use_xyz:
        # Transpose to match output shape (m, c+3, nsample)
        grouped_xyz = grouped_xyz.transpose(0, 2, 1)
        grouped_feat = grouped_feat.transpose(0, 2, 1)
        new_feat = concatenate_along_axis([grouped_feat, grouped_xyz], axis=1)
    else:
        new_feat = grouped_feat.transpose(0, 2, 1)
        
    return new_feat

def concatenate_along_axis(tensors, axis):
    # [G] Standard concatenation operation
    if axis == 1:
        return [row1 + row2 for row1, row2 in zip(tensors[0], tensors[1])]
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Ball Point Query and Local Grouping](21597-ball-point-query-and-local-grouping.md)
Ball Point Query and Local Grouping groups points within a specified radius around each query point and returns a fixed-size tensor by padding with the first valid neighbor if the neighborhood is sparse. It is used for local feature aggregation and relative coordinate computation.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] LogosIntelligenceLab/4d-gaussian-splatting, https://github.com/LogosIntelligenceLab/4d-gaussian-splatting, fetched 2026-10-27 (unofficial)
