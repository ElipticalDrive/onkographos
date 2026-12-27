# SDF Sample Merging
Also called: Merge Ray Samples, Ray Sample Merging

## Overview
SDF Sample Merging combines two distinct sets of ray samples (existing and new importance samples) into a single, spatially sorted sequence per ray [S1, unofficial]. It differs from simple concatenation by enforcing a global sort on the sample depths and reconstructing the corresponding 3D positions and ray directions for the merged set [S1, unofficial]. This ensures that subsequent rendering steps operate on a unified, ordered representation of the ray space [S1, unofficial].

## How it works
**Inputs:** Two sets of ray samples, `ray_samples_1` and `ray_samples_2` [S1, unofficial]. Each set contains spacing-based bin starts and ends, and a function to convert spacing to Euclidean distance [S1, unofficial].
**Outputs:** A merged `RaySamples` object containing sorted Euclidean bins and the `sorted_index` used to reorder associated data (e.g., SDF values) [S1, unofficial].

**Data Structures:**
*   `ray_samples`: A tensor object containing `spacing_starts` and `spacing_ends` (the last dimension represents samples along the ray) [S1, unofficial].
*   `ray_bundle`: An object providing `get_ray_samples` to reconstruct 3D positions from bin boundaries [S1, unofficial].
*   `spacing_to_euclidean_fn`: A callable mapping spacing coordinates to Euclidean distances [S1, unofficial].

**Steps:**
1. Extract `spacing_starts` from both `ray_samples_1` and `ray_samples_2` (index 0 of the last dimension) [S1, unofficial].
2. Compute `ends` as the element-wise maximum of the last `spacing_ends` from both sets [S1, unofficial].
3. Concatenate `starts_1` and `starts_2` along the last dimension [S1, unofficial].
4. Sort the concatenated starts to obtain `bins` (sorted values) and `sorted_index` (indices of original positions) [S1, unofficial].
5. Concatenate the computed `ends` to the `bins` along the last dimension [S1, unofficial].
6. Detach `bins` from the computation graph to prevent gradient flow through the sorting operation [S1, unofficial].
7. Convert spacing bins to Euclidean bins using `ray_samples_1.spacing_to_euclidean_fn` [S1, unofficial].
8. Construct new `RaySamples` using `ray_bundle.get_ray_samples` with bin starts and ends derived from the Euclidean bins [S1, unofficial].
9. Return the new `ray_samples` and `sorted_index` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def merge_ray_samples(ray_samples_1, ray_samples_2, ray_bundle, spacing_to_euclidean_fn):
    """
    Merges two sets of ray samples into a single sorted set.
    
    Args:
        ray_samples_1: First set of ray samples.
        ray_samples_2: Second set of ray samples.
        ray_bundle: Object to reconstruct ray samples from bins.
        spacing_to_euclidean_fn: Function to convert spacing to Euclidean distance.
        
    Returns:
        merged_ray_samples: The merged and sorted ray samples.
        sorted_index: Indices to reorder associated data.
    """
    # 1. Extract spacing_starts (index 0 of the last dimension)
    starts_1 = ray_samples_1.spacing_starts[..., 0]
    starts_2 = ray_samples_2.spacing_starts[..., 0]
    
    # 2. Compute ends as the maximum of the last spacing_ends from both sets
    ends_1 = ray_samples_1.spacing_ends[..., -1]
    ends_2 = ray_samples_2.spacing_ends[..., -1]
    ends = max(ends_1, ends_2)
    
    # 3. Concatenate starts_1 and starts_2 along the last dimension
    all_starts = cat([starts_1, starts_2], dim=-1)
    
    # 4. Sort the concatenated starts to get bins and sorted_index
    bins, sorted_index = sort(all_starts, dim=-1)
    
    # 5. Concatenate ends to bins along the last dimension
    bins_with_ends = cat([bins, ends], dim=-1)
    
    # 6. Detach bins from the computation graph
    bins_with_ends = bins_with_ends.detach()
    
    # 7. Convert spacing bins to Euclidean bins
    euclidean_bins = spacing_to_euclidean_fn(bins_with_ends)
    
    # 8. Construct new RaySamples
    merged_ray_samples = ray_bundle.get_ray_samples(
        bin_starts=euclidean_bins[..., :-1, None],
        bin_ends=euclidean_bins[..., 1:, None],
        spacing_bins=bins_with_ends[..., :-1]
    )
    
    # 9. Return the new ray_samples and the sorted_index
    return merged_ray_samples, sorted_index
```
*Note: `cat`, `sort`, `max`, and `detach` are standard tensor operations [G].*

**Edge Cases:**
*   **Precision:** Sorting floating-point values may introduce small ordering inconsistencies [G]. Detaching from the computation graph prevents gradient issues but loses differentiability of the sort order [G].
*   **Boundaries:** The `ends` computation uses the maximum of the last ends, which may not correctly represent the end of all intervals if the sets have different lengths or structures [G]. Ensure `ends` are aligned with the sorted starts [G].

## Subtopics

### [Coarse/Fine Sample Merging](24966-coarse-fine-sample-merging.md)
Combines coarse and fine depth samples into a single sorted sequence. It enforces a global sort and reconstructs 3D positions, differing from simple concatenation by ensuring spatial consistency across resolution levels. Choose this variant when multi-resolution sampling requires a unified depth ordering.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] nerfstudio-project/nerfstudio, https://github.com/nerfstudio-project/nerfstudio, fetched 2026-10-26 (unofficial)
