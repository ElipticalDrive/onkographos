# Alpha-histogram Peak Analysis Scheme

Also called: Automatic Peak Detection in Alpha-histogram, Peak Detection Scheme, Peak analysis scheme

## Overview
The Alpha-histogram Peak Analysis Scheme is an automatic algorithm for detecting significant peaks in an $\alpha$-histogram to facilitate volume rendering transfer function design [S1]. It addresses histogram noise by employing a two-stage smoothing process followed by an area-based importance assessment to select the most relevant tissue peaks [S1]. It sets itself apart from its parent, [α-histogram Enhancement](11753-histogram-enhancement.md), by providing the specific procedural steps to reduce the enhanced histogram to a manageable set of candidate peaks, and from its sibling [Partial Range Histogram (PRH)](12656-partial-range-histogram-prh.md) by operating on the global histogram structure rather than local neighborhoods [S1].

## How it works
**Inputs:** An $\alpha$-histogram represented as an array of bin heights $H$ indexed by intensity value $i$ [S1]. Intensity value 0 is discarded as it is often orders of magnitude more frequent than other values [S1].
**Outputs:** A list of selected peaks [S1].
**Data Structures:**
*   `Histogram`: Array of floats, size $N$ (number of intensity bins) [S1].
*   `Peak`: Object containing `apex_index` (int), `left_valley_index` (int), `right_valley_index` (int), `area` (float) [S1].
**Parameters:**
*   `np1`: Maximum number of remaining peaks after global smoothing. Typical value: 20 [S1].
*   `np2`: Predefined number of peaks to retain after simplification. Typical values tested: 1, 2, 3, 4 [S1].
**Smoothing Kernel:**
A binomial kernel $K = [0.25, 0.5, 0.25]$ is used for smoothing [S1].
**Algorithm Steps:**
1.  **Identify Valleys and Apices:** Iterate through the histogram to identify local maxima (apices) and local minima (valleys) [S1]. An index $i$ is an **apex** if $H[i] > H[i-1]$ and $H[i] > H[i+1]$, and a **valley** if $H[i] < H[i-1]$ and $H[i] < H[i+1]$ [S1].
2.  **Selective Smoothing:** Repeat the following until no minimal peaks or creases remain [S1]. Identify **minimal peaks** (an apex surrounded by two valleys, forming a valley-apex-valley pattern) and **creases** (a valley surrounded by two apices, forming an apex-valley-apex pattern) [S1]. Apply the smoothing kernel to the middle value of these patterns: $H[i] \leftarrow 0.25 H[i-1] + 0.5 H[i] + 0.25 H[i+1]$ [S1].
3.  **Global Smoothing:** Apply the same binomial kernel smoothing operator to the entire histogram repeatedly [S1]. After each pass, count the number of remaining peaks (apices) [S1]. Stop when the number of remaining peaks equals `np1` [S1].
4.  **List Remaining Peaks:** Identify all current apices in the smoothed histogram. For each apex, identify its associated left and right valleys to define the peak segment [S1].
5.  **Calculate Peak Area:** For each peak, calculate its area relative to an implicit base line [S1]. The base line starts at the highest valley with a downward slope and extends to touch exactly one more point on the histogram curve within the peak range [S1]. The area is calculated by summing the height difference between the base line and the histogram between the two touching points [S1].
6.  **Simplification (Peak Reduction):** If the number of remaining peaks exceeds `np2`, repeatedly remove the peak with the least area [S1]. If a peak is removed, extend a spatial neighbor to cover the removed peak's range if the neighbor's area would increase [S1]. If both neighbors would gain from an extension, select the one having the largest peak height [S1]. Repeat until the number of peaks equals `np2` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def alpha_histogram_peak_analysis(H, np1=20, np2=4):
    """
    H: List of histogram bin heights. Index 0 is discarded/ignored.
    np1: Max peaks after global smoothing.
    np2: Final number of peaks to retain.
    """
    # Discard index 0 if necessary, assuming H[0] is noise
    # H = H[1:] # Adjust indices accordingly
    
    # Step 1: Selective Smoothing
    while True:
        found_minimal = False
        # Identify extrema sequences
        extrema = []
        for i in range(1, len(H) - 1):
            if H[i] < H[i-1] and H[i] < H[i+1]:
                extrema.append(('valley', i))
            elif H[i] > H[i-1] and H[i] > H[i+1]:
                extrema.append(('apex', i))
        
        for k in range(1, len(extrema) - 1):
            prev_type, prev_idx = extrema[k-1]
            curr_type, curr_idx = extrema[k]
            next_type, next_idx = extrema[k+1]
            
            is_target = False
            # Valley-Apex-Valley -> Middle is Apex (Minimal Peak)
            if prev_type == 'valley' and curr_type == 'apex' and next_type == 'valley':
                is_target = True
            # Apex-Valley-Apex -> Middle is Valley (Crease)
            elif prev_type == 'apex' and curr_type == 'valley' and next_type == 'apex':
                is_target = True
                
            if is_target:
                found_minimal = True
                # Apply smoothing to the target index
                H[curr_idx] = 0.25 * H[curr_idx-1] + 0.5 * H[curr_idx] + 0.25 * H[curr_idx+1]
        
        if not found_minimal:
            break

    # Step 2: Global Smoothing
    while True:
        # Count current peaks
        current_peaks = sum(1 for i in range(1, len(H) - 1) if H[i] > H[i-1] and H[i] > H[i+1])
        if current_peaks <= np1:
            break
        
        # Apply smoothing to whole histogram
        new_H = H.copy()
        for i in range(1, len(H) - 1):
            new_H[i] = 0.25 * H[i-1] + 0.5 * H[i] + 0.25 * H[i+1]
        H = new_H

    # Step 3: List Remaining Peaks
    peaks = []
    valleys = [i for i in range(1, len(H) - 1) if H[i] < H[i-1] and H[i] < H[i+1]]
    for i in range(1, len(H) - 1):
        if H[i] > H[i-1] and H[i] > H[i+1]:
            left_v = max([v for v in valleys if v < i], default=None)
            right_v = next((v for v in valleys if v > i), None)
            if left_v is not None and right_v is not None:
                peaks.append({'apex_index': i, 'left_valley': left_v, 'right_valley': right_v})

    # Step 4: Calculate Area
    for peak in peaks:
        v1 = peak['left_valley']
        v2 = peak['right_valley']
        total_area = 0
        for i in range(v1, v2 + 1):
            if v2 == v1:
                base_h = H[v1]
            else:
                t = (i - v1) / (v2 - v1)
                base_h = H[v1] + t * (H[v2] - H[v1])
            total_area += max(0, H[i] - base_h)
        peak['area'] = total_area

    # Step 5: Simplification
    while len(peaks) > np2:
        peaks.sort(key=lambda p: p['area'])
        removed_peak = peaks.pop(0)
        
        # Find spatial neighbors
        peaks_by_pos = sorted(peaks, key=lambda p: p['apex_index'])
        left_neighbor = None
        right_neighbor = None
        for p in peaks_by_pos:
            if p['apex_index'] < removed_peak['apex_index']:
                left_neighbor = p
            elif p['apex_index'] > removed_peak['apex_index']:
                right_neighbor = p
                break
        
        candidates = []
        if left_neighbor:
            old_area = left_neighbor['area']
            left_neighbor['right_valley'] = removed_peak['right_valley']
            # Recalculate area for extended peak
            v1, v2 = left_neighbor['left_valley'], left_neighbor['right_valley']
            new_area = 0
            for i in range(v1, v2 + 1):
                t = (i - v1) / (v2 - v1) if v2 != v1 else 0
                base_h = H[v1] + t * (H[v2] - H[v1])
                new_area += max(0, H[i] - base_h)
            left_neighbor['area'] = new_area
            if new_area > old_area:
                candidates.append(('left', left_neighbor))
            else:
                left_neighbor['right_valley'] = removed_peak['left_valley']
                left_neighbor['area'] = old_area

        if right_neighbor:
            old_area = right_neighbor['area']
            right_neighbor['left_valley'] = removed_peak['left_valley']
            v1, v2 = right_neighbor['left_valley'], right_neighbor['right_valley']
            new_area = 0
            for i in range(v1, v2 + 1):
                t = (i - v1) / (v2 - v1) if v2 != v1 else 0
                base_h = H[v1] + t * (H[v2] - H[v1])
                new_area += max(0, H[i] - base_h)
            right_neighbor['area'] = new_area
            if new_area > old_area:
                candidates.append(('right', right_neighbor))
            else:
                right_neighbor['left_valley'] = removed_peak['right_valley']
                right_neighbor['area'] = old_area

        if candidates:
            # Select neighbor with largest peak height
            best_candidate = max(candidates, key=lambda x: H[x[1]['apex_index']])[1]
            # best_candidate is already in the peaks list, just keep it
        # If no candidates, the peak is simply removed

    return peaks
```

## Subtopics

### [Partial Range Histogram (PRH)](12656-partial-range-histogram-prh.md)
The Partial Range Histogram (PRH) method creates separate histograms for individual tissues by analyzing local voxel neighborhoods, contrasting with the $\alpha$-histogram which enhances tissues at the global histogram level. It is specifically designed to detect highly overlapping peaks and expose minor tissue peaks that are obscured in the global histogram.

### [TF adaptation peak selection](12678-tf-adaptation-peak-selection.md)
This method selects a single peak from a set of candidates detected in an original or $\alpha$-histogram by prioritizing those within a predefined valid range and maximizing a confidence score $c_p$. It differs from its parent, [Alpha-histogram Peak Analysis Scheme](12652-alpha-histogram-peak-analysis-scheme.md), by applying this validity and confidence filter, and from siblings like [Partial Range Histogram (PRH)](12656-partial-range-histogram-prh.md) by relying on $c_p$ rather than partial range constraints alone.

### [Exhaustive Multiple-Peak Search](14136-exhaustive-multiple-peak-search.md)
Exhaustive Multiple-Peak Search is an automatic algorithm for detecting all tissue peaks in a global intensity histogram by iteratively identifying the highest peak, fitting a Gaussian, creating a Partial Range Histogram (PRH) for that peak's range, removing the PRH's contribution from the global histogram, and repeating until the histogram is empty. It sets itself apart from its sibling [Partial Range Histogram (PRH)](12656-partial-range-histogram-prh.md) by providing the iterative search strategy that utilizes PRHs as the core component for isolating distinct materials, and from [TF adaptation peak selection](12678-tf-adaptation-peak-selection.md) by focusing on the detection phase rather than the transfer function construction phase.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method is designed to handle noisy $\alpha$-histograms effectively [S1]. The selective smoothing preserves subtle peaks that global smoothing might erase [S1].
*   **Strengths:** Automatic detection, robust to noise, handles overlapping peaks via area assessment [S1].
*   **Limitations:** Requires tuning of `np1` and `np2` [S1]. The area calculation depends on the base line definition, which can be sensitive to valley identification [S1].
*   **When to use:** When automatic transfer function generation is needed for $\alpha$-histograms with significant noise [S1].
*   **When not to use:** When manual tuning is preferred or when the histogram is already clean [G].

## Background
The Alpha-histogram Peak Analysis Scheme was introduced in the paper "The alpha-histogram: Using Spatial Coherence to Enhance Histograms and Transfer Function Design" [S1]. It is part of the broader effort to automate volume rendering transfer function design by leveraging spatial coherence information contained in the $\alpha$-histogram [S1].

## Sources
[S1] The alpha -histogram: Using Spatial Coherence to Enhance Histograms and Transfer Function Design, https://doi.org/10.2312/vissym/eurovis06/227-234, fetched 2026-10-26
