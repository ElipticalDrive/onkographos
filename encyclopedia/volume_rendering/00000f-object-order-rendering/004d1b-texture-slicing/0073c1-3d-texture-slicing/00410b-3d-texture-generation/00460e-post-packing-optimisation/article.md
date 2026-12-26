# Post-packing Optimisation

Also called: Aspect Ratio Packing Optimization, Slice Orientation Standardization

## Overview
Post-packing Optimisation is a corrective stage applied after the initial greedy packing of 2D slices to reduce memory padding waste caused by mixed aspect ratios in the final 3D texture [S1, unofficial][S2]. It addresses the problem where a mixture of tall (height > width) and wide (width > height) slices forces the 3D texture dimensions to accommodate the maximum width and height across all slices, leading to significant wasted memory [S1, unofficial]. It sets itself apart from its siblings by acting as a global orientation standardizer rather than a primary packing algorithm; it serves as a "damage control" measure when initial greedy packing fails or increases memory requirements [S2].

## How it works
**Inputs:** A set of packed 2D slices $S$, where each slice $s$ has dimensions $(w_s, h_s)$, and a user-defined aspect ratio threshold `ratio` [S1, unofficial].
**Outputs:** Optimized 2D texture dimensions $(W, H)$ and a repacked layout where slice orientations are standardized [S1, unofficial].

**Data Structures:**
*   `slices`: List of objects with fields `width`, `height`, `original_orientation` ('tall', 'wide', 'square-like').
*   `strategy_a`: Object storing dimensions and area for the "Uniformly Vertical" strategy.
*   `strategy_b`: Object storing dimensions and area for the "Uniformly Horizontal" strategy.

**Steps:**
1.  **Pre-classification:** Iterate through each slice $s \in S$. If $|w_s - h_s| / \max(w_s, h_s) > \text{ratio}$, label $s$ as "imbalanced". Otherwise, label as "square-like" [S1, unofficial].
2.  **Calculate Potential Strategy Costs:**
    *   **Strategy A (Uniformly Vertical):** Force all imbalanced slices to be tall [S1, unofficial].
        *   $W_A = \sum w_{sq} + \sum w_{tall} + \sum h_{wide}$ [S1, unofficial]
        *   $H_A = \sum h_{sq} + \sum h_{wide} + \sum w_{tall}$ [S1, unofficial]
        *   $Area_A = W_A \times H_A$ [S1, unofficial]
    *   **Strategy B (Uniformly Horizontal):** Force all imbalanced slices to be wide [S1, unofficial].
        *   $W_B = \sum w_{sq} + \sum w_{wide} + \sum h_{tall}$ [S1, unofficial]
        *   $H_B = \sum h_{sq} + \sum h_{tall} + \sum w_{wide}$ [S1, unofficial]
        *   $Area_B = W_B \times H_B$ [S1, unofficial]
    *   *Note:* The sums are over slices currently labeled as square-like, tall, or wide based on their current orientation in the input layout [S1, unofficial].
3.  **Select and Apply Optimal Rotation:**
    *   If $Area_A < Area_B$, select Strategy A. Final dimensions are $(W_A, H_A)$ [S1, unofficial]. For every slice $s$ currently labeled "wide", rotate it by 90 degrees (swap width and height) and repack it into the new layout [S1, unofficial].
    *   Else, select Strategy B. Final dimensions are $(W_B, H_B)$ [S1, unofficial]. For every slice $s$ currently labeled "tall", rotate it by 90 degrees and repack it [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def post_packing_optimization(slices, ratio):
    # 1. Pre-classification
    square_like = []
    tall_slices = []
    wide_slices = []
    
    for s in slices:
        w, h = s.width, s.height
        if abs(w - h) / max(w, h) > ratio:
            if h > w:
                tall_slices.append(s)
            else:
                wide_slices.append(s)
        else:
            square_like.append(s)
            
    # 2. Calculate Potential Strategy Costs
    # Strategy A: All imbalanced become tall
    w_a = sum(s.width for s in square_like) + sum(s.width for s in tall_slices) + sum(s.height for s in wide_slices)
    h_a = sum(s.height for s in square_like) + sum(s.width for s in wide_slices) + sum(s.height for s in tall_slices)
    area_a = w_a * h_a
    
    # Strategy B: All imbalanced become wide
    w_b = sum(s.width for s in square_like) + sum(s.width for s in wide_slices) + sum(s.height for s in tall_slices)
    h_b = sum(s.height for s in square_like) + sum(s.height for s in tall_slices) + sum(s.width for s in wide_slices)
    area_b = w_b * h_b
    
    # 3. Select and Apply Optimal Rotation
    if area_a < area_b:
        final_w, final_h = w_a, h_a
        # Rotate wide slices to tall (minority group)
        for s in wide_slices:
            s.width, s.height = s.height, s.width
        # [G] Sources do not specify the exact 2D coordinate repacking algorithm; standard bin-packing or grid assignment is applied.
    else:
        final_w, final_h = w_b, h_b
        # Rotate tall slices to wide (minority group)
        for s in tall_slices:
            s.width, s.height = s.height, s.width
        # [G] Sources do not specify the exact 2D coordinate repacking algorithm; standard bin-packing or grid assignment is applied.
            
    return final_w, final_h
```

**Parameters:**
*   `ratio`: User-defined aspect ratio threshold used to classify slices as square-like or imbalanced [S1, unofficial]. Not given in the sources.

**Edge Cases:**
*   If the initial greedy packing is highly inefficient on sparse datasets, post-packing may not fully compensate for the overhead, though it still acts as a damage control measure [S2].
*   Precision issues may arise if `ratio` is set too close to 0 or 1, affecting classification stability [G].

## Subtopics

### Post-packing
A specific implementation of the optimization where the stage is applied after greedy packing to enforce a global slice orientation [S2]. It is chosen when greedy packing alone degrades on sparse datasets or increases memory requirements [S2]. On the Head128x128x137 dataset at density threshold t=0.17, it converted a 157.2% memory increase from greedy packing into a final saving of 74.5% [S2]. Unlike greedy packing, it acts as a corrective measure, though it cannot always fully compensate for an inefficient initial layout on very large or sparse datasets [S2].

## Operating characteristics
**Time and Memory Complexity:** The algorithm requires a single pass to classify slices and constant-time arithmetic to compare strategy areas, followed by a rotation and repacking step for the minority group [S1, unofficial]. Memory overhead is minimal, primarily storing the classification labels [G].
**Measured Performance:** On the Head128x128x137 dataset at t=0.17, it reduced memory usage significantly, turning a 157.2% increase into a 74.5% saving [S2]. On sparse datasets like Legs512x512x263, it reclaims initial overhead but performance degrades considerably compared to dense datasets [S2].
**Strengths and Limitations:** It effectively reduces GPU memory usage by minimizing padding waste from mixed orientations [S1, unofficial]. However, it cannot fully compensate for an inefficient initial layout on very large or sparse datasets [S2].
**When to use:** Use when initial greedy packing results in mixed slice orientations causing excessive padding [S1, unofficial]. Use as a "damage control" measure when greedy packing fails or increases memory requirements [S2].
**When not to use:** Avoid as a primary packing strategy for sparse datasets where it may not fully recover overhead [S2].

## Background
Originating from research on memory-efficient volume rendering of medical image data, this method was introduced to address the inefficiencies of greedy packing algorithms that produce mixed aspect ratios [S1, unofficial][S2]. It is used in hybrid CPU-GPU approaches for volume rendering to optimize 3D texture generation [S1, unofficial][S2].

## Sources
[S1] A Hybrid CPU-GPU Approach for Memory-Efficient Volume ..., https://www.researchgate.net/publication/408581180_A_Hybrid_CPU-GPU_Approach_for_Memory-Efficient_Volume_Rendering_of_Medical_Image_Data, fetched 2026-10-26 (unofficial)
[S2] A Hybrid CPU-GPU Approach for Memory-Efficient Volume Rendering of Medical Image Data, https://doi.org/10.24132/csrn.2026-d53, fetched 2026-10-26
