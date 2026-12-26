# UDF Extraction via Minimal Direction Field

Also called: Minimal Direction Field (MDF), UDF Extraction, v* optimization

## Overview
This method extracts an Unoriented Distance Field (UDF) from a Directed Distance Field (DDF) by optimizing a field $v^*: B \rightarrow S^2$, where $B$ is the bounding box and $S^2$ is the unit sphere [S1]. The resulting Minimal Direction Field (MDF), $v^*$, points to the closest point on the surface $S$ [S1]. Unlike directly fitting a UDF, this approach requires handling local minima for $v^*$ and non-visible directions [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A trained DDF providing visibility $\xi$ and depth $d$ [S1].
*   **Output:** A direction field $v^*(p)$ for each query point $p \in B$, and the derived UDF value $UDF(p) = d(p, v^*(p))$ [S1].

**Data Structures:**
*   **Direction Field $v^*$:** A field mapping query points to unit vectors in $S^2$ [S1]. Implemented as a neural network (e.g., SIREN) or lookup table outputting three values constrained to unit length [G].

**Steps:**
1.  **Initialize:** Set initial values for $v^*(p)$ across the domain $B$ [G].
2.  **Optimize:** Update $v^*(p)$ by minimizing an objective that rewards high visibility $\xi$ and low depth $d$ for the current direction [S1].
3.  **Evaluate:** Compute the final UDF value at each point using the optimized direction [S1].

**Formulas:**
*   **UDF Definition:** $UDF(p) = d(p, v^*(p))$ [S1].
*   **Normal Relation:** When surface normals $n$ are available, the optimal direction aligns with the negative normal: $v^*(p) = -n(p, v^*(p))$ [S1].

**Parameters:**
*   **Optimization Hyperparameters:** Learning rate and iteration counts are not specified [G].
*   **Weighting Scales:** Temperature $\eta_T$ and maximum inverse depth scale $\epsilon_s$ are used in DDF fitting to upweight small distances with high visibility, but their exact values for UDF extraction are not given [S1].

**Edge Cases and Pitfalls:**
*   **Local Minima:** The optimization landscape for $v^*$ contains local minima that require careful initialization or scheduling [S1].
*   **Non-visible Directions:** Directions with low visibility $\xi$ must be excluded or penalized, as they do not correspond to surface intersections [S1].
*   **Discontinuities:** $v^*$ exhibits discontinuities at the surface $S$ and along the medial surface of $S$ within $B$ [S1]. At medial axis points, multiple valid directions exist, creating ambiguity [S1].

## Subtopics

### [UDF Extraction via Candidate Directions](17903-udf-extraction-via-candidate-directions.md)
This variant estimates the UDF value and optimal direction $v^*$ by generating $K_c$ candidate directions via a small SIREN network, computing their distances and visibility, and aggregating them with softmax weights. It sets itself apart from the base method by explicitly optimizing candidate directions rather than relying on gradient-based backpropagation, which reduces noise. Choose this variant when stable direction estimation is prioritized over direct optimization [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Strengths:** Converts a DDF into a robust UDF estimate while explicitly modeling surface proximity [S1].
*   **Limitations:** Sensitive to local minima during optimization and suffers from directional ambiguity at medial axes [S1].
*   **When to use:** When a UDF is required from a DDF and explicit direction optimization is preferred over gradient-based backpropagation [G].
*   **When not to use:** When the scene contains complex medial structures that cause discontinuous direction fields, or when computational budget for iterative optimization is limited [G].

## Background
*   **Origin:** Introduced in "Probabilistic Directed Distance Fields for Ray-Based Shape Representations" [S1].
*   **History:** Developed as a component of the DDF framework for ray-based shape representations [S1].
*   **Usage:** Applied in single-image 3D reconstruction (SI3DR) and multi-object scene composition [S1].

## Sources
[S1] Probabilistic Directed Distance Fields for Ray-Based Shape Representations, https://doi.org/10.1109/tpami.2025.3594225, fetched 2026-10-29
