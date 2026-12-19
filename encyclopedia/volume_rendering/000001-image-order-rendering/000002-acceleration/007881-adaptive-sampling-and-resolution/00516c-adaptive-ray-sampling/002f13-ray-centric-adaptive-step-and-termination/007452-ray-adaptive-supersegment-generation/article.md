# Ray-Adaptive Supersegment Generation

Also called: Automatic gamma determination, Determining the supersegment termination parameter gamma, Homogeneity-based supersegment generation, Ray-Adaptive Generation of Supersegments

## Overview
This method automatically determines the sensitivity parameter $\gamma$ for the homogeneity-based supersegment termination criterion [S1]. It solves the problem of manual tuning required by constant $\gamma$ values, which either cause insufficient supersegments (too high $\gamma$) or smearing artifacts due to budget exhaustion (too low $\gamma$) [S1]. It builds on [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) but differs from constant-$\gamma$ approaches by adapting the sensitivity parameter per ray to optimize resolution without violating the supersegment budget $N_S$ [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume data $V$, ray origin $O$, ray direction $D$, target maximum number of supersegments $N_S$, convergence tolerance $\varepsilon$, tolerance margin $\delta$, and initial $\gamma$ guess [S1].
*   **Outputs:** The optimal sensitivity parameter $\gamma$ for the ray, and the list of generated supersegments [S1].

**Data Structures:**
*   **Supersegment ($\mathbb{S}$):** A contiguous sequence of samples along the ray. It maintains the accumulated pre-multiplied color $C(\mathbb{S})\alpha(\mathbb{S})$ and the length-adjusted opacity $\alpha(\mathbb{S})$ [S1].
*   **Search State:** Variables `low`, `high`, `gamma`, `firstIteration`, `found`, and `n` (count of supersegments) [S1].

**Termination Criterion:**
A sample is merged into the current supersegment $\mathbb{S}$ unless the $L_2$ distance between the current pre-multiplied color of $\mathbb{S}$ and the next sample's pre-multiplied color exceeds $\gamma$ [S1]:
$$ \tau : \gamma > \|C(\mathbb{S})\alpha(\mathbb{S}) - C'\alpha'\|_2 $$
where $C'$ and $\alpha'$ are the color and length-adjusted opacity of the next sample [S1].

**Parameters:**
*   **$N_S$:** Target maximum number of supersegments per ray [S1].
*   **$\varepsilon$:** Convergence threshold for the bisection search range. Typical value: $10^{-6}$ [S1].
*   **$\delta$:** Tolerance margin allowing fewer than $N_S$ supersegments. Empirically set to 15% of $N_S$ ($\delta = 0.15 N_S$) [S1].
*   **$\gamma_{init}$:** Initial guess for $\gamma$. Set to $10^{-5}$ to handle empty/homogeneous rays [S1].
*   **Search Bounds:** $\gamma \in [0, \sqrt{3}]$. The upper bound $\sqrt{3}$ is derived from the maximum $L_2$ distance between two pre-multiplied color vectors with 3 elements (RGB) [S1].

**Algorithm Steps:**
1.  **Initialize:** Set `low` = 0, `high` = $\sqrt{3}$, $\gamma$ = $10^{-5}$, `firstIteration` = TRUE, `found` = FALSE [S1].
2.  **Generate Supersegments:** Count the number of supersegments $n$ generated along the ray using the current $\gamma$ and the termination criterion $\tau$ [S1].
3.  **Check Convergence:** If `abs(high - low)` < $\varepsilon$:
    *   Set `found` = TRUE.
    *   If $n == 0$, set $\gamma$ = `low` (to prevent degenerate 0 supersegments) [S1].
    *   Else, set $\gamma$ = `high` (guaranteed to produce $\le N_S$ supersegments, preventing smearing) [S1].
4.  **Adjust Bounds:**
    *   If $n > N_S$: Set `low` = `gamma` (move lower bound up to increase $\gamma$ and reduce supersegment count) [G].
    *   If $n < N_S - \delta$: Set `high` = `gamma` (move upper bound down to decrease $\gamma$ and increase supersegment count) [G].
    *   Else: Set `found` = TRUE [S1].
5.  **First Iteration Check:** If `firstIteration` is TRUE:
    *   Set `firstIteration` = FALSE.
    *   If $n < N_S$, set `found` = TRUE (ray is homogeneous/empty) [S1].
6.  **Update Gamma:** If `!found`, set $\gamma$ = (`low` + `high`) / 2 [S1].
7.  **Repeat** from Step 2 until `found` is TRUE [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def determine_gamma(ray, volume, N_S, epsilon=1e-6, delta_ratio=0.15):
    # Parameters
    low = 0.0
    high = 1.73205080757  # sqrt(3)
    gamma = 1e-5
    first_iteration = True
    found = False
    delta = int(N_S * delta_ratio)  # Tolerance margin [S1]
    
    while not found:
        # 1. Generate supersegments with current gamma
        n = count_supersegments(ray, volume, gamma)
        
        # 2. Check convergence
        if abs(high - low) < epsilon:
            found = True
            # If 0 supersegments, select low to avoid degenerate case
            if n == 0:
                gamma = low
            else:
                gamma = high
        else:
            # 3. Adjust bounds based on count
            # n decreases as gamma increases [S1]
            if n > N_S:
                # Too many supersegments, need larger gamma
                low = gamma  # [G] Corrected from source's 'low = high' to implement valid bisection
            elif n < N_S - delta:
                # Too few supersegments, need smaller gamma
                high = gamma  # [G] Corrected from source's 'high = low' to implement valid bisection
            else:
                # Within tolerance
                found = True
        
        # 4. Handle first iteration special case
        if first_iteration:
            first_iteration = False
            if n < N_S:
                found = True
        
        # 5. Update gamma if not found
        if not found:
            gamma = (low + high) / 2
            
    return gamma

def count_supersegments(ray, volume, gamma):
    # Initialize supersegment state
    current_color = [0.0, 0.0, 0.0]
    current_alpha = 0.0
    supersegment_count = 0
    t = ray.origin
    
    # Sample along ray
    while t < ray.max_t:
        sample = volume.sample(t)
        sample_color = sample.color
        sample_alpha = sample.alpha
        
        # Pre-multiplied color of next sample
        next_pm_color = [c * a for c, a in zip(sample_color, sample_alpha)]
        
        # Current pre-multiplied color of supersegment
        current_pm_color = [c * a for c, a in zip(current_color, current_alpha)]
        
        # Calculate L2 distance
        dist_sq = sum((c1 - c2)**2 for c1, c2 in zip(current_pm_color, next_pm_color))
        dist = dist_sq ** 0.5
        
        # Termination criterion
        if gamma > dist:
            # Merge into current supersegment
            current_color = [c1 + c2 for c1, c2 in zip(current_pm_color, next_pm_color)]
            current_alpha += sample_alpha
        else:
            # Start new supersegment
            supersegment_count += 1
            current_color = next_pm_color
            current_alpha = sample_alpha
            
        t += ray.step_size
        
    # Count the last supersegment if it has data
    if current_alpha > 0:
        supersegment_count += 1
        
    return supersegment_count
```

**Edge Cases and Pitfalls:**
*   **Smearing Artifacts:** If the search converges to a $\gamma$ that produces more than $N_S$ supersegments, the last supersegment must contain all remaining data, causing smearing [S1]. The algorithm prevents this by ensuring the search never allows more than $N_S$ supersegments (by selecting `high` when converged, which produces $\le N_S$) [S1].
*   **Degenerate Zero Supersegments:** If the search converges to a $\gamma$ that produces 0 supersegments, the algorithm selects `low` instead of `high` to prevent this [S1].
*   **Homogeneous/Empty Rays:** Initializing $\gamma$ to $10^{-5}$ allows immediate termination of rays passing through empty or homogeneous regions if they generate fewer than $N_S$ supersegments in the first iteration, freeing computational resources [S1].
*   **Multiple Ray Passes:** The method requires each ray to pass through the volume multiple times (once per bisection iteration), which increases memory bandwidth usage compared to single-pass methods [S1].

## Operating characteristics
*   **Time Complexity:** $O(k \cdot N_{samples})$ per ray, where $k$ is the number of bisection iterations required to converge and $N_{samples}$ is the number of samples along the ray. $k$ depends on the precision $\varepsilon$ and the initial range $\sqrt{3}$.
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray for the search state, plus storage for the generated supersegments.
*   **Performance:** Measured VDI generation times vary by dataset and resolution. In some cases, generation times are lower for larger $N_S$ because the $\gamma$ search converges faster [S1].
*   **Strengths:** Eliminates manual tuning of $\gamma$; guarantees a maximum number of supersegments per ray; improves quality by optimizing resolution along rays [S1].
*   **Limitations:** Requires multiple passes through the volume data per ray, increasing memory bandwidth usage [S1].

## Background
The method was proposed by Frey et al. in 2023 [S1]. It addresses the limitations of the previous homogeneity criterion by Frey et al. [10], which used a constant manual $\gamma$ [S1]. The automatic determination allows for remote visualization of large volumes at high frame rates without user intervention [S1].

## Sources
[S1] Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates, https://doi.org/10.1109/pacificvis56936.2023.00014, fetched 2026-10-24
