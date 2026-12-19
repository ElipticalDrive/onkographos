# MLLM-Guided Transfer Function Optimization

Also called: IntuiTF

## Overview
MLLM-Guided Transfer Function Optimization (IntuiTF) is an evolutionary optimization method that uses a Multimodal Large Language Model (MLLM) as a perceptual evaluator to guide the search for optimal transfer functions in direct volume rendering [S1, unofficial]. It solves the problem of aligning rendered visualizations with complex human preferences by converting qualitative pairwise comparisons into quantitative fitness scores via an Elo rating system [S1, unofficial]. It differs from gradient-based optimization by using an evolutionary algorithm that relies on MLLM-derived fitness rather than explicit mathematical loss functions [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A population of $n$ candidate transfer functions (TFs), typically parameterized as a set of Gaussian components with position $\mu_i$ and shape parameters [S1, unofficial]. User intents expressed via text prompts or reference images [S1, unofficial].
*   **Output:** An optimized transfer function that maximizes the fitness score derived from MLLM evaluations [S1, unofficial].

**Data Structures**
*   **Transfer Function Representation:** Defined by a set of Gaussian components [S1, unofficial]. Each component $i$ is characterized by parameters including position $\mu_i$ and other shape parameters [S1, unofficial].
*   **Elo Rating State:** Each TF $i$ maintains a scalar Elo score $\sigma_i \in \mathbb{R}$, initialized to 1600 [S1, unofficial].
*   **Evaluator Inputs:** The MLLM evaluator takes three inputs: (1) a pair of volume-rendered images for comparison, (2) evaluation aspects (information richness, feature discrimination, color harmony, text intent alignment, visual intent alignment), and (3) user intents expressed via text or reference images [S1, unofficial].
*   **Evaluator Output:** A discrete decision from three options: 1. Left (object 1) is better; 2. Right (object 2) is better; 3. Cannot decide [S1, unofficial].

**Algorithm Steps**
1.  **Initialization:** Initialize a population of $n$ transfer functions. Set each TF's Elo score $\sigma_i = 1600$ [S1, unofficial].
2.  **Evolutionary Loop:** Repeat for a specified number of generations `max_gen`:
    a.  **Pairwise Comparison (Swiss-System Tournament):**
        i.  Conduct $\lceil \log_2(n) \rceil + 2$ rounds of pairwise comparisons [S1, unofficial].
        ii. In each round, pair TFs with similar Elo ratings while avoiding repeated matchups [S1, unofficial].
        iii. Render the volume using both TFs to produce a pair of images for comparison [S1, unofficial].
        iv. Input the rendered images, evaluation aspects, and user intents to the MLLM evaluator [S1, unofficial].
        v. Obtain the outcome $S_{ij}$: 1 if left (i) is better, 0 if right (j) is better, 0.5 if cannot decide [S1, unofficial].
    b.  **Elo Rating Update:**
        i.  Calculate the expected outcome $E_{ij}$ (probability $i$ is better than $j$) using Eq. 1:
        $$ E_{ij} = \left(1 + 10^{(\sigma_j - \sigma_i)/400}\right)^{-1} $$
        ii. Calculate the rating adjustment $\Delta$ using Eq. 2:
        $$ \Delta = K \cdot (S_{ij} - E_{ij}) $$
        where $K = 32$ is the rating adjustment factor [S1, unofficial].
        iii. Update scores based on the winner: if $S_{ij} = 1$, set $\sigma_i \leftarrow \sigma_i + \Delta$ and $\sigma_j \leftarrow \sigma_j - \Delta$ [S1, unofficial]. If $S_{ij} = 0$, set $\sigma_j \leftarrow \sigma_j + \Delta$ and $\sigma_i \leftarrow \sigma_i - \Delta$ [S1, unofficial]. If $S_{ij} = 0.5$, skip the update [S1, unofficial].
    c.  **Fitness Calculation:**
        i.  Rank the population based on current Elo scores $\sigma$ (highest score = rank 1) [S1, unofficial].
        ii. Calculate the dynamic selection pressure `current_pressure` using Eq. 3:
        $$ \text{current\_pressure} = \text{min\_pressure} + (\text{max\_pressure} - \text{min\_pressure}) \cdot (\text{progress})^k $$
        where $\text{progress} = \min(1.0, \text{current\_gen} / \text{max\_gen})$ [S1, unofficial].
        iii. Calculate fitness for each TF $i$ with rank $r_i$:
        $$ \text{fitness}_i = (n - r_i + 1)^{\text{current\_pressure}} $$
        This scaling widens the fitness gap between high and low-ranked functions as iterations progress [S1, unofficial].
    d.  **Selection and Variation:**
        i.  Select parents for the next generation using the calculated fitness scores [S1, unofficial].
        ii. Apply crossover and mutation operators to generate new TFs. The rates and specific parameters mutated depend on the current interaction stage (see Operating characteristics) [S1, unofficial].

**Parameters**
*   $K = 32$: Elo rating adjustment factor [S1, unofficial].
*   $\text{min\_pressure} = 1.2$: Minimum selection pressure exponent [S1, unofficial].
*   $\text{max\_pressure} = 4.0$: Maximum selection pressure exponent [S1, unofficial].
*   $k = 2.0$: Exponent controlling the speed of pressure increase [S1, unofficial].
*   Initial Elo Score: 1600 [S1, unofficial].

**Edge Cases and Pitfalls**
*   **"Cannot Decide" Outcome:** The sources specify the three options but do not detail the handling of the "Cannot decide" case in the Elo update logic [S1, unofficial]. Implementers must define a default behavior (e.g., skip the update or treat as a draw with $S=0.5$) [G].
*   **Freezing Components:** During refinement, freezing Gaussian components requires careful management of the parameter vector to ensure only selected components evolve [S1, unofficial].
*   **Precision:** Elo rating differences remain relatively constant throughout the evolutionary process, while actual visualization quality distribution changes significantly, necessitating the dynamic pressure scaling [S1, unofficial].

**Pseudocode**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

class TransferFunction:
    def __init__(self, params):
        self.params = params
        self.elo_score = 1600.0

def render_volume(tf, volume_data):
    # External volume renderer call. Returns 2D image array.
    pass

def mllm_evaluate(img1, img2, aspects, user_intent):
    # External MLLM call. Returns 1 if img1 better, 0 if img2 better, 0.5 if cannot decide.
    pass

def get_swiss_pairs(population, used_pairs):
    """Pairs TFs with similar Elo ratings while avoiding repeated matchups."""
    sorted_tfs = sorted(population, key=lambda tf: tf.elo_score, reverse=True)
    pairs = []
    for i in range(len(sorted_tfs) - 1):
        for j in range(i + 1, len(sorted_tfs)):
            idx_i = population.index(sorted_tfs[i])
            idx_j = population.index(sorted_tfs[j])
            pair_key = (min(idx_i, idx_j), max(idx_i, idx_j))
            if pair_key not in used_pairs:
                pairs.append((idx_i, idx_j))
                used_pairs.add(pair_key)
                if len(pairs) >= len(population) // 2:
                    return pairs
    return pairs

def apply_evolutionary_ops(parent, population, stage, gen, max_gen, frozen_mask=None):
    """Applies stage-specific crossover and mutation."""
    child = TransferFunction(parent.params.copy())
    # Stage-specific rates per evidence
    if stage == "Exploration":
        crossover_rate = 0.9 * (1 - gen / max_gen)
        mutation_rate = 0.8 * (1 - gen / max_gen)
    elif stage == "Customization":
        crossover_rate = 0.95
        mutation_rate = 0.3
    else:  # Refinement
        crossover_rate = 0.8
        mutation_rate = 0.2
    # Standard evolutionary operators applied to child.params
    # If frozen_mask is provided, skip mutation for frozen indices
    return child

def get_current_stage(gen, max_gen):
    """Determines interaction stage based on generation progress."""
    if gen < max_gen / 3:
        return "Exploration"
    elif gen < 2 * max_gen / 3:
        return "Customization"
    else:
        return "Refinement"

def mllm_guided_optimization(population, volume_data, user_intent, max_gen, aspects):
    n = len(population)
    K = 32
    min_pressure = 1.2
    max_pressure = 4.0
    k = 2.0
    used_pairs = set()

    for gen in range(max_gen):
        progress = min(1.0, gen / max_gen)
        current_pressure = min_pressure + (max_pressure - min_pressure) * (progress ** k)
        stage = get_current_stage(gen, max_gen)
        num_rounds = math.ceil(math.log2(n)) + 2

        for round_idx in range(num_rounds):
            pairs = get_swiss_pairs(population, used_pairs)
            for i_idx, j_idx in pairs:
                tf_i = population[i_idx]
                tf_j = population[j_idx]

                img_i = render_volume(tf_i, volume_data)
                img_j = render_volume(tf_j, volume_data)

                outcome = mllm_evaluate(img_i, img_j, aspects, user_intent)
                if outcome == 0.5:
                    continue

                sigma_i, sigma_j = tf_i.elo_score, tf_j.elo_score
                E_ij = (1 + 10**((sigma_j - sigma_i) / 400))**-1
                delta = K * (outcome - E_ij)

                if outcome == 1:
                    tf_i.elo_score += delta
                    tf_j.elo_score -= delta
                else:
                    tf_j.elo_score += delta
                    tf_i.elo_score -= delta

        sorted_population = sorted(population, key=lambda tf: tf.elo_score, reverse=True)
        fitnesses = []
        for rank, tf in enumerate(sorted_population):
            fitnesses.append((n - rank + 1) ** current_pressure)

        total_fitness = sum(fitnesses)
        new_population = []
        for _ in range(n):
            r = random.uniform(0, total_fitness)
            cumulative = 0
            for idx, tf in enumerate(sorted_population):
                cumulative += fitnesses[idx]
                if r <= cumulative:
                    # In Refinement stage, user selects ROI, system identifies features,
                    # and creates a frozen mask for non-selected Gaussian components.
                    frozen_mask = None
                    if stage == "Refinement":
                        frozen_mask = get_frozen_mask_from_roi_click() # [G]
                    child = apply_evolutionary_ops(tf, population, stage, gen, max_gen, frozen_mask)
                    new_population.append(child)
                    break
        population = new_population

    return sorted(population, key=lambda tf: tf.elo_score, reverse=True)[0]
```

## Operating characteristics
*   **Time Complexity:** The method requires $O(n \log n)$ comparisons per generation due to the Swiss-system tournament, with each comparison involving volume rendering and an MLLM inference call [S1, unofficial].
*   **Memory Complexity:** Memory usage is dominated by storing the population of TFs, their Elo scores, and the MLLM model weights [G].
*   **Strengths:** Aligns with human perceptual preferences (aesthetics, feature discrimination) that are difficult to define mathematically [S1, unofficial]. Supports interactive refinement through user clicks and text prompts [S1, unofficial]. The dynamic pressure mechanism helps balance exploration (early stages) and exploitation (late stages) [S1, unofficial].
*   **Limitations:** Computational cost is high due to rendering and MLLM calls per generation [S1, unofficial]. "Cannot decide" outcomes reduce the efficiency of the Elo rating updates [S1, unofficial].
*   **When to use:** When visual quality and user intent alignment are more important than computational speed, and when the user has specific aesthetic or structural requirements that are hard to encode as loss functions [G].
*   **When not to use:** For real-time interactive visualization where latency is critical, or when the user has no specific intent and standard automatic TF generation suffices [G].

## Background
The method was introduced in the paper "IntuiTF: MLLM-Guided Transfer Function Optimization for Direct Volume Rendering" [S1, unofficial]. It integrates concepts from evolutionary algorithms, Elo rating systems commonly used in competitive chess, and modern MLLM capabilities for visual-textual reasoning to automate transfer function design [S1, unofficial].

## Sources
[S1] IntuiTF: MLLM-Guided Transfer Function Optimization for Direct Volume Rendering, https://arxiv.org/abs/2506.18407v2, fetched 2026-10-26 (unofficial)
