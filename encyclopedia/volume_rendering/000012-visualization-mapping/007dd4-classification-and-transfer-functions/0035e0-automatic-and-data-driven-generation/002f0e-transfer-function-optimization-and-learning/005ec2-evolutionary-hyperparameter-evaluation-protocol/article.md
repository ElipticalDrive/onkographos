# Evolutionary Hyperparameter Evaluation Protocol

Also called: Elo-based Configuration Ranking, Population/Iteration Analysis, IntuiTF MLLM-Guided Optimization Process

## Overview
The Evolutionary Hyperparameter Evaluation Protocol is a systematic procedure for assessing how evolutionary algorithm hyperparameters—specifically population size and iteration count—affect the quality of transfer function optimization [S1, unofficial]. It ranks transfer function candidates using an Elo rating system to determine optimal configuration settings [S1, unofficial]. Unlike methods that optimize transfer functions for a specific scene, this protocol evaluates the optimization process itself, identifying which hyperparameter configurations yield the most stable and high-quality results under varying computational budgets [S1, unofficial].

## How it works
**Inputs:**
*   A set of hyperparameter configurations $K = \{k_1, k_2, \dots, k_c\}$, where each configuration $k_i$ defines a population size $m_i$ and an iteration limit $n_i$ [S1, unofficial].
*   An evolutionary optimizer capable of generating a population of transfer function candidates [S1, unofficial].
*   An MLLM-based evaluator capable of pairwise comparative assessment of transfer functions [S1, unofficial].

**Outputs:**
*   A ranking of hyperparameter configurations based on the average Elo ranking of their representative individuals [S1, unofficial].
*   Optimal population size and iteration count recommendations based on computational constraints [S1, unofficial].

**Data Structures:**
*   **Configuration Representatives:** A mapping from configuration ID to a list of its top 10 individuals [S1, unofficial].
*   **Comparison Pool:** A flat list containing all representatives extracted from all configurations [S1, unofficial].
*   **Elo Ratings:** A mapping from individual ID to Elo score $R$, initialized to $1500$ [G].

**Steps:**
1.  **Run Optimizers:** For each hyperparameter configuration $k_i \in K$, run the evolutionary optimizer for $n_i$ iterations [S1, unofficial].
2.  **Extract Representatives:** From the final population of each configuration $k_i$, select the top 10 individuals based on their fitness scores [S1, unofficial].
3.  **Create Comparison Pool:** Combine all representatives from all configurations into a single pool $P_{all}$ [S1, unofficial].
4.  **Compute Elo Ratings:** Apply the Elo rating method to $P_{all}$ to compute ratings and rankings for every individual [S1, unofficial].
    *   Individuals are paired for pairwise comparison [S1, unofficial].
    *   The MLLM evaluator performs comparative assessment to determine the superior candidate in each pair [S1, unofficial].
    *   Ratings are updated based on the comparison outcome [G].
5.  **Calculate Configuration Quality:** For each configuration $k_i$, compute the average ranking of its 10 representatives within $P_{all}$ [S1, unofficial].
6.  **Rank Configurations:** Rank the configurations $k_i$ by their average representative ranking [S1, unofficial]. Lower average rankings indicate superior optimization outcomes [S1, unofficial].

**Formulas:**
*   **Elo Update:** For a match between individual $A$ (rating $R_A$) and $B$ (rating $R_B$), with outcome $S_A$ (1 for win, 0.5 for draw, 0 for loss):
    $$ R_A' = R_A + K \cdot (S_A - E_A) $$
    $$ E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}} $$
    Where $K$ is the K-factor [G].
*   **Effective Cost per Iteration:**
    $$ C_{iter} = (\log_2(m) + 2) \cdot T $$
    Where $m$ is the population size and $T$ is the average API response time [S1, unofficial].
*   **Total Runtime:**
    $$ T_{total} \approx n \cdot \log_2(m) \cdot T $$
    Where $n$ is the iteration count [S1, unofficial].

**Parameters:**
*   **Population Size ($m$):** Tested values: 10, 25, 50, 100, 200 [S1, unofficial].
    *   Recommended: 25-50 for constrained resources; 100-200 for abundant resources [S1, unofficial].
*   **Iteration Count ($n$):** Recommended 20-30 for constrained resources [S1, unofficial].
    *   Quality becomes acceptable within 6 iterations and stabilizes around 10-15 iterations [S1, unofficial].
*   **API Response Time ($T$):** Treated as a constant [S1, unofficial]. Empirically measured at approximately 90 seconds per iteration for $m=50$ [S1, unofficial].
*   **Cost per Round:** Approximately $0.23 USD per LLM API call round using Gemini 2.0 Flash [S1, unofficial].

**Pitfalls:**
*   **Small Populations:** Populations of size 10 and 25 improve rapidly in early stages but converge quickly with unstable rankings [S1, unofficial].
*   **Large Populations:** Require significantly more computational resources due to the $n \log_2(m)$ API call budget per iteration [S1, unofficial].
*   **API Latency:** The dominant cost is external API communication rather than local computation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evolutionary_hyperparameter_evaluation_protocol(configurations, optimizer, mllm_evaluator):
    """
    configurations: List of dicts with 'm' (population size) and 'n' (iterations)
    optimizer: Function that runs evolutionary optimization and returns final population
    mllm_evaluator: Function that performs pairwise comparative assessment
    """
    all_representatives = []
    config_reps = {}

    # Step 1 & 2: Run optimizers and extract top 10 representatives
    for cfg_id, cfg in enumerate(configurations):
        m = cfg['m']
        n = cfg['n']
        
        # Run the evolutionary optimizer
        final_population = optimizer.run(m, n)
        
        # Select top 10 individuals by fitness
        top_10 = sorted(final_population, key=lambda x: x.fitness, reverse=True)[:10]
        
        config_reps[cfg_id] = top_10
        all_representatives.extend(top_10)

    # Step 3 & 4: Compute Elo ratings on the comparison pool
    ratings = {ind.id: 1500.0 for ind in all_representatives}
    K = 32  # Standard K-factor [G]
    
    # Iterative Elo updates until convergence [G]
    for _ in range(100):
        # Generate pairs for comparison [G]
        pairs = []
        for i in range(0, len(all_representatives) - 1, 2):
            pairs.append((all_representatives[i], all_representatives[i+1]))
            
        for a, b in pairs:
            # MLLM performs pairwise comparative assessment [S1, unofficial]
            winner = mllm_evaluator.compare(a, b)
            loser = b if winner == a else a
            
            R_a, R_b = ratings[a.id], ratings[b.id]
            E_a = 1.0 / (1.0 + 10.0 ** ((R_b - R_a) / 400.0))
            E_b = 1.0 - E_a
            
            S_a = 1.0 if winner == a else 0.0
            ratings[a.id] += K * (S_a - E_a)
            ratings[b.id] += K * ((1 - S_a) - E_b)

    # Compute global ranks (1 = best)
    sorted_inds = sorted(all_representatives, key=lambda x: ratings[x.id], reverse=True)
    ranks = {ind.id: i + 1 for i, ind in enumerate(sorted_inds)}

    # Step 5: Calculate average ranking for each configuration
    config_avg_ranks = {}
    for cfg_id, reps in config_reps.items():
        avg_rank = sum(ranks[ind.id] for ind in reps) / len(reps)
        config_avg_ranks[cfg_id] = avg_rank

    # Step 6: Rank configurations (lower average rank is better)
    ranked_configs = sorted(config_avg_ranks.items(), key=lambda x: x[1])
    
    return ranked_configs
```

## Operating characteristics
*   **Time Complexity:** The fitness evaluation phase has a time complexity of $O(n \log_2 m)$, where $n$ is the iteration count and $m$ is the population size [S1, unofficial]. Volume rendering and crossover/mutation operations have $O(1)$ overhead per iteration due to full parallelization [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** For a population of 50, each iteration takes approximately 90 seconds [S1, unofficial]. The cost for one round of LLM API calls is approximately $0.23 USD using Gemini 2.0 Flash [S1, unofficial].
*   **Scaling:** Larger populations (100-200) achieve more stable improvements with continued iterations, while smaller populations (10-25) show early rapid gains but unstable convergence [S1, unofficial].
*   **Strengths:** Provides a quantitative basis for selecting hyperparameters based on computational budget. Effective for MLLM-guided optimization where API costs are significant [S1, unofficial].
*   **Limitations:** High computational cost and latency due to LLM API calls [S1, unofficial].
*   **When to Use:** When optimizing transfer functions using evolutionary algorithms with MLLM-based fitness evaluation, especially when computational resources (API calls) are limited [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
The protocol was introduced in the IntuiTF framework for MLLM-guided transfer function optimization in direct volume rendering [S1, unofficial]. It addresses the need to balance optimization quality with the high cost of LLM API calls [S1, unofficial]. The method uses the Elo rating system, commonly used in chess and gaming, to rank transfer function candidates comparatively rather than absolutely [S1, unofficial].

## Sources
[S1] IntuiTF: MLLM-Guided Transfer Function Optimization for Direct Volume Rendering, https://arxiv.org/abs/2506.18407v2, fetched 2026-10-26 (unofficial)
