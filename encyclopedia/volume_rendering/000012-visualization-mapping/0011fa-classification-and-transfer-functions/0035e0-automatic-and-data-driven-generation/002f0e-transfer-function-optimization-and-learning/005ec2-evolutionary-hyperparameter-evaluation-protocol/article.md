# Evolutionary Hyperparameter Evaluation Protocol

Also called: Elo-based Configuration Ranking, Population/Iteration Analysis, IntuiTF MLLM-Guided Optimization Process

## Overview
The Evolutionary Hyperparameter Evaluation Protocol is a systematic procedure for assessing how evolutionary algorithm hyperparameters—specifically population size and iteration count—affect the quality of transfer function optimization [S1, unofficial]. It ranks transfer function candidates using an Elo rating system to determine optimal configuration settings [S1, unofficial]. Unlike methods that optimize transfer functions for a specific scene, this protocol evaluates the *optimization process itself*, identifying which hyperparameter configurations yield the most stable and high-quality results under varying computational budgets [S1, unofficial]. It is distinct from sibling methods like [VWS-optimized Transfer Function Optimization](7420-vws-optimized-transfer-function-optimization.md) by focusing on the meta-analysis of the evolutionary search strategy rather than the fitness function design [S1, unofficial].

## How it works
**Inputs:**
*   A set of hyperparameter configurations $K = \{k_1, k_2, \dots, k_c\}$, where each configuration $k_i$ defines a population size $m_i$ and an iteration limit $n_i$ [S1, unofficial].
*   An evolutionary optimizer capable of generating a population of transfer function candidates [S1, unofficial].
*   An MLLM-based evaluator (e.g., IntuiTF) capable of pairwise comparison of transfer functions [S1, unofficial].

**Outputs:**
*   A ranking of hyperparameter configurations based on the average Elo ranking of their representative individuals [S1, unofficial].
*   Optimal population size and iteration count recommendations based on computational constraints [S1, unofficial].

**Data Structures:**
*   **Configuration Pool:** A list of all top individuals extracted from all configurations.
*   **Elo Ratings:** A mapping from individual ID to Elo score $R$. Initial rating $R_0$ is typically 1500 [G].
*   **Comparison Matrix:** Implicitly handled by the Elo update logic; pairs are selected for comparison [S1, unofficial].

**Steps:**
1.  **Run Optimizers:** For each hyperparameter configuration $k_i \in K$, run the evolutionary optimizer for $n_i$ iterations.
2.  **Extract Representatives:** From the final population of each configuration $k_i$, select the top 10 individuals based on their fitness scores (or initial heuristic ranking) [S1, unofficial]. Let $P_i$ be the set of these 10 individuals.
3.  **Create Comparison Pool:** Combine all representatives from all configurations into a single pool $P_{all} = \bigcup_{i=1}^{c} P_i$ [S1, unofficial].
4.  **Compute Elo Ratings:** Apply the Elo rating method to $P_{all}$ to compute ratings and rankings for every individual [S1, unofficial].
    *   Individuals are paired for comparison.
    *   The MLLM evaluator determines the winner of each pair.
    *   Ratings are updated based on the outcome and expected score [S1, unofficial].
5.  **Calculate Configuration Quality:** For each configuration $k_i$, compute the average ranking of its 10 representatives in $P_{all}$ [S1, unofficial].
6.  **Rank Configurations:** Rank the configurations $k_i$ by their average representative ranking. Lower average rankings indicate superior optimization outcomes [S1, unofficial].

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
*   **API Response Time ($T$):** Treated as a constant. Empirically measured at ~90 seconds per iteration for $m=50$ [S1, unofficial].
*   **Cost per Round:** Approximately $0.23 USD per LLM API call round using Gemini 2.0 Flash [S1, unofficial].

**Pitfalls:**
*   **Small Populations:** Populations of size 10 and 25 improve rapidly in early stages but converge quickly with unstable rankings [S1, unofficial].
*   **Large Populations:** Require significantly more computational resources due to the $n \log_2(m)$ complexity of Elo rating calculations [S1, unofficial].
*   **API Latency:** The dominant cost is external API communication, not local computation [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evolutionary_hyperparameter_evaluation_protocol(configurations, optimizer, evaluator):
    """
    configurations: List of dicts, each with 'population_size' (m) and 'iterations' (n)
    optimizer: Function that runs evolutionary optimization and returns final population
    evaluator: Function that performs pairwise Elo comparisons on individuals
    """
    all_representatives = []
    config_representatives = {} # Map config_id -> list of individuals

    # Step 1 & 2: Run optimizers and extract top 10 representatives
    for config_id, config in enumerate(configurations):
        m = config['population_size']
        n = config['iterations']
        
        # Run the evolutionary optimizer
        final_population = optimizer.run(m, n)
        
        # Select top 10 individuals (assuming fitness is available)
        # Note: In the source, these are "quality representatives"
        top_10 = select_top_k(final_population, k=10)
        
        config_representatives[config_id] = top_10
        all_representatives.extend(top_10)

    # Step 3 & 4: Compute Elo ratings for all representatives
    # Initialize ratings
    ratings = {ind.id: 1500 for ind in all_representatives}
    
    # Perform Elo comparisons
    # The source implies a comprehensive comparison pool where individuals are paired
    # The complexity is log2(m) + 2 rounds per individual per iteration of the evaluator
    # Here we simulate the final ranking computation
    elo_ratings = evaluator.compute_elo_ratings(all_representatives, ratings)
    
    # Step 5: Calculate average ranking for each configuration
    config_avg_rankings = {}
    for config_id, reps in config_representatives.items():
        # Get ranks from the global pool
        ranks = [elo_ratings[ind.id]['rank'] for ind in reps]
        avg_rank = sum(ranks) / len(ranks)
        config_avg_rankings[config_id] = avg_rank

    # Step 6: Rank configurations
    # Lower average ranking is better
    ranked_configs = sorted(config_avg_rankings.items(), key=lambda x: x[1])
    
    return ranked_configs
```

## Operating characteristics
*   **Time Complexity:** The fitness evaluation phase has a time complexity of $O(n \log_2 m)$, where $n$ is the iteration count and $m$ is the population size [S1, unofficial]. Volume rendering and crossover/mutation operations have $O(1)$ overhead per iteration due to full parallelization [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** For a population of 50, each iteration takes approximately 90 seconds [S1, unofficial]. The cost for one round of LLM API calls is approximately $0.23 USD using Gemini 2.0 Flash [S1, unofficial].
*   **Scaling:** Larger populations (100-200) achieve more stable improvements with continued iterations, while smaller populations (10-25) show early rapid gains but unstable convergence [S1, unofficial].
*   **Strengths:** Provides a quantitative basis for selecting hyperparameters based on computational budget. Effective for MLLM-guided optimization where API costs are significant [S1, unofficial].
*   **Limitations:** High computational cost due to LLM API calls. Relies on the quality of the MLLM evaluator [S1, unofficial].
*   **When to Use:** When optimizing transfer functions using evolutionary algorithms with MLLM-based fitness evaluation, especially when computational resources (API calls) are limited [S1, unofficial].
*   **When Not to Use:** When real-time optimization is required, or when the fitness function can be evaluated deterministically without LLMs [S1, unofficial].

## Background
The protocol was introduced in the IntuiTF framework for MLLM-guided transfer function optimization in direct volume rendering [S1, unofficial]. It addresses the need to balance optimization quality with the high cost of LLM API calls [S1, unofficial]. The method uses the Elo rating system, commonly used in chess and gaming, to rank transfer function candidates comparatively rather than absolutely [S1, unofficial].

## Sources
[S1] IntuiTF: MLLM-Guided Transfer Function Optimization for Direct Volume Rendering, https://arxiv.org/abs/2506.18407v2, fetched 2026-10-26 (unofficial)
