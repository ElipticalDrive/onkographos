# Reconstruction-aware Pruning Scheduler
## Overview
The Reconstruction-aware Pruning Scheduler (RPS) is a dynamic pruning strategy for 3D Gaussian Splatting that adaptively determines pruning timing and refining intervals based on reconstruction quality, addressing the instability of fixed-schedule pruning [S1, unofficial]. Unlike heuristic methods that prune at fixed iterations with preset ratios, RPS analyzes reconstruction loss to automatically identify optimal pruning times and progressively reduces the number of pruned primitives to adapt to scene complexity and redundancy levels [S1, unofficial].
## How it works
**Inputs and Outputs**
*   **Input:** Current model state $M_t$, current L1 reconstruction loss $L_1^{(t)}$, previous L1 reconstruction loss $L_1^{(t-1)}$, threshold $\beta$, maximum refinement interval $Iter_{max}$, current primitive count $N_{current}$, initial primitive count after densification $N_0$, and target primitive count $N_{target}$ [S1, unofficial].
*   **Output:** Updated model state $M_{t+1}$ and updated primitive count [S1, unofficial].

**Data Structures**
The method operates on the standard 3DGS primitive representation defined in [Pruning and Density Control](16215-pruning-and-density-control.md) [S1, unofficial]. It maintains scalar values for loss metrics and integer counts for primitives [G]. No specific bit-packing or complex data structures are defined beyond standard model parameters [S1, unofficial].

**Parameters**
*   $\beta$: Threshold for the L1 loss ratio criterion. Default value: $0.95$ [S1, unofficial].
*   $Iter_{max}$: Maximum refinement interval before forcing a pruning operation or stopping refinement. Default value: $2000$ iterations [S1, unofficial].
*   Frequency: The procedure is carried out every $500$ iterations until the pruning target is reached [S1, unofficial].
*   Termination: The process concludes after no more than $25,000$ iterations [S1, unofficial].

**Steps**
1.  **Check Reconstruction Quality:** Compare the current L1 loss $L_1^{(t)}$ with the previous loss $L_1^{(t-1)}$ [S1, unofficial].
    *   Condition: If $L_1^{(t)} \le \beta \cdot L_1^{(t-1)}$, the reconstruction quality has improved or stabilized sufficiently [S1, unofficial]. Proceed to Pruning.
    *   Otherwise, the reconstruction quality has degraded or failed to improve [S1, unofficial]. Proceed to Refinement.
2.  **Pruning Path:**
    *   Calculate the desired number of Gaussians $N(t)$ for the current pruning round $t$ using the dynamic pruning ratio formula:
        $$ N(t) = N_{current} - \frac{(N_0 - N_{target}) \cdot t}{2} $$
        Where $t$ is the pruning round index (starting from 1) [S1, unofficial].
    *   Calculate the pruning ratio $R(t)$:
        $$ R(t) = \frac{N_{current} - N(t)}{N_{current}} $$
    *   Execute the pruning step: $M_{t+1} = \text{prune}(M_t)$, removing primitives based on importance scores (specifically the Spatio-spectral Pruning Score defined in the source, though the scheduler itself manages the *when* and *how many*) [S1, unofficial].
3.  **Refinement Path:**
    *   Continue refining the current model $M_t$ (optimizing parameters without changing topology) until the condition $L_1^{(t)} \le \beta \cdot L_1^{(t-1)}$ is met or the maximum interval $Iter_{max}$ is reached [S1, unofficial].
    *   If $Iter_{max}$ is reached and the condition is not met, proceed to pruning to avoid optimization bottlenecks [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reconstruction_aware_pruning_scheduler(
    current_model, 
    current_loss, 
    previous_loss, 
    beta=0.95, 
    iter_max=2000, 
    n_current, 
    n_0, 
    n_target, 
    pruning_round_index
):
    """
    Determines whether to prune or refine the 3D Gaussian model based on reconstruction loss.
    
    Args:
        current_model: The current state of the 3D Gaussian model.
        current_loss: L1 reconstruction loss at current iteration.
        previous_loss: L1 reconstruction loss at previous check interval.
        beta: Threshold for loss improvement ratio.
        iter_max: Maximum number of refinement iterations allowed.
        n_current: Current number of Gaussian primitives.
        n_0: Number of Gaussians after complete densification.
        n_target: Preset target number of Gaussians.
        pruning_round_index: Integer index of the current pruning round (1, 2, ...).
        
    Returns:
        tuple: (next_model, action_taken)
               action_taken is 'prune', 'refine_complete', or 'prune_forced'.
    """
    # Step 1: Check reconstruction quality condition
    if current_loss <= beta * previous_loss:
        # Condition met: Proceed to pruning
        # Calculate desired number of Gaussians for this round
        # Formula: N(t) = N_current - (N_0 - N_target) * t / 2
        n_desired = n_current - ((n_0 - n_target) * pruning_round_index) / 2
        
        # Calculate pruning ratio (optional, for logging or internal logic)
        # R(t) = (N_current - N(t)) / N_current
        pruning_ratio = (n_current - n_desired) / n_current if n_current > 0 else 0
        
        # Execute pruning
        # [S1, unofficial] The prune() operation removes primitives to reach n_desired.
        # [G] Standard implementation: compute importance scores, sort, remove lowest until count matches n_desired.
        next_model = current_model  # [G] Replace with actual pruning logic
        return next_model, 'prune'
    else:
        # Condition not met: Proceed to refinement
        # Refine the model until criterion is met or iter_max is reached.
        # This is an iterative process within the training loop.
        refined_model = current_model
        iterations_passed = 0
        prev_loss_refine = previous_loss
        
        while iterations_passed < iter_max:
            # Perform one step of optimization/refinement
            # [G] Standard implementation: one step of Adam optimizer on Gaussian parameters
            refined_model = current_model  # [G] Replace with actual optimization step
            
            # Calculate new loss (requires rendering and comparison)
            # [G] Standard implementation: rasterize refined_model, compute L1 against ground truth image
            new_loss = current_loss  # [G] Replace with actual loss calculation
            
            # Check if condition is now met
            if new_loss <= beta * prev_loss_refine:
                prev_loss_refine = new_loss
                return refined_model, 'refine_complete'
            
            iterations_passed += 1
            
        # If max iterations reached and condition not met, force pruning
        # to avoid bottleneck
        n_desired = n_current - ((n_0 - n_target) * pruning_round_index) / 2
        next_model = current_model  # [G] Replace with actual pruning logic
        return next_model, 'prune_forced'
```

**Edge Cases and Pitfalls**
*   **Precision:** The loss comparison $L_1^{(t)} \le \beta \cdot L_1^{(t-1)}$ is sensitive to noise in loss calculation. The threshold $\beta=0.95$ allows for minor fluctuations but requires significant improvement to trigger pruning [S1, unofficial].
*   **Boundaries:** The dynamic formula for $N(t)$ assumes $t$ increments only on successful pruning steps. If the implementation increments $t$ every 500 iterations regardless of action, the formula must be adjusted [G]. The source implies $t$ is the "pruning round index" [S1, unofficial].
*   **Degenerate Input:** If $N_{current}$ is close to $N_{target}$, the pruning ratio becomes small, preventing over-pruning [S1, unofficial]. If $N_{current} < N_{target}$, the logic should prevent negative counts or further pruning [G].

## Operating characteristics
*   **Time Complexity:** The method adds overhead by checking loss conditions every 500 iterations and potentially running refinement loops up to $Iter_{max}$ (2000 iterations) before pruning. This increases training time compared to fixed-schedule pruning but prevents quality degradation [S1, unofficial].
*   **Memory Complexity:** No additional memory structures are required beyond standard model parameters and loss tracking [S1, unofficial].
*   **Performance:** The method is designed to maintain reconstruction quality while achieving compact representations. It accelerates training in early iterations by aggressively pruning redundancy, then slows down to preserve details [S1, unofficial].
*   **Strengths:** Adaptive to scene complexity; avoids instability from fixed schedules; preserves fine details by reducing pruning ratio as redundancy decreases [S1, unofficial].
*   **Limitations:** Slight degradation in efficiency due to dynamic interval adjustment; requires careful tuning of $\beta$ and $Iter_{max}$ [S1, unofficial].
*   **When to use:** When training 3D Gaussian Splatting models and stability during pruning is a concern, or when scene complexity varies significantly [G].
*   **When not to use:** When computational efficiency is the sole priority and fixed-schedule pruning is sufficient for the target quality [G].

## Background
The Reconstruction-aware Pruning Scheduler was proposed by Haoran Wang, Guoxi Huang, Fan Zhang, David Bull, and Nantheera Anantrasirichai from the University of Bristol in the paper "Prune Wisely, Reconstruct Sharply: Compact 3D Gaussian Splatting via Adaptive Pruning and Difference-of-Gaussian Primitives" (arXiv:2602.24136, 2026) [S1, unofficial]. It addresses limitations of previous heuristic pruning methods that perform pruning at fixed iterations and with preset ratios, which can lead to unstable optimization [S1, unofficial].

## Sources
[S1] Prune Wisely, Reconstruct Sharply: Compact 3D Gaussian Splatting via Adaptive Pruning and Difference-of-Gaussian Primitives, https://doi.org/10.48550/arXiv.2602.24136, fetched 2026-10-29 (unofficial)
