# Gaussian Allocation Policy
Also called: GSPO-based allocation

## Overview
The Gaussian Allocation Policy (GAP) is a reinforcement learning method that determines how to distribute a fixed budget of 3D Gaussians among learned anchor tokens to maximize rendering fidelity [S1, unofficial]. It differs from heuristic initialization methods by treating allocation as a discrete optimization problem solved via Group Sequence Policy Optimization (GSPO), allowing the policy to learn complex geometric dependencies between anchors and required Gaussian density [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of anchor tokens $\{a_n\}_{n=1}^N$ encoding local 3D regions, and a target Gaussian budget $B$ [S1, unofficial].
*   **Outputs:** A discrete allocation vector $k = \{k_n\}_{n=1}^N$, where $k_n$ is the integer count of Gaussians assigned to anchor $n$, such that $\sum_{n=1}^N k_n = B$ [S1, unofficial].

**Data Structures:**
*   **Anchor Tokens:** Feature vectors representing geometric primitives [S1, unofficial].
*   **Policy Network $\pi_\psi$:** A neural network that takes anchor tokens as input and outputs allocation proportions $p = \{p_n\}_{n=1}^N$ [S1, unofficial].
*   **Allocation Vector $k$:** Integer array of size $N$ [S1, unofficial].

**Algorithm Steps:**
1.  **Proportion Prediction:** The policy $\pi_\psi$ processes the anchor tokens $\{a_n\}$ to predict allocation proportions $p = \{p_n\}_{n=1}^N$, where $p_n$ represents the expected fraction of the budget $B$ assigned to anchor $n$ [S1, unofficial].
2.  **Stochastic Sampling (Training):** For each training step, draw $C$ candidate allocations (rollouts) [S1, unofficial]. For each rollout $c \in \{1, \dots, C\}$, sample $k^{(c)}$ from a multinomial distribution:
    $$ k^{(c)} \sim \text{Mult}(B, \text{sg}(p)) $$
    where $\text{sg}(\cdot)$ denotes the stop-gradient operator, ensuring gradients do not flow through the sampling process [S1, unofficial].
3.  **Representation Generation:** For each rollout $c$, generate the 3D Gaussian Splatting (3DGS) representation $G^{(c)}$ using the allocated counts $k^{(c)}$ and the resource-linear decoder [S1, unofficial].
4.  **Rendering and Reward:** Render an image $\hat{I}^{(c)}$ from $G^{(c)}$ at novel target views [S1, unofficial]. Compute the reconstruction loss $\mathcal{L}_{\text{recon}}$ between $\hat{I}^{(c)}$ and the ground truth image $I$ [S1, unofficial]. The reward is defined as the negative loss:
    $$ R_c = -\mathcal{L}_{\text{recon}} $$
    Gradients are not tracked during this evaluation [S1, unofficial].
5.  **Advantage Calculation:** Compute the group-relative advantage $\hat{A}_c$ by standardizing the rewards within the group of $C$ rollouts:
    $$ \hat{A}_c = \frac{R_c - \text{mean}\{R_{c'}\}_{c'=1}^C}{\text{std}\{R_{c'}\}_{c'=1}^C} $$
    [S1, unofficial]
6.  **Importance Ratio:** Compute the length-normalized importance ratio $s_c$ for each rollout to account for the change in policy probability:
    $$ s_c = \exp \left( \frac{1}{B} \sum_{n=1}^N k_n^{(c)} \log \frac{p_n}{\text{sg}(p_n)} \right) $$
    [S1, unofficial]
7.  **Policy Update:** Maximize the clipped surrogate objective $J_{\text{policy}}$:
    $$ J_{\text{policy}} = \mathbb{E} \left[ \frac{1}{C} \sum_{c=1}^C \min \left( s_c \hat{A}_c, \text{clip}(s_c, 1-\epsilon, 1+\epsilon) \hat{A}_c \right) \right] $$
    where $\epsilon$ is the clipping range [S1, unofficial].
8.  **Inference:** Bypass stochastic sampling [S1, unofficial]. Convert the expected counts $B p$ into an integer allocation $k$ summing exactly to $B$ using a deterministic rounding procedure [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def gaussian_allocation_policy(anchor_tokens, budget, num_rollouts, clip_epsilon, policy_net):
    """
    Implements the Gaussian Allocation Policy optimization step.
    
    Args:
        anchor_tokens: List of anchor feature vectors.
        budget: Total number of Gaussians B.
        num_rollouts: Number of candidate allocations C.
        clip_epsilon: Clipping range epsilon.
        policy_net: Neural network returning allocation proportions p.
        
    Returns:
        policy_net: Updated network parameters.
    """
    # 1. Predict proportions
    proportions = policy_net(anchor_tokens)
    
    # 2. Sample rollouts using stop-gradient on proportions
    k_samples = sample_multinomial(budget, stop_gradient(proportions), num_rollouts)
    
    rewards = []
    importance_ratios = []
    
    for c in range(num_rollouts):
        k_c = k_samples[c]
        
        # 3. Generate 3DGS representation and render
        # [G] Standard 3DGS rasterization and loss computation (not detailed in source)
        rendered_image = render_3dgs(anchor_tokens, k_c)
        ground_truth_image = get_ground_truth_view()
        
        # 4. Compute reward
        loss = compute_reconstruction_loss(rendered_image, ground_truth_image)
        reward = -loss
        rewards.append(reward)
        
        # 5. Compute importance ratio
        log_ratio_sum = sum(k_c[n] * math.log(proportions[n] / stop_gradient(proportions[n])) for n in range(len(anchor_tokens)))
        importance_ratio = math.exp(log_ratio_sum / budget)
        importance_ratios.append(importance_ratio)
        
    # 6. Compute group-relative advantage
    mean_reward = sum(rewards) / num_rollouts
    std_reward = math.sqrt(sum((r - mean_reward)**2 for r in rewards) / num_rollouts)
    advantages = [(r - mean_reward) / std_reward for r in rewards]
    
    # 7. Update policy via clipped objective
    clipped_ratios = [max(1 - clip_epsilon, min(1 + clip_epsilon, s)) for s in importance_ratios]
    
    losses = [min(s * a, c * a) for s, a, c in zip(importance_ratios, advantages, clipped_ratios)]
    policy_loss = sum(losses) / num_rollouts
    
    # [G] Standard gradient descent step to update network weights
    update_parameters(policy_net, policy_loss)
    
    return policy_net

def stop_gradient(x):
    """Detaches x from the computational graph (identity in pure Python)."""
    return x

def sample_multinomial(budget, probs, num_samples):
    """Draws num_samples independent trials from Mult(budget, probs)."""
    allocations = []
    for _ in range(num_samples):
        counts = [0] * len(probs)
        cum_probs = []
        s = 0.0
        for p in probs:
            s += p
            cum_probs.append(s)
        for _ in range(budget):
            r = random.random()
            for j in range(len(cum_probs)):
                if r <= cum_probs[j]:
                    counts[j] += 1
                    break
        allocations.append(counts)
    return allocations

def render_3dgs(anchor_tokens, k):
    """[G] Standard 3DGS rasterization producing an image."""
    return rendered_image

def get_ground_truth_view():
    """[G] Returns the ground truth image for the target novel view."""
    return ground_truth_image

def compute_reconstruction_loss(rendered, ground_truth):
    """[G] Computes the reconstruction loss between rendered and ground truth images."""
    return loss

def update_parameters(net, loss):
    """[G] Performs a standard gradient descent step to update network weights."""
    pass
```

**Parameters:**
*   $C$: Number of rollouts (candidate allocations) drawn per training step [S1, unofficial].
*   $\epsilon$: Clipping range for the importance ratio in the policy objective [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Rounding Errors:** At inference, the deterministic rounding of $B p$ must ensure $\sum k_n = B$ [S1, unofficial]. The exact rounding procedure details are provided in the source's appendix and are not given in the main text [S1, unofficial].
*   **Numerical Stability:** The stop-gradient operator on the denominator of the importance ratio prevents gradient flow through the sampling distribution during training [S1, unofficial].

## Subtopics

### DART (Distance-Aware Replication on Tangent-planes)
A heuristic initialization method that replicates Gaussians based on distance to tangent planes, lacking the learned adaptive allocation of GAP [S1, unofficial]. Choose it when a simple, non-learned initialization is sufficient [G]. See [DART](12512-dart-distance-aware-replication-on-tangent-planes.md) [S1, unofficial].

### Gaussian Pruning (Monocular)
A post-training optimization method that removes redundant Gaussians to reduce memory and rendering cost, contrasting with GAP's pre-training allocation strategy. Choose it when memory constraints require reducing an already initialized representation [G]. See [Gaussian Pruning (Monocular)](10098-gaussian-pruning-monocular.md).

## Operating characteristics
*   **Time Complexity:** The policy optimization step scales linearly with the number of rollouts $C$ and the number of anchors $N$ [S1, unofficial]. Rendering $C$ views per step adds overhead, but 3DGS rasterization is highly efficient, keeping this minimal [S1, unofficial].
*   **Memory Complexity:** Requires storing $C$ intermediate 3DGS representations and gradients for the policy network [S1, unofficial].
*   **Strengths:** Enables resource-linear decoding where Gaussian count scales linearly with budget $B$ [S1, unofficial]. Adapts allocation to geometric complexity automatically [S1, unofficial].
*   **Limitations:** Requires reinforcement learning training loop, which is more complex to implement than static initialization [S1, unofficial]. Performance depends on the quality of the anchor tokens [S1, unofficial].

## Background
The Gaussian Allocation Policy was introduced in the context of resource-linear 3D Gaussian Splatting, specifically in the RLSplat framework [S1, unofficial]. It leverages Group Sequence Policy Optimization (GSPO) to solve the discrete allocation problem, addressing the need for compact and high-fidelity representations by densely allocating Gaussians to geometrically complex regions [S1, unofficial].

## Sources
[S1] RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting, https://arxiv.org/abs/2610.27712, fetched 2026-10-26 (unofficial)
