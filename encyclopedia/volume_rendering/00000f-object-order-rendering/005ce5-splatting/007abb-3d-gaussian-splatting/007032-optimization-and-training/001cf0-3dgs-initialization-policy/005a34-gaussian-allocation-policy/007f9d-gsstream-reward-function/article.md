# GSStream Reward Function


## Overview
The GSStream reward function evaluates the quality of a greedy selection set $X_t$ in a 3D Gaussian Splatting (3DGS) volumetric streaming system to guide a Deep Reinforcement Learning (DRL) agent [S1, unofficial]. It balances three objectives: progressive quality improvement of tiles entering the user's Field of View (FoV), incremental importance of transmitted content, and a penalty for exceeding a target transmission time budget [S1, unofficial]. It differs from static quality metrics by incorporating temporal viewport prediction and normalized transmission cost [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: State $\mathbf{s}_t$ (viewport predictions, transmission status), action $\mathbf{a}_t$ (determines selection set $X_t$), hyperparameters $\omega_1, \omega_2, \omega_3, \Delta t, H$ [S1, unofficial].
*   **Output**: Scalar reward $r_t$ [S1, unofficial].

**Data Structures**
*   $X_t$: Binary selection matrix where $x_t^{k,l} \in \{0, 1\}$ indicates if tile $k$ at resolution level $l$ is selected [S1, unofficial].
*   $Y_t$: Binary indicator vector where $y_t^k \in \{0, 1\}$ denotes future FoV presence [S1, unofficial].
*   $p_{k,l}$: Cumulative point count for tile $k$ up to level $l$ [S1, unofficial].
*   $s_{k,l}$: Cumulative importance score for tile $k$ up to level $l$ [S1, unofficial].
*   $b_{k,l}$: Cumulative bit size for tile $k$ up to level $l$ [S1, unofficial].
*   $p_{k,t}^{\text{prev}}$: Cumulative points of tile $k$ transmitted prior to time $t$ [S1, unofficial].
*   $s_{k,t}^{\text{prev}}$: Cumulative importance of tile $k$ transmitted prior to time $t$ [S1, unofficial].
*   $b_{k,t}^{\text{prev}}$: Cumulative bits transmitted for tile $k$ prior to time $t$ [G].
*   $b_t$: Available bandwidth or budget at time $t$ [S1, unofficial].

**Parameters**
*   $\omega_1, \omega_2, \omega_3$: Weights for progressive reward, importance reward, and delay penalty respectively [S1, unofficial].
*   $\Delta t$: Duration of a single time slot [S1, unofficial].
*   $H$: Prediction horizon in time slots for viewport visibility [S1, unofficial].

**Steps**
1.  **Predict Visibility**: Set $y_t^k = 1$ if tile $k$ appears in the user's FoV within the next $H$ time slots, based on predicted viewport sequence $\hat{\mathbf{v}}_{t+1:t+H}$; otherwise $y_t^k = 0$ [S1, unofficial].
2.  **Calculate Progressive Reward**: For each selected tile $k$ ($x_t^{k,l}=1$), compute the ratio of incremental points to remaining untransmitted points: $\sum_l^L \left( \frac{p_{k,l} - p_{k,t}^{\text{prev}}}{p_{k,L} - p_{k,t}^{\text{prev}}} \right) \cdot x_t^{k,l}$ [S1, unofficial].
3.  **Calculate Importance Reward**: For each selected tile $k$, compute the ratio of incremental importance to remaining untransmitted importance: $\sum_l^L \left( \frac{s_{k,l} - s_{k,t}^{\text{prev}}}{s_{k,L} - s_{k,t}^{\text{prev}}} \right) \cdot x_t^{k,l}$ [S1, unofficial].
4.  **Calculate Transmission Cost**: Compute the normalized time cost $t_{\text{cost}}$ of the selected tiles: $t_{\text{cost}} = \frac{1}{b_t} \sum_k^K \sum_l^L \left( b_{k,l} - b_{k,t}^{\text{prev}} \right) \cdot x_t^{k,l}$ [S1, unofficial].
5.  **Calculate Delay Penalty**: Compute the penalty for exceeding the time slot duration $\Delta t$: $\omega_3 \max \{ t_{\text{cost}} - \Delta t, 0 \}$ [S1, unofficial].
6.  **Compute Total Reward**: Combine terms: $r_t = \omega_1 \sum_k^K y_t^k \sum_l^L \left( \frac{p_{k,l} - p_{k,t}^{\text{prev}}}{p_{k,L} - p_{k,t}^{\text{prev}}} \right) \cdot x_t^{k,l} + \omega_2 \sum_k^K y_t^k \sum_l^L \left( \frac{s_{k,l} - s_{k,t}^{\text{prev}}}{s_{k,L} - s_{k,t}^{\text{prev}}} \right) \cdot x_t^{k,l} - \omega_3 \max \{ t_{\text{cost}} - \Delta t, 0 \}$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_reward(X_t, Y_t, p, s, b, p_prev, s_prev, b_prev, b_t, omega1, omega2, omega3, delta_t):
    """
    X_t: binary matrix [K, L], selected tiles
    Y_t: binary vector [K], future FoV indicators
    p: cumulative points [K, L]
    s: cumulative importance scores [K, L]
    b: cumulative bit sizes [K, L]
    p_prev: cumulative points transmitted [K]
    s_prev: cumulative importance transmitted [K]
    b_prev: cumulative bits transmitted [K]
    b_t: bandwidth budget at time t
    omega1, omega2, omega3: weights
    delta_t: time slot duration
    """
    K, L = X_t.shape
    progressive_sum = 0.0
    importance_sum = 0.0
    total_bits = 0.0

    for k in range(K):
        if Y_t[k] == 0:
            continue

        # p[k, -1] corresponds to p_{k,L} in 1-indexed notation
        rem_p = p[k, -1] - p_prev[k]
        rem_s = s[k, -1] - s_prev[k]

        for l in range(L):
            if X_t[k, l] == 1:
                inc_p = p[k, l] - p_prev[k]
                inc_s = s[k, l] - s_prev[k]
                inc_b = b[k, l] - b_prev[k]

                if rem_p > 0:
                    progressive_sum += inc_p / rem_p
                if rem_s > 0:
                    importance_sum += inc_s / rem_s

                total_bits += inc_b

    t_cost = total_bits / b_t if b_t > 0 else 0.0
    delay_penalty = omega3 * max(t_cost - delta_t, 0)

    return omega1 * progressive_sum + omega2 * importance_sum - delay_penalty
```

**Edge Cases and Pitfalls**
*   **Division by Zero**: If $p_{k,L} - p_{k,t}^{\text{prev}} = 0$ or $s_{k,L} - s_{k,t}^{\text{prev}} = 0$ (tile fully transmitted), the denominators become zero. The implementation must guard against this, e.g., by skipping the term or clamping to zero [G].
*   **Viewport Prediction Error**: Inaccurate $\hat{\mathbf{v}}_{t+1:t+H}$ leads to incorrect $y_t^k$ values, degrading reward accuracy [S1, unofficial].

## Operating characteristics
*   **Strengths**: Encourages transmission of high-importance, high-quality content likely to be viewed soon, while penalizing excessive delay [S1, unofficial].
*   **Limitations**: Relies on accurate viewport prediction and bandwidth estimation [S1, unofficial]. Hyperparameter values for $\omega_1, \omega_2, \omega_3$ are not specified in the sources [S1, unofficial].
*   **Time and Memory Complexity**: Not given in the sources.

## Background
The GSStream reward function was introduced in the GSStream system, a 3D Gaussian Splatting based volumetric scene streaming system [S1, unofficial]. It is designed for a DDPG-based DRL algorithm that operates in a continuous action space to determine tile selection [S1, unofficial]. The design is inspired by Signed Distance Fields (SDF) to guide progressive streaming [S1, unofficial].

## Sources
[S1] GSStream: 3D Gaussian Splatting based Volumetric Scene Streaming System, https://doi.org/10.48550/arxiv.2603.09718, fetched 2026-11-04 (unofficial)
