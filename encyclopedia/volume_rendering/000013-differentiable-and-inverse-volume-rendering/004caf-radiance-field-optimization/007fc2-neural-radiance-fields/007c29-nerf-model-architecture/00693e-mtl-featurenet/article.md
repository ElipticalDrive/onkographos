# MTL-FeatureNet

Also called: Multi-Task Learning Feature Network

## Overview
MTL-FeatureNet is a feature extraction network for multi-task learning that improves the accuracy and relevance of features extracted from a single 2D input view [S1]. It integrates task-specific relevance scores into positional encoding and attention mechanisms to adaptively optimize feature representations for multiple tasks simultaneously [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 2D image $I$ (described as a "2D toy view") and a set of tasks $\{T_1, T_2, \dots, T_n\}$ [S1].
*   **Output:** A set of task-specific features $\{F_{task1}, F_{task2}, \dots, F_{taskn}\}$ [S1].

**Data Structures and Parameters:**
*   $Q, K, V$: Query, Key, and Value matrices for attention [S1].
*   $d_k$: Dimension of the key vectors [S1].
*   $d_{model}$: Model dimension used in positional encoding [S1].
*   $TR_i$: Task relevance score for task $T_i$, computed via a Multi-Layer Perceptron (MLP) [S1].
*   $\gamma_{task}$: A learnable scaling factor customized for each task [S1].
*   $W_{task}$: Task-specific weight matrix [S1].
*   $b_{task}$: Task-specific bias term [S1].
*   $\sigma$: Activation function [S1].
*   $\lambda_k$: Weight for the loss of task $k$ [S1].
*   $\mu$: Weight for the cross-task consistency loss [S1].
*   $v_{ij}$: Dynamically adjusted weight based on the correlation between tasks $i$ and $j$ [S1].

**Method Steps:**

1.  **Feature Extraction and Task Relevance:**
    For each task $T_i$, extract initial features $C_i$ from the input image $I$ [S1]. Compute the task relevance score $TR_i$ using a task-specific MLP:
    $$ TR_i = \text{MLP}_{task}(C_i) $$
    [S1]

2.  **Task Dynamic Attention Modulation:**
    Adjust the attention mechanism by modulating the attention scores with the task relevance score [S1]. For each task $T_i$, the attention output $A_{t_i}$ is computed as:
    $$ A_{t_i}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} \cdot \exp(TR_i)\right) \cdot V $$
    [S1]

3.  **Dynamic Positional Encoding:**
    The positional encoding is modulated by the task relevance score $TR$ to reflect specific task needs [S1]. For a position $pos$ and index $i$:
    *   Even indices ($2i$):
        $$ PE(pos, 2i) = \sin\left(\frac{pos}{10,000^{2i/d_{model}}}\right) \cdot TR $$
    *   Odd indices ($2i + 1$):
        $$ PE(pos, 2i + 1) = \cos\left(\frac{pos}{10,000^{2i/d_{model}}}\right) \cdot TR $$
    [S1]

4.  **Feature Fusion and Dynamic Adapter Layer (DAL):**
    The network includes a Dynamic Adapter Layer (DAL) that operates after the multi-head self-attention mechanism [S1]. It receives the global features $F_{global}$ and transforms them into task-specific features [S1]. The transformation is defined as:
    $$ F_{task} = \sigma(\gamma_{task} \cdot W_{task} \cdot F_{global} + b_{task}) $$
    Here, $\gamma_{task}$ is automatically adjusted during learning to optimize transformation efficiency [S1].

5.  **Output:**
    Return the set of task-specific features $\{F_{task1}, F_{task2}, \dots, F_{taskn}\}$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def MTL_FeatureNet(I, tasks):
    """
    Input: I (2D toy image), tasks (list of task identifiers)
    Output: F_tasks (list of task-specific feature vectors)
    """
    # Initialize learnable parameters for each task
    # Dimensions for W_task, b_task, and F_global are not specified in [S1]
    dim = 128
    gamma_task = {t: 1.0 for t in tasks}
    W_task = {t: [[1.0 for _ in range(dim)] for _ in range(dim)] for t in tasks}
    b_task = {t: [0.0 for _ in range(dim)] for t in tasks}
    F_global = [0.0 for _ in range(dim)]
    dk = dim
    d_model = dim

    F_tasks = []
    task_relevance = {}

    # Step 1: Feature Extraction and Task Relevance
    for task in tasks:
        Ci = extract_initial_features(I, task)
        TRi = mlp_task(Ci)
        task_relevance[task] = TRi

    # Step 2: Task Dynamic Attention Modulation
    # Q, K, V are assumed to be derived from Ci or F_global [G]
    Q = [[1.0 for _ in range(dk)] for _ in range(1)]
    K = [[1.0 for _ in range(dk)] for _ in range(1)]
    V = [[1.0 for _ in range(dk)] for _ in range(1)]
    
    for task in tasks:
        TRi = task_relevance[task]
        # Compute attention scores modulated by TR
        scores = [[sum(Q[0][k] * K[0][k] for k in range(dk)) / math.sqrt(dk)]]
        scores[0][0] = scores[0][0] * math.exp(TRi)
        exp_scores = [[math.exp(s) for s in row] for row in scores]
        sum_exp = sum(sum(row) for row in exp_scores)
        attn_weights = [[s / sum_exp for s in row] for row in exp_scores]
        Ati = [[sum(attn_weights[0][k] * V[0][k] for k in range(dk))] for _ in range(1)]
        F_global = Ati[0]

    # Step 3: Dynamic Positional Encoding
    # Applied to positional coordinates if available, modulated by TR
    # PE(pos, 2i) = sin(pos / 10000^(2i/d_model)) * TR
    # PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model)) * TR

    # Step 4: Feature Fusion and Dynamic Adapter Layer (DAL)
    for task in tasks:
        # F_task = σ(γ_task * W_task * F_global + b_task)
        pre_act = [0.0 for _ in range(dim)]
        for j in range(dim):
            dot_prod = sum(W_task[task][j][k] * F_global[k] for k in range(dim))
            pre_act[j] = gamma_task[task] * dot_prod + b_task[task][j]
        F_task = activation_function(pre_act)
        F_tasks.append(F_task)

    # Step 5: Output Features
    return F_tasks

def extract_initial_features(I, task):
    # Extracts initial features Ci from input image I [G]
    return [0.5 for _ in range(128)]

def mlp_task(Ci):
    # Computes task relevance TRi from Ci [S1]
    return sum(Ci) / len(Ci)

def activation_function(x):
    # Standard ReLU activation [G]
    return [max(0.0, val) for val in x]

def compute_loss(F_tasks, tasks, labels):
    """
    Computes the composite loss including cross-task consistency [S1].
    """
    L_total = 0.0
    lambda_k = {t: 1.0 for t in tasks}
    mu = 0.5
    for k, task in enumerate(tasks):
        L_k = compute_task_loss(task, F_tasks[k], labels[k])
        L_total += lambda_k[task] * L_k

    L_cross = 0.0
    for i in range(len(tasks)):
        for j in range(i + 1, len(tasks)):
            v_ij = get_correlation_weight(tasks[i], tasks[j])
            diff = [F_tasks[i][k] - F_tasks[j][k] for k in range(len(F_tasks[i]))]
            diff_norm_sq = sum(d * d for d in diff)
            L_cross += v_ij * diff_norm_sq

    L_total += mu * L_cross
    return L_total

def compute_task_loss(task, F_task, label):
    # Computes task-specific loss L_k [G]
    return sum((F_task[k] - label[k]) ** 2 for k in range(len(F_task))) / len(F_task)

def get_correlation_weight(task_i, task_j):
    # Returns dynamically adjusted weight v_ij based on task correlation [S1]
    return 1.0
```

**Edge Cases and Pitfalls:**
*   **Task Correlation:** The weight $v_{ij}$ dynamically adjusts based on the correlation between tasks, but the exact calculation or update rule is not specified in the sources [S1].
*   **2D to 3D Context:** The method is described as extracting features from a "2D toy view" for downstream applications, but the integration of this 2D feature extraction into 3D volume rendering pipelines is not detailed in the sources [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** The method is reported to significantly enhance rendering accuracy and color reproduction fidelity for toy 3D models [S1].
*   **Strengths:** Improves accuracy and relevance of features for multi-task learning by dynamically modulating positional encoding and attention based on task relevance [S1].
*   **Limitations:** The specific architectural details for the initial feature extraction ($C_i$) and the derivation of $Q, K, V$ for the attention mechanism are not fully specified, making exact implementation challenging without inference [S1].

## Background
MTL-FeatureNet was introduced as a feature extraction network for multi-task learning that handles demands of multiple tasks by improving the accuracy and relevance of features extracted from a single 2D toy view [S1]. It leverages multi-head self-attention and a task dynamic modulation layer to efficiently adapt feature representations across different tasks [S1].

## Sources
[S1] 3D reconstruction of toys based on adaptive scaled neural radiation field., https://doi.org/10.7717/peerj-cs.3053, fetched 2026-10-26
