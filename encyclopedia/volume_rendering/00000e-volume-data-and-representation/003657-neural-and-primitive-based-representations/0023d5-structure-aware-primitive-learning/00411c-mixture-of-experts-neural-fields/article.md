# Mixture-of-Experts Neural Fields

Also called: MoE-INR

## Overview
Mixture-of-Experts Neural Fields (MoE-INR) decomposes a volumetric or radiance field into a collection of local expert decoders, each specializing in a spatially distinct subdomain, routed by a policy network [S1, unofficial][S2]. It distinguishes itself from standard single-network INRs by explicitly partitioning the input space among multiple neural networks, enabling higher compression ratios for heterogeneous scenes [S1, unofficial][S2]. Unlike [Volume Exploration-Optimized INR](6823-volume-exploration-optimized-inr.md) which optimizes sampling, or [Hybrid Training for Explicit Primitives](17979-hybrid-training-for-explicit-primitives.md) which combines explicit geometry with neural fields, MoE-INR relies on spatial routing to distribute representational capacity [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A coordinate vector $\mathbf{x}$ (e.g., 3D spatial coordinates for volume data, or 5D coordinates for radiance fields) [S1, unofficial][S2].
*   **Output:** A feature vector or scalar value (e.g., density, color, or volume property) $\hat{y}$ [S1, unofficial][S2].

**Data Structures:**
1.  **Policy Network (Router):** A neural network (typically an MLP or Hash-based network) that takes $\mathbf{x}$ and outputs a gating vector $\mathbf{G}(\mathbf{x})$ [S1, unofficial][S2].
2.  **Expert Decoders:** A set of $E$ independent neural networks $\{E_1, E_2, \dots, E_E\}$, each mapping $\mathbf{x}$ to an output [S1, unofficial][S2].
3.  **Shared Encoder:** A neural network that extracts global features from $\mathbf{x}$, which are concatenated or added to the inputs of all experts to maintain boundary continuity [S1, unofficial].
4.  **Permanent Expert:** A fixed expert $f_p$ that participates in token processing by default to distill common knowledge across different scenes [S3].

**Numbered Steps:**
1.  **Routing:** The policy network processes the input coordinate $\mathbf{x}$ to determine expert selection [S1, unofficial]. In the standard formulation, this is a Top-1 selection: $i = \text{argmax}_k (G(\mathbf{x})_k)$, where $G(\mathbf{x})$ is the probability distribution over experts [S2].
2.  **Expert Evaluation:** The selected expert $E_i$ computes its output based on the input $\mathbf{x}$ (and potentially shared features) [S1, unofficial][S2].
3.  **Output Combination:** The final output is computed by weighting the expert's output by its gate value [S2]. For a Top-1 selection, the gate value $G(\mathbf{x})_i$ is typically 1 for the selected expert and 0 for others, or a soft probability [S2].
    $$ \hat{E}(\mathbf{x}) = G(\mathbf{x})_i E_i(\mathbf{x}) $$
    This multiplication facilitates gradient flow through the gating network during backpropagation [S2].

**Formulas:**
*   **Gate Calculation:** $G(\mathbf{x}) = \text{Softmax}(\text{MLP}(\mathbf{x}))$ or $\text{Softmax}(\text{Hash}(\mathbf{x}))$ [S2].
*   **Final Output (Standard MoE):** $\hat{y} = \sum_{i=1}^{E} G(\mathbf{x})_i E_i(\mathbf{x})$ [S2].
*   **Final Output (With Permanent Expert):** If a permanent expert $f_p$ is used, the output is:
    $$ y = f_p(\mathbf{x}) + \sum_{e=1}^{E} R(\mathbf{x})_e \cdot f_e(\mathbf{x}) $$
    where $f_p$ is fixed and not selected by the router, and $R(\mathbf{x})_e$ is the routing weight for expert $e$ [S3].

**Parameters:**
*   **Number of Experts ($E$):** The source cites 7 experts for the original MoE-INR [S1, unofficial]. Other works may use different counts.
*   **Top-K:** Often $K=1$ (Top-1) for efficiency, but $K>1$ is possible [S2, S3].

**Edge Cases and Pitfalls:**
*   **Router Collapse:** Without pretraining, the policy network may collapse to routing all coordinates to a single expert, degenerating into a conventional INR [S1, unofficial].
*   **Cross-Scene Inconsistency:** In generalizable settings, the router may select different experts for semantically similar features across different scenes (e.g., green leaves in different datasets), harming generalization [S3].
*   **Training Time:** Training can be expensive, requiring 8–50 hours total training time for large datasets [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def argmax(values):
    """Return the index of the maximum value in a list."""
    return max(range(len(values)), key=lambda k: values[k])

def moe_infer(x, policy_net, experts, shared_encoder=None):
    """
    x: input coordinate tensor
    policy_net: neural network for routing
    experts: list of neural networks (E_i)
    shared_encoder: optional neural network for shared features
    """
    # Step 1: Optional Shared Encoding
    if shared_encoder is not None:
        shared_features = shared_encoder(x)
        expert_inputs = [x + shared_features for _ in experts]
    else:
        expert_inputs = [x] * len(experts)

    # Step 2: Routing
    gate_values = policy_net(x)
    expert_index = argmax(gate_values)
    gate_value = gate_values[expert_index]

    # Step 3: Expert Evaluation
    selected_expert = experts[expert_index]
    expert_output = selected_expert(expert_inputs[expert_index])

    # Step 4: Output Combination
    final_output = gate_value * expert_output
    return final_output

def moe_infer_with_permanent(x, policy_net, experts, permanent_expert):
    """
    Variant with a permanent expert for cross-scene consistency.
    """
    # Permanent expert output (fixed, not routed)
    permanent_output = permanent_expert(x)

    # Routing for dynamic experts
    gate_values = policy_net(x)
    expert_index = argmax(gate_values)
    gate_value = gate_values[expert_index]

    # Dynamic expert output
    selected_expert = experts[expert_index]
    dynamic_output = selected_expert(x)

    # Combined output
    final_output = permanent_output + gate_value * dynamic_output
    return final_output

# Note: Pretrain policy network with voxel-clustering labels to prevent router collapse [S1, unofficial]
```

## Subtopics

### [Neural Mixture of Planar Experts (NeurMiPs)](12427-neural-mixture-of-planar-experts-neurmips.md)
Neural Mixture of Planar Experts (NeurMiPs) is a scene representation that models geometry and appearance using a collection of local planar experts, each defined by an oriented 2D rectangle and a neural radiance field. It distinguishes itself from volume-based methods by being sample-efficient and reflecting true surface geometry, while offering higher rendering speed and lower memory usage than neural surface rendering.

### Expert Output Combination
In some MoE variants (e.g., Switch-NeRF), the final feature output is computed by multiplying the expert's output by its corresponding gate value to facilitate gradient flow through the gating network [S2]. The formula is $\hat{E}(\mathbf{x}) = G(\mathbf{x})_i E_i(\mathbf{x})$, where $\hat{E}(\mathbf{x})$ is the final output, $G(\mathbf{x})_i$ is the gate value for the selected expert $i$, and $E_i(\mathbf{x})$ is the output of the selected expert $i$ [S2]. Using hash encoding for the gating network can provide efficiency and consistency benefits over pure MLP heads [S2].

### Permanent Shared Expert
A shared permanent expert is responsible for cross-scene consistency [S3]. It is fixed, not selected by the router, and participates in token processing by default to distill common knowledge across different scenes [S3]. The output is computed as $y = f_p(\mathbf{x}) + \sum_{e=1}^{E} R(\mathbf{x})_e \cdot f_e(\mathbf{x})$, where $f_p(\mathbf{x})$ is the output of the permanent expert and the summation is the weighted output of the selected top-K experts [S3]. Without a permanent expert, the router may select different experts for similar colors or patterns from different scenes (e.g., green leaves in Flower vs. Orchids), harming generalization [S3].

## Operating characteristics
*   **Time Complexity:** Training time is significantly higher than standard INRs, reported as 8–50 hours total training time for large datasets [S1, unofficial]. Inference time scales linearly with the number of experts and the routing network complexity [G].
*   **Memory Complexity:** Memory usage scales with the number of experts $E$ [G]. However, compression ratios can be very high (e.g., 1,951× to 24,878×) because each expert only needs to model a local subdomain [S1, unofficial].
*   **Measured Performance:** On combustion data, MoE-INR achieved 60.24 dB PSNR at 1,951× compression [S1, unofficial]. On ionization data, it achieved 50.73 dB PSNR at 24,878× compression [S1, unofficial].
*   **Strengths:** High compression ratios, ability to model heterogeneous scenes, boundary continuity via shared encoders [S1, unofficial].
*   **Limitations:** Long training times, risk of router collapse without pretraining, potential cross-scene inconsistency without permanent experts [S1, unofficial][S3].
*   **When to use:** Use for large, heterogeneous volumetric datasets requiring high compression where training time is acceptable [S1, unofficial].
*   **When not to use:** Avoid when training resources are limited or real-time inference with minimal memory is critical [S1, unofficial][G].

## Background
MoE-INR was introduced as a mixture-of-experts approach to improve the representation of complex scientific volume data [S1, unofficial]. It routes coordinates through a policy network to one of seven expert decoders, each specializing in a spatially distinct subdomain [S1, unofficial]. A shared encoder extracts features used by all experts, maintaining boundary continuity that independent per-block INRs cannot guarantee [S1, unofficial]. Pretraining the policy network with voxel-clustering labels proved necessary to prevent router collapse [S1, unofficial]. The method outperformed CoordNet, NeurComp, and SIREN at compression ratios from 733 to 10,000 on time-varying datasets up to 23.44 GB [S1, unofficial].

## Sources
[S1] PDF Deep Learning Methods and Neural Representations for Scientific Volume ..., https://www.cs.uoregon.edu/Reports/AREA-202603-Mathai.pdf, fetched 2026-10-27 (unofficial)
[S2] Learning Heterogeneous Mixture of Scene Experts for Large-Scale Neural Radiance Fields., https://doi.org/10.1109/tpami.2025.3603305, fetched 2026-10-26
[S3] Enhancing NeRF akin to Enhancing LLMs: Generalizable NeRF Transformer with Mixture-of-View-Experts, https://doi.org/10.1109/iccv51070.2023.00296, fetched 2026-10-26
