# Halide Scheduling for Gradient Kernels

Also called: Halide AD Scheduling, Register-aware Checkpointing Scheduling

## Overview
Halide Scheduling for Gradient Kernels is a heuristic-based scheduling strategy for reverse-mode automatic differentiation programs on GPUs [S1]. It splits the gradient computation into multiple smaller kernels to maximize register utilization and minimize memory I/O, explicitly managing the trade-off between register spilling and checkpoint storage overhead [S1].

## How it works
### Inputs and Outputs
- **Input**: Forward-pass computation graph (sequence of nodes), hardware register limits, and discrete scheduling options [S1].
- **Output**: A compiled Halide schedule with multiple kernels, a `logged_trace` list of checkpoint nodes, and optionally a `cont_logged_trace` for non-Dirac parameters [S1].

### Data Structures
- **`logged_trace`**: Encodes the list of intermediate forward-pass nodes designated as checkpoints [S1].
- **`cont_logged_trace`**: A strict subset of `logged_trace` used when `separate_cont` is enabled [S1].
- **Cost Model**: An approximate linear model estimating register usage by counting intermediate computations per forward-pass node [S1].

### Formulas
- **Greedy Selection Criterion**: A newly added node is selected if checkpointing it reduces the maximum register cost among all remaining nodes to approximately half: $C_{\text{max}}^{\text{new}} \approx \frac{1}{2} C_{\text{max}}^{\text{old}}$ [S1].
- **Optimal Checkpoint Count**: The integer $k$ is found by minimizing the profiled runtime over prefixes of the greedy list: $k^* = \arg\min_{k} \text{Runtime}(\{n_1, \dots, n_k\})$ [S1].

### Parameters
- **`separate_cont`**: Boolean flag to compute non-Dirac gradients in a separate sub-program [S1].
- **`separate_sample`**: Enumerated flag ('axis' or 'kernel') controlling Dirac gradient kernel splitting [S1].
- **Typical Values**: Not given in the sources.

### Algorithm Steps
1. **Initialize Cost Model**: Build an approximate linear cost model by counting intermediate computations for each node in the forward pass [S1].
2. **Greedy Search**: Start with an empty potential checkpoint list [S1]. Iteratively add nodes to the list [S1]. A newly added node should approximately halve the current maximum cost among all nodes [S1]. Update the cost model according to the potential list before every iteration [S1].
3. **Optimize `logged_trace`**: Let the nodes added in the greedy search be ordered as $n_1, n_2, \dots, n_m$ [S1]. Search for an integer $k$ such that checkpointing every node found before iteration $k$ (i.e., $\{n_1, \dots, n_k\}$) yields the best profiled runtime [S1]. Set `logged_trace` to this subset [S1].
4. **Determine `cont_logged_trace`**: Choose between the optimal `logged_trace` and a default checkpointing list based on the best runtime for the non-Dirac sub-program [S1].

### Edge Cases and Pitfalls
- **Register Spilling**: Underestimating register usage causes kernels to spill to local memory, drastically reducing performance [S1].
- **Memory I/O Overhead**: Over-checkpointing increases memory reads/writes, negating register benefits [S1].
- **CSE Interference**: Halide's common sub-expression elimination pass limits fine-grained recomputation control, necessitating kernel splitting to work around allocator and hardware register space limits [S1].
- **Discrete Choice Impact**: The choice of `separate_sample` affects kernel granularity and register distribution across axes or pre-filtering kernels [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def halide_gradient_schedule(forward_nodes, hardware_register_limit):
    # forward_nodes: list of dicts with 'id' and 'comp_count'
    # hardware_register_limit: int
    # Step 1: Initialize Cost Model
    # Build approximate linear cost model by counting intermediate computations per node [S1].
    cost_model = {node['id']: node['comp_count'] for node in forward_nodes}
    current_max_cost = max(cost_model.values()) if cost_model else 0
    potential_checkpoints = []

    # Step 2: Greedy Search
    # Iteratively add nodes to potential list [S1].
    # A newly added node should approximately halve the current maximum cost among all nodes [S1].
    # The cost model is updated according to the potential list before every iteration [S1].
    while True:
        best_node = None
        best_new_max = current_max_cost
        for node in forward_nodes:
            if node['id'] in [c['id'] for c in potential_checkpoints]:
                continue
            # Simulate checkpointing this node by removing it from register pressure calculation
            remaining_costs = [cost_model[n['id']] for n in forward_nodes if n['id'] != node['id']]
            new_max = max(remaining_costs) if remaining_costs else 0
            if new_max < best_new_max:
                best_new_max = new_max
                best_node = node
        if best_node and best_new_max <= current_max_cost / 2:
            potential_checkpoints.append(best_node)
            current_max_cost = best_new_max
        else:
            break

    # Step 3: Search for optimal k
    # Let nodes added be ordered as n_1, n_2, ..., n_m [S1].
    # Search for integer k such that checkpointing every node before iteration k gives best runtime [S1].
    # Profiling runtime for each k is required but not specified in sources [G].
    best_k = 0
    best_runtime = float('inf')
    for k in range(len(potential_checkpoints) + 1):
        # runtime = profile_runtime(logged_trace[:k])  # External profiling step [G]
        runtime = 0.0  # Dummy value for syntactic validity [G]
        if runtime < best_runtime:
            best_runtime = runtime
            best_k = k
    logged_trace = potential_checkpoints[:best_k]

    # Step 4: Determine cont_logged_trace
    # Choose between optimal logged_trace or default checkpointing list with best runtime [S1].
    # Generating default checkpoint list is not specified in sources [G].
    default_list = []  # Dummy default list [G]
    # runtime_optimal = profile_runtime(logged_trace)  # External profiling step [G]
    # runtime_default = profile_runtime(default_list)  # External profiling step [G]
    runtime_optimal = 0.0  # Dummy value for syntactic validity [G]
    runtime_default = 0.0  # Dummy value for syntactic validity [G]
    cont_logged_trace = logged_trace if runtime_optimal < runtime_default else default_list

    return logged_trace, cont_logged_trace
```

## Operating characteristics
- **Time Complexity**: The autoscheduler uses a greedy search, which is polynomial in the number of nodes, but the profiling step to find optimal $k$ requires multiple compilations and runs, making the scheduling phase expensive [S1].
- **Memory Complexity**: Reduced compared to storing all intermediates, as the method trades off checkpoint storage against recomputation overhead based on register pressure [S1].
- **Performance**: Measured performance depends on specific GPU hardware and gradient kernel complexity, with the method minimizing register spilling for high-performance execution [S1].
- **Strengths**: Explicitly handles register pressure via a linear cost model, which is often overlooked in standard checkpointing [S1].
- **Limitations**: Profiling adds compilation overhead, and the greedy heuristic may not find the global optimum [S1].

## Background
This method was introduced for optimizing the gradient computation of raymarching loops with Dirac delta parameters in differentiable volume rendering [S1]. It builds on the principles of reverse-mode automatic differentiation and checkpointing [S1]. The work originates from the paper 'A $\delta$' [S1].

## Sources
[S1] A $\delta$, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
