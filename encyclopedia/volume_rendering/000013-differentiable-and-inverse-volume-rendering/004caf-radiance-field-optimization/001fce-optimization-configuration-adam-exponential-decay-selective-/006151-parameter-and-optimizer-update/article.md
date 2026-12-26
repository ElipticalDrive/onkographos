# Parameter and Optimizer Update
Also called: Update Param with Optimizer

## Overview
A utility to update model parameters and their corresponding optimizer states using custom functions, handling both optimized and un-optimized parameters [S1, unofficial].

## How it works
**Inputs and Outputs:**
- `params`: Dictionary mapping parameter names to tensors.
- `optimizers`: Dictionary mapping parameter names to optimizer objects.
- `param_fn`: Callable taking parameter name and tensor, returning new tensor [S1, unofficial].
- `optimizer_fn`: Callable taking optimizer state key and value, returning new state value [S1, unofficial].
- `optimizers_prefix`: String prefix for optimizer keys [S1, unofficial].

**Steps:**
1. **Split Names:** Separate parameter names into `optimized_names` (present in `optimizers`) and `un_optimized_names` (not present) [S1, unofficial].
2. **Update Optimized Parameters:** For each `name` in `optimized_names`, retrieve the `optimizer` and `param` tensor [S1, unofficial]. Extract the parameter state from the optimizer [S1, unofficial]. Apply `optimizer_fn` to each state key except `'step'` to update the state value [S1, unofficial]. Apply `param_fn` to compute the new parameter tensor [S1, unofficial]. Update the optimizer's parameter groups and state dictionary with the new parameter and updated state [S1, unofficial].
3. **Update Un-Optimized Parameters:** For each `name` in `un_optimized_names`, apply `param_fn` and update the parameter in the `params` dictionary [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_parameters(params, optimizers, param_fn, optimizer_fn, optimizers_prefix):
    optimized_names = []
    un_optimized_names = []
    
    for name in params:
        if name in optimizers:
            optimized_names.append(name)
        else:
            un_optimized_names.append(name)
            
    for name in optimized_names:
        optimizer = optimizers[name]
        param = params[name]
        param_state = optimizer.state[name]
        
        for key in param_state:
            if key == 'step':
                continue
            param_state[key] = optimizer_fn(key, param_state[key])
            
        new_param = param_fn(name, param)
        params[name] = new_param
        
        for group in optimizer.param_groups:
            if name in group['params']:
                group['params'][0] = new_param
                
    for name in un_optimized_names:
        new_param = param_fn(name, params[name])
        params[name] = new_param
```

**Parameters:**
- `param_fn`: Callable taking parameter name and tensor, returning new tensor [S1, unofficial].
- `optimizer_fn`: Callable taking optimizer state key and value, returning new state value [S1, unofficial].
- `optimizers_prefix`: String prefix for optimizer keys [S1, unofficial].

**Edge Cases and Pitfalls:**
- The `optimizers_prefix` parameter is defined in the sources but its exact application logic for key matching is not specified [S1, unofficial].
- State keys explicitly named `'step'` are skipped during the `optimizer_fn` application [S1, unofficial].

## Subtopics

### Density Update with Adam
Builds lighting $L$ from density $\rho$ and lights [S2]. Renders image $I^c = R(\rho, L, c)$ [S2]. Computes gradient $\nabla_\rho = \partial L_\rho / \partial \rho$ [S2]. Updates $\rho$ with $\nabla_\rho$ using Adam optimizer [S2]. Clips negative density: $\rho \leftarrow \max(\rho, 0)$ [S2].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] carlinds/splatad, https://github.com/carlinds/splatad, fetched 2026-10-27 (unofficial)
[S2] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
