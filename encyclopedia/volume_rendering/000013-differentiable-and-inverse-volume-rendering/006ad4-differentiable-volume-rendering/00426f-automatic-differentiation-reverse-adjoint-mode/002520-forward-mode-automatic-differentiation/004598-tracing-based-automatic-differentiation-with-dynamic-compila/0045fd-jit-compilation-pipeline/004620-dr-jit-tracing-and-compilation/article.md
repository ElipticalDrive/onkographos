# Dr.Jit Tracing and Compilation

Also called: DrJit

## Overview
Dr.Jit Tracing and Compilation is a just-in-time system that converts traced Python-like computation into optimized kernels for CPUs and GPUs [S1]. It solves high compilation overhead and poor runtime performance in dynamic dispatch scenarios common in differentiable rendering by generating indirect calls to separate subroutines rather than merging functions into a single large kernel body or committing loop state to memory at every iteration [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A Python program containing tensor operations, loops, and polymorphic function calls (e.g., closures, instance attributes) [S1].
- **Output:** Compiled kernels [G].

**Data Structures:**
- **Traced Graph:** A representation of the computation where operations, loops, and function calls are recorded as nodes [G].
- **Kernel Registry:** Stores compiled subroutines. Dr.Jit exploits redundancy by identifying identical functions from dynamic dispatch and generating indirect calls to them for separate compilation [S1].
- **Side Effect Queue:** Tracks variables affected by mutable operations (scatter operations and atomic scatter-reductions) [S1]. Read access or arithmetic involving variables marked as affected by queued side effects triggers a kernel launch to materialize them [S1].

**Steps:**
1. **Tracing:** The Python interpreter is wrapped to record operations into a graph [G]. Loops are either recorded as single nodes or executed via wavefront-style kernels depending on configuration flags [S1].
2. **Redundancy Detection:** The system analyzes the traced graph to identify identical subroutines from dynamic dispatch [S1]. Deduplication reduces backend compilation time to a constant when functions are identical [S1].
3. **Kernel Assembly:** Tracing and kernel assembly are distinct phases that constitute a small portion of total computation time [S1]. The system assembles IR based on the traced graph and configuration flags [S1].
4. **Compilation:** The assembled IR is passed to the backend compiler [G]. Dr.Jit generates indirect calls to subroutines for separate compilation, unlike JAX which merges functions into one large body [S1].
5. **Execution:** The compiled kernel is launched [G]. Variables affected by queued side effects are materialized via kernel launch before read access or arithmetic [S1].

**Parameters:**
- **Loop Handling:** Flags control whether loops are traced (`trace`) or executed via wavefront-style kernels (`wavefront`) [S1].
- **Dispatch Handling:** Flags control whether polymorphic calls are traced or grouped by instance to launch maximally coherent kernels per group [S1].
- **Typical values:** Not given in the sources.

**Edge Cases and Pitfalls:**
- **Compilation Timeout:** Nontrivial examples with custom computation, loops, and dynamic dispatch tracing can cause JAX/XLA to timeout [S1].
- **Side Effects:** Mutable operations (scatter, atomic reductions) require explicit kernel launches to materialize state before read access or arithmetic [S1].
- **Register Pressure:** Merging all functions into one large kernel (as JAX does with `jax.lax.switch()`) exacerbates register allocation costs [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def trace_and_compile(program, loop_mode='trace', dispatch_mode='indirect_call'):
    # 1. Tracing: wrap interpreter to record operations, loops, and calls into a graph [G]
    graph = []
    for node in program.nodes:
        graph.append({'type': node.type, 'id': node.id, 'args': node.args})

    # 2. Redundancy Detection: identify identical subroutines to reduce compilation time [S1]
    unique_subroutines = set()
    deduplicated_graph = []
    for node in graph:
        if node['type'] == 'function_call':
            if node['id'] not in unique_subroutines:
                unique_subroutines.add(node['id'])
                deduplicated_graph.append(node)
        else:
            deduplicated_graph.append(node)

    # 3. Kernel Assembly: generate IR based on tracing flags [S1]
    # Tracing and kernel assembly are distinct phases that constitute a small portion of total time [S1]
    if loop_mode == 'trace' and dispatch_mode == 'indirect_call':
        kernel_ir = assemble_single_kernel(deduplicated_graph)
    elif loop_mode == 'wavefront':
        kernel_ir = assemble_wavefront_kernels(deduplicated_graph)

    # 4. Side Effect Handling: materialize state for variables affected by scatter/atomic ops [S1]
    materialized_ir = []
    for node in kernel_ir:
        if node['type'] in ('scatter', 'atomic_reduce'):
            materialized_ir.append({'type': 'materialize', 'target': node['target']})
        materialized_ir.append(node)

    # 5. Compilation: pass IR to backend compiler [G]
    compiled_kernel = compile_ir(materialized_ir)
    return compiled_kernel

def assemble_single_kernel(graph):
    # Generate indirect calls to subroutines for separate compilation [S1]
    ir = []
    for node in graph:
        if node['type'] == 'function_call':
            ir.append({'type': 'indirect_call', 'target': node['id'], 'args': node['args']})
        else:
            ir.append(node)
    return ir

def assemble_wavefront_kernels(graph):
    # Group wavefronts by instance to launch maximally coherent kernels per group [S1]
    instances = {}
    for node in graph:
        inst = node.get('instance', 'default')
        instances.setdefault(inst, []).append(node)
    return [{'type': 'wavefront_kernel', 'body': wf} for wf in instances.values()]

def compile_ir(ir):
    # Standard backend compilation (e.g., LLVM) [G]
    return {'status': 'compiled', 'ir': ir}
```

## Subtopics

### Wavefront-style Evaluation
A tracing behavior mode where Dr.Jit executes loops using a sequence of wavefront-style kernels, or groups wavefronts by instance to launch maximally coherent kernels per group [S1]. It provides an intermediate configuration between full megakernel and full wavefront-style evaluation resembling Enoki [S1]. Wavefront-style execution reduces GPU performance by a factor of 2.0–7.7× compared to megakernels, while the same experiment on the CPU can increase cost by a factor of more than 100× [S1]. Memory usage is significant in this configuration, and tracing and kernel assembly only constitute a small portion of the total computation time [S1].

## Operating characteristics
- **Time Complexity:** Backend compilation time is reduced to a constant when functions are identical due to deduplication and indirect calls, whereas JAX/XLA compilation time grows with input program size [S1].
- **Memory Complexity:** Wavefront-style evaluation requires significant memory for intermediate data, as large amounts of data must be read and written [S1].
- **Performance:** Megakernels outperform wavefront-style evaluation significantly. On GPU, wavefront-style is 2.0–7.7× slower; on CPU, it is >100× slower [S1]. Micro-benchmark results for loop iteration count 10 show DrJit at 0.72s versus JAX at 12.51s, and for instance count 150 with de-duplicated functions, DrJit at 0.26s versus JAX at 26.09s [S1].
- **Strengths:** Handles dynamic dispatch efficiently; avoids compilation timeouts; reduces register pressure via indirect calls.
- **Limitations:** Wavefront-style mode has high runtime cost and memory usage [S1].
- **When to Use:** Use megakernels for performance-critical rendering. Avoid JAX/XLA for nontrivial dynamic dispatch due to timeout risks [S1].

## Background
Dr.Jit was introduced by Wenzel Jakob et al. in 2022 [S1]. It was developed to address the limitations of existing automatic differentiation systems in the context of differentiable rendering, particularly regarding compilation time and runtime performance for dynamic dispatch and loop handling [S1]. It is used in differentiable rendering frameworks such as Mitsuba 2 [S1].

## Sources
[S1] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
