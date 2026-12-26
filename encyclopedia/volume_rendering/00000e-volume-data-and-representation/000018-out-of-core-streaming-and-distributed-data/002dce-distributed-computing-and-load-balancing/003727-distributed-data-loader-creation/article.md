# Distributed Data Loader Creation

## Overview
Distributed Data Loader Creation assembles a data loading pipeline configured for distributed training environments [S1, unofficial]. It solves the problem of correctly pairing a dataset with a sampler that respects the global process rank and world size, ensuring each process handles a unique, non-overlapping subset of the data [S1, unofficial]. It operates at the data ingestion layer rather than the rendering or compositing layer, ensuring data availability and partitioning before the volume rendering pipeline begins [S1, unofficial]. The method builds on [Distributed computing and load balancing](5624-distributed-computing-and-load-balancing.md) by handling the initial data distribution phase.

## How it works
The method constructs a data loading pipeline by resolving the distributed environment context, selecting an appropriate sampler, and instantiating the loader [S1, unofficial].

**Inputs:**
*   `dataset`: A dataset object or a string representation of one.
*   `batch_size`: Integer, number of samples per batch.
*   `shuffle`: Boolean, whether to shuffle data.
*   `world_size`: Integer, total number of processes in the distributed group.
*   `rank`: Integer, unique identifier of the current process.
*   `drop_last`: Boolean, whether to drop the last incomplete batch.
*   `num_workers`: Integer, number of subprocesses for data loading.
*   `pin_memory`: Boolean, whether to pin memory for faster GPU transfer.
*   `distributed_initialized`: Boolean, whether the distributed backend is active.

**Outputs:**
*   `loader`: A configured data loader instance.

**Data Structures:**
*   `DataLoader`: Standard container holding the dataset, sampler, and batch sampler.
*   `Sampler`: An iterable object yielding indices. The specific type depends on the fallback logic [S1, unofficial].

**Steps:**
1.  **Dataset Resolution**: If the input `dataset` is a string, evaluate it to obtain the actual dataset object [S1, unofficial].
    $$ \text{if } \text{type}(\text{dataset}) == \text{str}: \quad \text{dataset} = \text{eval}(\text{dataset}) $$
2.  **Environment Query**: Retrieve the total number of processes (`world_size`) and the current process index (`rank`) from the distributed backend [S1, unofficial].
    $$ \text{world\_size} = \text{get\_world\_size}() $$
    $$ \text{rank} = \text{get\_rank}() $$
3.  **Sampler Selection**: Attempt to create a dataset-specific sampler [S1, unofficial]. This is preferred if the dataset implements a `make_sampler` method, as it may contain domain-specific logic [S1, unofficial].
    $$ \text{try}: \quad \text{sampler} = \text{dataset.make\_sampler}(\text{batch\_size}, \text{shuffle}, \text{world\_size}, \text{rank}, \text{drop\_last}) $$
4.  **Fallback Logic**: If the dataset does not support a custom sampler (raising `AttributeError` or `NotImplementedError`), apply the following hierarchy [S1, unofficial]:
    *   If the distributed backend is initialized, use the standard `DistributedSampler` [S1, unofficial]. This sampler automatically handles shuffling and partitioning indices across ranks to ensure no overlap [S1, unofficial].
    *   Else if `shuffle` is true, use `RandomSampler` [S1, unofficial].
    *   Else, use `SequentialSampler` [S1, unofficial].
    $$ \text{except} \ (\text{AttributeError}, \text{NotImplementedError}): $$
    $$ \quad \text{if } \text{is\_distributed\_initialized}(): \quad \text{sampler} = \text{DistributedSampler}(\text{dataset}, \text{num\_replicas}=\text{world\_size}, \text{rank}=\text{rank}) $$
    $$ \quad \text{elif } \text{shuffle}: \quad \text{sampler} = \text{RandomSampler}(\text{dataset}) $$
    $$ \quad \text{else}: \quad \text{sampler} = \text{SequentialSampler}(\text{dataset}) $$
5.  **Loader Instantiation**: Create and return the `DataLoader` using the selected sampler and provided configuration parameters [S1, unofficial].
    $$ \text{return } \text{DataLoader}(\text{dataset}, \text{sampler}=\text{sampler}, \text{batch\_size}=\text{batch\_size}, \text{num\_workers}=\text{num\_workers}, \text{pin\_memory}=\text{pin\_memory}, \text{drop\_last}=\text{drop\_last}) $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_data_loader(dataset, batch_size, shuffle, world_size, rank, drop_last, num_workers=0, pin_memory=False, distributed_initialized=False):
    # Standard helper definitions for self-containment
    # is_distributed_initialized() checks the active distributed backend state
    # DistributedSampler, RandomSampler, SequentialSampler, DataLoader are standard PyTorch constructs
    
    # Step 1: Resolve dataset if string
    if isinstance(dataset, str):
        dataset = eval(dataset)

    # Step 2: Get distributed context
    ws = world_size
    r = rank

    # Step 3 & 4: Sampler Selection
    sampler = None
    try:
        # Attempt dataset-specific sampler
        sampler = dataset.make_sampler(
            batch_size=batch_size,
            shuffle=shuffle,
            world_size=ws,
            rank=r,
            drop_last=drop_last
        )
    except (AttributeError, NotImplementedError):
        # Fallback hierarchy
        if distributed_initialized:
            sampler = DistributedSampler(dataset, num_replicas=ws, rank=r, shuffle=shuffle)
        elif shuffle:
            sampler = RandomSampler(dataset)
        else:
            sampler = SequentialSampler(dataset)

    # Step 5: Create DataLoader
    loader = DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )
    return loader
```

**Edge Cases and Pitfalls:**
*   **Distributed Initialization**: The fallback to `DistributedSampler` requires the distributed backend to be properly initialized [S1, unofficial]. If not initialized, the code falls back to local samplers, which may cause data duplication across ranks if the user assumes distributed behavior [S1, unofficial].
*   **Shuffle Consistency**: When using `DistributedSampler`, the `shuffle` parameter must be consistent across all ranks to ensure correct epoch shuffling behavior [S1, unofficial].

## Subtopics

### Distributed Dataset Storage and Loading
A storage strategy for handling large decoded datasets by distributing them across machines' CPU pinned memory and fetching on demand [S2, unofficial]. It pre-decodes images and stores them in CPU pinned memory, assigning each machine a fraction of the total images to avoid CPU out-of-memory (OOM) errors [S2, unofficial]. During training, GPUs attempt to retrieve ground-truth images from their local subset; if not found, they fetch from another process via communication [S2, unofficial]. This approach avoids the CPU OOM errors associated with naive replication of large high-resolution scenes [S2, unofficial]. It leverages offline bipartite graph partitioning to co-locate camera views with their visible points, increasing the likelihood of local hits [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(1)$ for the creation logic itself, assuming `make_sampler` or `DistributedSampler` initialization is constant relative to the dataset size [G]. The cost is dominated by the subsequent data fetching [S1, unofficial].
*   **Memory Complexity**: Depends on the sampler and dataset storage [S1, unofficial]. The standard `DistributedSampler` stores indices, which is $O(N)$ where $N$ is the dataset size [G]. The variant reduces per-node memory pressure by partitioning the dataset across nodes [S2, unofficial].
*   **Measured Performance**: Not given in the sources.
*   **Strengths**: Ensures data consistency across distributed processes; flexible fallback mechanism allows it to work with both custom and standard PyTorch datasets [S1, unofficial].
*   **Limitations**: The fallback logic may lead to suboptimal performance if a dataset-specific sampler was intended but failed silently [S1, unofficial].
*   **When to use**: When initializing distributed training pipelines where data partitioning must align with the distributed backend [S1, unofficial].
*   **When not to use**: When using non-PyTorch frameworks or when the dataset requires complex, non-index-based distribution logic not supported by the fallback samplers [S1, unofficial].

## Background
The method addresses the common boilerplate required to correctly configure data loading in multi-GPU environments, abstracting away the complexity of sampler selection [S1, unofficial]. The variant involving distributed dataset storage was developed to handle the memory constraints of large-scale point-based differentiable rendering, where decoded images can reach hundreds of gigabytes [S2, unofficial].

## Sources
[S1] NVlabs/InstantSplat, https://github.com/NVlabs/InstantSplat, fetched 2026-10-27 (unofficial)
[S2] Scaling Point-based Differentiable Rendering for Large-scale Reconstruction, https://doi.org/10.48550/arxiv.2512.20017, fetched 2026-10-26 (unofficial)
