# SMT Parallelization with Logical Ray Lists

Also called: Logical Ray Lists, SMT Parallelization

## Overview
This method is a parallelization strategy for Simultaneous Multithreading (SMT) architectures that allows multiple threads to operate within the same processing block to share cache resources [S1, unofficial]. It solves race conditions and cache trashing when naive multithreading is applied to volume rendering on hardware where logical processors share physical execution units and caches [S1, unofficial]. Unlike [Ray Compaction](4039-ray-compaction.md), which focuses on data density, or [Manager/Workers Parallel Implementation](6359-manager-workers-parallel-implementation.md), which uses a master-slave hierarchy for general distribution, this method structures data access so threads process neighboring data items within a single block, avoiding synchronization overhead and cache conflicts [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volume dataset, a set of rays, the number of physical CPUs ($N_{phys}$), and the number of logical CPUs per physical CPU ($N_{log}$) [S1, unofficial].
*   **Output:** Rendered image pixels [S1, unofficial].

**Data Structures:**
*   **Ray Lists:** Each block maintains a separate ray list for every combination of physical and logical CPU [S1, unofficial].
*   **Layout:** Each block has $N_{phys} \times N_{log}$ ray lists [S1, unofficial].
*   **Fields:** Each ray list contains the rays currently assigned to that block for processing by a specific logical thread [S1, unofficial].

**Parameters:**
*   $N_{phys}$: Number of physical CPUs [S1, unofficial].
*   $N_{log}$: Number of logical CPUs per physical CPU, i.e., the number of threads that simultaneously process a block [S1, unofficial].

**Steps:**
1. Distribute blocks among the $N_{phys}$ physical processors [S1, unofficial].
2. Within a block, multiple threads (each on a logical CPU) simultaneously process rays [S1, unofficial].
3. Instead of one ray list per physical CPU, use $N_{log}$ lists per physical CPU [S1, unofficial].
4. Each block has $N_{phys} \times N_{log}$ ray lists [S1, unofficial].
5. A master thread preprocesses, assigns rays to entry blocks, and chooses lists of blocks that can be processed simultaneously with respect to eight principal viewing directions [S1, unofficial].
6. The master thread partitions these lists and sends them to slave threads, then sleeps until the slaves finish [S1, unofficial].
7. Slave threads send blocks to other slave threads, sleep after sending until the receivers finish, then send the next block [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_smt_volume(volume, rays, n_phys, n_log):
    # Each block has n_phys * n_log ray lists
    block_ray_lists = {bid: [[] for _ in range(n_phys * n_log)] for bid in volume.blocks}
    
    # Master thread (T0) preprocesses
    entry_blocks = [b for b in volume.blocks if any(r.starts_in(b) for r in rays)]
    
    # Choose lists of blocks that can be processed simultaneously with respect to 8 viewing directions
    processing_order = [entry_blocks[i] for i in range(0, len(entry_blocks), 8)]
    
    # Master partitions lists and sends to slave threads
    for block in processing_order:
        # Partition the block's ray lists among n_phys * n_log threads
        partitions = [[] for _ in range(n_phys * n_log)]
        for i, ray_list in enumerate(block_ray_lists[block]):
            for ray in ray_list:
                partitions[i].append(ray)
        
        # Send partitions to slave threads
        for i in range(n_phys * n_log):
            dispatch_thread(i, partitions[i])
        
        # Master sleeps until slaves finish
        synchronize_threads()
        
        # After completion, update lists for rays that exited
        for i in range(n_phys * n_log):
            for ray in partitions[i]:
                if ray_exits_block(ray, block):
                    next_block = compute_next_block(ray, block)
                    next_cpu = get_thread_cpu(i)
                    block_ray_lists[next_block][next_cpu].append(ray)
        
        # Clear processed lists and send next block
        block_ray_lists[block] = [[] for _ in range(n_phys * n_log)]

def dispatch_thread(thread_id, ray_subset):
    # Standard thread dispatch operation
    pass

def synchronize_threads():
    # Standard barrier/sleep operation
    pass

def ray_exits_block(ray, block):
    # Standard geometric intersection check
    pass

def compute_next_block(ray, block):
    # Standard traversal logic to find adjacent block
    pass

def get_thread_cpu(thread_id):
    # Standard mapping of thread ID to logical CPU ID
    pass
```

**Edge Cases and Pitfalls:**
*   **Cache Trashing:** Treating logical CPUs like physical CPUs leads to little or no performance increase, or even a decrease, due to cache trashing because logical processors share caches [S1, unofficial].
*   **Race Conditions:** If multiple threads try to add rays to the same ray list of a block, race conditions occur [S1, unofficial].
*   **Mitigation:** Threads must operate on neighboring data items within the same block, and each block uses per-logical-CPU ray lists to avoid synchronization overhead [S1, unofficial].

## Subtopics

### SMP Parallelization with Per-CPU Ray Lists
A variant for Symmetric Multiprocessing (SMP) systems where blocks are partitioned among physical CPUs [S1, unofficial]. To avoid race conditions and synchronization overhead when adding rays to block lists, each block maintains a separate ray list for every physical CPU [S1, unofficial]. When a block is processed, rays from all its per-CPU lists are cast [S1, unofficial]. When a ray leaves the block, it is added to the new block's ray list corresponding to the CPU currently processing the ray [S1, unofficial]. This avoids the drastic performance overhead of mutexes or critical sections required if rays from two simultaneously processed blocks target the same subsequent block [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Increases by a factor of $N_{log}$ compared to single-threaded block processing due to the replication of ray lists per logical CPU [S1, unofficial].
*   **Performance:** On systems with SMT (e.g., Hyper-Threading), performance gains are achieved only if threads operate on neighboring data items within the same block [S1, unofficial]. Naive distribution across logical CPUs without this constraint leads to cache trashing and no performance gain [S1, unofficial].
*   **Strengths:** Avoids synchronization overhead by design and utilizes shared cache resources effectively [S1, unofficial].
*   **Limitations:** Requires careful data partitioning and is highly dependent on hardware cache architecture [S1, unofficial].
*   **When to use:** SMT-enabled CPUs where cache sharing is a bottleneck for other parallelization methods [S1, unofficial].
*   **When not to use:** SMP systems without SMT or systems where cache trashing cannot be mitigated by data locality [S1, unofficial].

## Background
SMT is a concept well-known in workstation and mainframe hardware, based on the observation that processor execution resources are rarely fully utilized [S1, unofficial]. It uses multiple logical processors sharing the resources of one physical processor to increase CPU utilization by providing more independent instructions [S1, unofficial]. The specific implementation called Hyper-Threading was first available on the Pentium 4 CPU and typically supports two logical CPUs per physical CPU [S1, unofficial]. This parallelization strategy was developed to address the challenges of applying parallel volume rendering to such architectures, specifically the issues of cache sharing and race conditions in ray list management [S1, unofficial].

## Sources
[S1] Efficient Volume Visualization of Large Medical Datasets, https://old.cescg.org/CESCG-2004/web/Bruckner-Stefan/html/, fetched 2026-10-30 (unofficial)
