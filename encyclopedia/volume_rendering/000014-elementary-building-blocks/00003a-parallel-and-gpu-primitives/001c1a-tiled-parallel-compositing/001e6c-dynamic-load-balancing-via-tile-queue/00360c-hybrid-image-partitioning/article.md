# Hybrid Image Partitioning

Also called: Task Queue Image Partitioning, distributed task queue

## Overview
Hybrid Image Partitioning is a parallel volume rendering scheme that combines static block assignment with dynamic tile grabbing to balance computational load while minimizing redundant voxel accesses [S1]. It addresses the trade-off between the poor load distribution of static contiguous partitioning and the excessive overlapping voxel accesses of static interleaved partitioning [S1]. By distributing queue management across processors, it avoids the bottleneck of centralized dynamic partitioning as processor counts increase [S1].

## How it works
**Inputs:** Image plane dimensions, number of processors $P$, volume dataset [S1].
**Outputs:** Rendered image [S1].
**Data Structures:** Image plane divided into $P$ contiguous rectangular blocks of comparable size [S1]. Each block is subdivided into fixed-size square image tiles [S1]. One task queue per processor contains the tiles assigned to that processor's block [S1]. The queues are distributed; each processor manages its own queue and can access queues of other processors [S1].
**Steps:**
1. **Static Partitioning:** Divide the image plane into $P$ contiguous rectangular blocks of comparable size [S1].
2. **Tile Division:** Divide each image block into fixed-size square image tiles [S1].
3. **Initial Assignment:** Statically assign each image block to one processor. Each processor begins ray tracing the tiles in its assigned block in scan line order [S1].
4. **Dynamic Load Balancing:** When a processor finishes all tiles in its assigned block, it grabs an unprocessed image tile from the next processor in scan line order that has not yet finished its block [S1].
5. **Completion:** Processors continue to grab tiles from other processors' queues until all tiles are completed [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Queue:
    def __init__(self):
        self.items = []
    def enqueue(self, item):
        self.items.append(item)
    def dequeue(self):
        return self.items.pop(0) if self.items else None
    def is_empty(self):
        return len(self.items) == 0

class Tile:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

def ray_trace_tile(tile, volume_data):
    # Cast rays for pixels in tile range and accumulate color/opacity
    pass

def hybrid_image_partitioning(image_width, image_height, num_processors, volume_data, tile_size):
    # Step 1 & 2: Static Partitioning and Tile Division
    # Divide image plane into P contiguous rectangular blocks of comparable size
    block_w = image_width // num_processors
    queues = [Queue() for _ in range(num_processors)]

    for proc_id in range(num_processors):
        start_x = proc_id * block_w
        end_x = min(start_x + block_w, image_width)
        start_y, end_y = 0, image_height

        # Step 2: Divide each block into fixed-size square image tiles
        for y in range(start_y, end_y, tile_size):
            for x in range(start_x, end_x, tile_size):
                w = min(tile_size, end_x - x)
                h = min(tile_size, end_y - y)
                queues[proc_id].enqueue(Tile(x, y, w, h))

    # Step 3, 4, 5: Initial Assignment, Dynamic Load Balancing, Completion
    def processor_loop(proc_id):
        while True:
            tile = None
            # Try own queue first (scan line order within block)
            if not queues[proc_id].is_empty():
                tile = queues[proc_id].dequeue()
            else:
                # Step 4: Grab from next processor in scan line order
                next_proc = (proc_id + 1) % num_processors
                while next_proc != proc_id:
                    if not queues[next_proc].is_empty():
                        tile = queues[next_proc].dequeue()
                        break
                    next_proc = (next_proc + 1) % num_processors

            if tile is not None:
                ray_trace_tile(tile, volume_data)
            else:
                # Step 5: Check if all tiles are completed
                if all(q.is_empty() for q in queues):
                    break
```

**Parameters:**
- **Tile Size:** Fixed-size square tiles [S1].
- **Block Size:** Comparable size blocks [S1].

**Edge Cases and Pitfalls:**
- **Adaptive Image Sampling Dependencies:** In adaptive image sampling, adjacent image sample regions share corner pixel values, creating dependencies between tiles [S1]. If adjacent tiles are processed by different processors, synchronization or replicated computation is required [S1]. The method minimizes this by initially assigning spatially adjacent tiles to the same processor [S1]. If a tile is grabbed from another processor, the synchronization overhead remains small because most adjacent tiles are still processed by the same processor [S1].
- **Centralized Bottleneck:** Centralized dynamic partitioning becomes a bottleneck as processor count increases [S1]. This method avoids this by distributing queue management across processors [S1].

## Subtopics

### [Ray Queue Scheduling](9710-ray-queue-scheduling.md)
Ray Queue Scheduling is a hybrid load-balancing scheme for distributed ray tracing that dynamically updates task assignments within the local partition of each render node. It addresses uneven computational loads by processing one cell at a time and routing rays to the queues of their next intersected cells. The method builds on [Hybrid Image Partitioning](7675-hybrid-image-partitioning.md).

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources [S1].
**Measured Performance:** Not given in the sources [S1].
**Scaling:** Scales better than centralized dynamic partitioning because queue management is distributed [S1].
**Strengths and Limitations:** Strengths: Better load distribution than static contiguous partitioning [S1]. Minimizes overlapping voxel accesses compared to static interleaved partitioning [S1]. Avoids centralized bottleneck [S1]. Limitations: Requires synchronization or replicated computation for adaptive image sampling when adjacent tiles are processed by different processors [S1].
**When to Use:** When load distribution is critical and the image complexity varies significantly across the image plane [S1].
**When Not to Use:** Not given in the sources [S1].

## Background
**Origin:** The method was introduced in "Volume rendering on scalable shared-memory MIMD architectures" (1992) [S1].
**History and Development:** The method was implemented on the DASH architecture [S1].
**Where it is used:** Parallel volume rendering on scalable shared-memory MIMD architectures [S1].

## Sources
[S1] Volume rendering on scalable shared-memory MIMD architectures, https://doi.org/10.1145/147130.147141, fetched 2026-10-25
