# Threaded Chunk Rendering

Also called: RendererManager

## Overview
Threaded Chunk Rendering is a CPU-based parallelization strategy that decomposes a volumetric world into spatial chunks and dispatches their rendering to a managed thread pool [S1, unofficial]. It solves the performance bottleneck of single-threaded volume rendering by allowing multiple chunks to be processed simultaneously, leveraging Z-Buffering to handle overdraw within each chunk [S1, unofficial]. It differs from [CPU Multithreaded Rendering](6052-cpu-multithreaded-rendering.md) by explicitly managing chunk-level granularity and resource pooling, and from [Multi-GPU and Cluster Rendering](10538-multi-gpu-and-cluster-rendering.md) by operating entirely on the CPU without distributed or GPU-accelerated compute pipelines [S1, unofficial].

## How it works
**Inputs:** A grid of loaded world chunks, a maximum concurrency limit, and a renderer interface capable of processing a single chunk [S1, unofficial].
**Outputs:** Rendered data for each chunk, which is composited into the final image by the host renderer [G].

**Data Structures:**
The core state is held in a `RendererManager` object with the following fields:
* `freeRenderers`: A thread-safe queue storing available renderer instances (`ThreadsafeQueue<Renderer*>`) [S1, unofficial].
* `activeRenderers`: An atomic integer tracking the number of currently executing rendering threads, initialized to 0 [S1, unofficial].
* `mtx`: A mutex protecting the condition variable and queue state [S1, unofficial].
* `cv`: A condition variable used to signal when a renderer becomes free or when all work is complete [S1, unofficial].

**Parameters:**
* `MAX_RENDERERS`: The maximum number of concurrent rendering threads. The source specifies a value of 20 [S1, unofficial].
* `CHUNK_SIZE`: The spatial dimension of a chunk. The source specifies a size of 8×8×8 blocks [S1, unofficial].
* `LOADED_WORLD_SIZE`: The bounds for the chunk iteration grid [S1, unofficial].

**Steps:**
1. Iterate over loaded world chunks using indices $i, j, k$ from $0$ to $LOADED\_WORLD\_SIZE$ [S1, unofficial].
2. For each chunk, invoke the `renderChunk` logic [S1, unofficial].
3. Inside `renderChunk`, acquire the mutex and wait on the condition variable while `activeRenderers >= MAX_RENDERERS` and `freeRenderers` is empty [S1, unofficial].
4. Pop a `Renderer` from `freeRenderers` or allocate a new one if the queue is empty [S1, unofficial].
5. Increment `activeRenderers` and release the mutex [S1, unofficial].
6. Spawn a detached thread that executes `Chunk::render(chunk, renderer)` [S1, unofficial].
7. When a renderer finishes, call `freeRenderer` to push the renderer back into `freeRenderers`, decrement `activeRenderers`, and notify `cv` if `activeRenderers` reaches 0 [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import threading
import queue

class RendererManager:
    def __init__(self, max_renderers: int):
        self.max_renderers = max_renderers
        self.free_renderers = queue.Queue()
        self.active_renderers = 0
        self.mtx = threading.Lock()
        self.cv = threading.Condition(self.mtx)

    def dispatch_chunk(self, chunk):
        renderer = None
        with self.mtx:
            while self.active_renderers >= self.max_renderers and self.free_renderers.empty():
                self.cv.wait()
            if not self.free_renderers.empty():
                renderer = self.free_renderers.get()
            else:
                renderer = Renderer()
            self.active_renderers += 1
        thread = threading.Thread(target=chunk.render, args=(renderer, self), daemon=True)
        thread.start()

    def free_renderer(self, renderer):
        with self.mtx:
            self.free_renderers.put(renderer)
            self.active_renderers -= 1
            if self.active_renderers == 0:
                self.cv.notify_all()

class Chunk:
    def render(self, renderer, manager):
        if renderer is None:
            raise ValueError("Renderer is null")
        renderer.render_chunk(self)
        manager.free_renderer(renderer)
```

**Edge Cases and Pitfalls:**
* **Deadlock:** If `MAX_RENDERERS` is set too low relative to the number of chunks, and no renderers are returned to the pool, threads may wait indefinitely [G].
* **Degenerate Input:** Empty chunks or chunks with no visible geometry should be skipped or handled efficiently to avoid thread overhead [G].

## Subtopics

### [Mutex-based Read/Write Lock for Chunks](15924-mutex-based-read-write-lock-for-chunks.md)
Implements a reader-writer lock to synchronize access to individual volume rendering chunks, allowing multiple concurrent readers while ensuring exclusive access for writers. It builds on [Threaded Chunk Rendering](8234-threaded-chunk-rendering.md) by providing the fine-grained synchronization primitive required for parallel chunk processing [G]. It differs from standard mutexes by permitting concurrent read access, which is critical when multiple threads need to sample or render the same static chunk simultaneously without blocking [G]. Choose it when concurrent read access to static chunks is required without blocking other threads [G].

## Operating characteristics
* **Time Complexity:** Not given in the sources. [S1, unofficial]
* **Memory Complexity:** Not given in the sources. [S1, unofficial]
* **Measured Performance:** In a test on a 4×4×4 chunk configuration, Z-Buffering provided a 1.33× speedup over the Painters Algorithm (0.0277s vs 0.0368s per frame, ~600 FPS vs ~270 FPS) [S1, unofficial].
* **Scaling:** Not given in the sources. [S1, unofficial]
* **Strengths:** Effective utilization of multi-core CPUs; simple to implement using standard threading primitives; Z-Buffering handles overdraw efficiently within chunks [S1, unofficial].
* **Limitations:** Not given in the sources. [S1, unofficial]
* **When to Use:** Not given in the sources. [S1, unofficial]
* **When Not to Use:** Not given in the sources. [S1, unofficial]

## Background
The method originates from an unofficial C++ implementation exploring voxel rendering techniques, specifically utilizing chunking, Z-Buffering, and multi-threading [S1, unofficial]. The developer noted plans to combine this chunking system with a Voxel Octree and multi-threading, initially switching from a Painters Algorithm to Z-Buffering for significant performance gains [S1, unofficial]. The implementation uses a thread pool pattern with condition variable synchronization to manage renderer resources [S1, unofficial].

## Sources
[S1] VidFurlan/Voxel1993, https://github.com/VidFurlan/Voxel1993, fetched 2026-10-27 (unofficial)
