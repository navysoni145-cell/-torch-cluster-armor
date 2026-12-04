# 🛡️ Torch Cluster Armor (`torch_cluster_armor`)

**Production-grade reliability primitives for PyTorch distributed (DDP/FSDP) and single-GPU pre-training.**

Large-scale model training runs rarely fail cleanly—they silently hang on NCCL collectives while burning GPU hours, deadlock when a single rank hits CUDA Out-of-Memory (OOM), or corrupt checkpoints and suffer loss spikes on mid-epoch restarts.

**`torch_cluster_armor`** wraps your PyTorch training loop with four lightweight, zero-bloat resilience components that work seamlessly across multi-node clusters and single-GPU setups.

---

## ⚡ Core Components

1. **`configure_distributed_env()`**
   - Hardens `TORCH_NCCL_ASYNC_ERROR_HANDLING`, enables the NCCL Flight Recorder (`TORCH_NCCL_TRACE_BUFFER_SIZE`), and sets `expandable_segments:True` to prevent CUDA allocator fragmentation.
2. **`DeadlockWatchdog`**
   - Daemon heartbeat monitor that detects silent collective stalls, dumps full Python thread stack traces via `faulthandler` to `./deadlock_dumps/`, and force-exits (`os._exit(124)`) so cluster orchestrators (Slurm/Kubernetes) can immediately restart instead of idling GPUs at 0% utilization.
3. **`MemoryGuard`**
   - **`oom_safe_step()`**: Catches single-rank `torch.cuda.OutOfMemoryError` on outlier sequence lengths and broadcasts the failure via `dist.all_reduce(MAX)` so all ranks skip the step in lockstep without deadlocking.
   - **`maybe_defragment()`**: Synchronizes `torch.cuda.empty_cache()` across ranks only when fragmentation or allocator retries spike.
4. **`AtomicCheckpointManager` & `ResumableDistributedSampler`**
   - Uses PyTorch Distributed Checkpointing (`dcp`) in multi-GPU mode with an automatic `torch.save` fallback on single-GPU/CPU.
   - Saves per-rank RNG states (`python`, `numpy`, `torch_cpu`, `torch_cuda_all`) and exact sample offsets within an epoch for **zero-drift resume**.
   - Commits checkpoints atomically (`.tmp` → `COMMITTED` → `os.replace`) so mid-save crashes never corrupt valid weights.

---

## 📦 Quick Start

```python
from torch_cluster_armor import (
    configure_distributed_env,
    DeadlockWatchdog,
    MemoryGuard,
    ResumableDistributedSampler,
    AtomicCheckpointManager,
)

# 1. MUST be called before CUDA / process group initialization
configure_distributed_env(nccl_timeout_sec=300)

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

# Initialize your model, optimizer, dataset, and distributed process group...
sampler = ResumableDistributedSampler(dataset, seed=42)
loader = DataLoader(dataset, batch_size=32, sampler=sampler)

watchdog = DeadlockWatchdog(timeout_sec=180.0)
mem_guard = MemoryGuard(frag_threshold=0.30, check_every_n_steps=50)
ckpt_mgr = AtomicCheckpointManager(root_dir="./checkpoints", keep_last_n=3)

# Resume cleanly from the latest COMMITTED checkpoint (if any)
start_step = ckpt_mgr.load_latest(model, optimizer, sampler)
watchdog.start()

step = start_step
for epoch in range(sampler.epoch, total_epochs):
    if step == 0 or sampler.samples_seen_in_epoch == 0:
        sampler.set_epoch(epoch)

    for batch in loader:
        step += 1
        watchdog.heartbeat(phase=f"step_{step}")

        with mem_guard.oom_safe_step(optimizer) as status:
            loss = compute_loss(model, batch)
            loss.backward()

        if status["oom"]:
            # All ranks skip together cleanly—zero cluster deadlock
            continue

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        sampler.advance(len(batch))
        mem_guard.maybe_defragment(step)

        if step % 500 == 0:
            watchdog.heartbeat(phase="checkpoint")
            ckpt_mgr.save(step, model, optimizer, sampler)

watchdog.stop()
```

---

## 🏗️ Architecture Highlights

| Failure Mode | Standard PyTorch Behavior | With `torch_cluster_armor` |
| :--- | :--- | :--- |
| **Silent NCCL Stall** | Burns GPU compute indefinitely at 0% progress | Dumps all thread tracebacks & exits cleanly (`124`) |
| **Single-Rank OOM** | One rank crashes/skips; peer ranks hang on `all_reduce` | Cluster-wide OOM sync skips step in lockstep |
| **Crash During Save** | Corrupted half-written checkpoint file | Atomic `.tmp` staging + `COMMITTED` marker |
| **Mid-Epoch Restart** | Replays duplicate batches & causes loss spike | Restores exact sample offset + per-rank CUDA RNG |
