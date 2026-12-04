import faulthandler
import json
import os
import random
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np


def configure_distributed_env(
    nccl_timeout_sec: int = 300,
    trace_buffer_size: int = 2000,
) -> None:
    """
    MUST be called before `import torch` or CUDA initialization.
    Hardens NCCL error handling, enables the NCCL Flight Recorder, and
    configures PyTorch's CUDA allocator to minimize VRAM fragmentation.
    """
    env_defaults = {
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": str(nccl_timeout_sec),
        "TORCH_NCCL_TRACE_BUFFER_SIZE": str(trace_buffer_size),
        "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,garbage_collection_threshold:0.8",
    }
    for key, value in env_defaults.items():
        os.environ.setdefault(key, value)


import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import Dataset, Sampler


class DeadlockWatchdog:
    """
    Daemon thread that monitors step-level heartbeats. If a rank stalls
    (e.g., waiting on a mismatched collective), it dumps all Python thread
    stack traces to disk and forcefully terminates the process so the
    orchestrator can restart instead of burning GPU hours at 0% utilization.
    """

    def __init__(
        self,
        timeout_sec: float = 180.0,
        check_interval_sec: float = 10.0,
        dump_dir: str = "./deadlock_dumps",
    ) -> None:
        self.timeout_sec = timeout_sec
        self.check_interval_sec = check_interval_sec
        self.dump_dir = Path(dump_dir)
        self._last_beat = time.monotonic()
        self._phase = "init"
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        self._last_beat = time.monotonic()
        self._thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name="NCCLWatchdog"
        )
        self._thread.start()

    def heartbeat(self, phase: str = "step") -> None:
        self._last_beat = time.monotonic()
        self._phase = phase

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self.check_interval_sec):
            elapsed = time.monotonic() - self._last_beat
            if elapsed > self.timeout_sec:
                rank = dist.get_rank() if dist.is_initialized() else 0
                dump_path = self.dump_dir / f"hang_rank_{rank}_{int(time.time())}.log"
                with open(dump_path, "w", encoding="utf-8") as f:
                    f.write(
                        f"WATCHDOG TIMEOUT on rank {rank} after {elapsed:.1f}s "
                        f"(last phase: '{self._phase}')\n\n"
                    )
                    faulthandler.dump_traceback(file=f, all_threads=True)

                sys.stderr.write(
                    f"[DeadlockWatchdog] Rank {rank} hung for {elapsed:.1f}s in "
                    f"phase '{self._phase}'. Stack dump saved to {dump_path}. "
                    f"Force-exiting.\n"
                )
                sys.stderr.flush()
                os._exit(124)


class MemoryGuard:
    """
    Monitors CUDA allocator fragmentation and safely handles single-rank OOMs.
    If one rank OOMs on an outlier sequence, all ranks are notified via an
    all-reduce so they skip the step in lockstep (preventing deadlocks).
    """

    def __init__(
        self,
        frag_threshold: float = 0.30,
        check_every_n_steps: int = 50,
    ) -> None:
        self.frag_threshold = frag_threshold
        self.check_every_n_steps = check_every_n_steps
        self._prev_retries = 0

    def maybe_defragment(self, step: int) -> bool:
        if not torch.cuda.is_available() or step % self.check_every_n_steps != 0:
            return False

        stats = torch.cuda.memory_stats()
        reserved = stats.get("reserved_bytes.all.current", 0)
        allocated = stats.get("allocated_bytes.all.current", 0)
        retries = stats.get("num_alloc_retries", 0)

        frag_ratio = (reserved - allocated) / max(reserved, 1)
        retry_spike = retries > self._prev_retries
        self._prev_retries = retries

        needs_clear = 1 if (frag_ratio > self.frag_threshold or retry_spike) else 0
        if dist.is_initialized():
            flag = torch.tensor([needs_clear], device="cuda", dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            needs_clear = int(flag.item())

        if needs_clear:
            torch.cuda.empty_cache()
            return True
        return False

    @contextmanager
    def oom_safe_step(self, optimizer: torch.optim.Optimizer) -> Iterator[dict]:
        status = {"oom": False}
        local_oom = 0
        try:
            yield status
        except torch.cuda.OutOfMemoryError:
            local_oom = 1
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

        if dist.is_initialized():
            oom_tensor = torch.tensor([local_oom], device="cuda", dtype=torch.int32)
            dist.all_reduce(oom_tensor, op=dist.ReduceOp.MAX)
            global_oom = int(oom_tensor.item()) > 0
        else:
            global_oom = local_oom > 0

        if global_oom:
            status["oom"] = True
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()


class ResumableDistributedSampler(Sampler[int]):
    """
    Deterministic distributed sampler that tracks exact sample progress
    within an epoch so mid-epoch crashes never re-train on duplicate batches.
    """

    def __init__(
        self,
        dataset: Dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.num_replicas = num_replicas or (
            dist.get_world_size() if dist.is_initialized() else 1
        )
        self.rank = rank if rank is not None else (
            dist.get_rank() if dist.is_initialized() else 0
        )
        self.seed = seed
        self.epoch = 0
        self.samples_seen_in_epoch = 0

        total = len(self.dataset)
        self.num_samples = total // self.num_replicas
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self.samples_seen_in_epoch = 0

    def advance(self, batch_size: int) -> None:
        self.samples_seen_in_epoch += batch_size

    def state_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "samples_seen_in_epoch": self.samples_seen_in_epoch,
            "seed": self.seed,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.epoch = state["epoch"]
        self.samples_seen_in_epoch = state["samples_seen_in_epoch"]
        self.seed = state["seed"]

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.randperm(len(self.dataset), generator=g).tolist()
        indices = indices[: self.total_size]
        rank_indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(rank_indices[self.samples_seen_in_epoch :])

    def __len__(self) -> int:
        return max(0, self.num_samples - self.samples_seen_in_epoch)


class _AppState(Stateful):
    """Bridges model + optimizer to PyTorch's version-resilient DCP format."""

    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer):
        self.model = model
        self.optimizer = optimizer

    def state_dict(self) -> dict[str, Any]:
        model_sd, optim_sd = get_state_dict(self.model, self.optimizer)
        return {"model": model_sd, "optimizer": optim_sd}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optimizer"],
        )


class AtomicCheckpointManager:
    """
    Saves sharded FSDP/DDP weights using torch.distributed.checkpoint (DCP)
    when distributed is initialized, and automatically falls back to standard
    torch.save/torch.load on single-GPU or CPU setups.
    Uses atomic staging (.tmp -> COMMITTED -> os.replace) so crashes mid-save
    never corrupt the latest valid checkpoint.
    """

    def __init__(self, root_dir: str, keep_last_n: int = 3) -> None:
        self.root_dir = Path(root_dir)
        self.keep_last_n = keep_last_n
        self.root_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _capture_rng_state() -> dict[str, Any]:
        cuda_rng = None
        if torch.cuda.is_available():
            try:
                cuda_rng = torch.cuda.get_rng_state_all()
            except Exception:
                cuda_rng = torch.cuda.get_rng_state()
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": cuda_rng,
        }

    @staticmethod
    def _restore_rng_state(rng: dict[str, Any]) -> None:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch_cpu"])
        if torch.cuda.is_available() and rng.get("torch_cuda") is not None:
            cuda_rng = rng["torch_cuda"]
            if isinstance(cuda_rng, list):
                if len(cuda_rng) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(cuda_rng)
            else:
                torch.cuda.set_rng_state(cuda_rng)

    def save(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        sampler: ResumableDistributedSampler,
    ) -> Path:
        is_dist = dist.is_initialized()
        rank = dist.get_rank() if is_dist else 0
        final_dir = self.root_dir / f"step_{step:08d}"
        tmp_dir = self.root_dir / f"step_{step:08d}.tmp"

        if rank == 0:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
        if is_dist:
            dist.barrier()

        if is_dist:
            app_state = _AppState(model, optimizer)
            dcp.save(state_dict={"app": app_state}, checkpoint_id=str(tmp_dir / "dcp"))
            ckpt_format = "dcp"
        else:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                tmp_dir / "single_gpu.pt",
            )
            ckpt_format = "single_gpu"

        rng_dir = tmp_dir / "rng"
        rng_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self._capture_rng_state(), rng_dir / f"rank_{rank}.pt")

        if rank == 0:
            meta = {
                "step": step,
                "format": ckpt_format,
                "sampler": sampler.state_dict(),
            }
            with open(tmp_dir / "meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f)

        if is_dist:
            dist.barrier()

        if rank == 0:
            (tmp_dir / "COMMITTED").touch()
            if final_dir.exists():
                shutil.rmtree(final_dir)
            os.replace(tmp_dir, final_dir)
            self._prune_old_checkpoints()

        if is_dist:
            dist.barrier()
        return final_dir

    def load_latest(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        sampler: ResumableDistributedSampler,
    ) -> int:
        """Restores the newest COMMITTED checkpoint. Returns the resumed step."""
        is_dist = dist.is_initialized()
        rank = dist.get_rank() if is_dist else 0
        valid_ckpts = sorted(
            p
            for p in self.root_dir.glob("step_*")
            if not p.name.endswith(".tmp") and (p / "COMMITTED").exists()
        )
        if not valid_ckpts:
            return 0

        latest = valid_ckpts[-1]
        with open(latest / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        ckpt_format = meta.get("format", "dcp")
        if ckpt_format == "dcp" and is_dist:
            app_state = _AppState(model, optimizer)
            dcp.load(state_dict={"app": app_state}, checkpoint_id=str(latest / "dcp"))
        elif (latest / "single_gpu.pt").exists():
            state = torch.load(
                latest / "single_gpu.pt", map_location="cpu", weights_only=False
            )
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
        else:
            raise RuntimeError(
                f"Checkpoint at '{latest}' uses format '{ckpt_format}', which requires "
                "torch.distributed to be initialized."
            )

        rng_file = latest / "rng" / f"rank_{rank}.pt"
        if rng_file.exists():
            self._restore_rng_state(torch.load(rng_file, weights_only=False))

        sampler.load_state_dict(meta["sampler"])

        if is_dist:
            dist.barrier()
        return int(meta["step"])

    def _prune_old_checkpoints(self) -> None:
        valid_ckpts = sorted(
            p
            for p in self.root_dir.glob("step_*")
            if not p.name.endswith(".tmp") and (p / "COMMITTED").exists()
        )
        for old in valid_ckpts[: -self.keep_last_n]:
            shutil.rmtree(old, ignore_errors=True)
