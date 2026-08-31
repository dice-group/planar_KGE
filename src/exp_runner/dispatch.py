"""Runs a list of training commands with bounded concurrency.

The reproduction scripts enumerate thousands of independent single-run
`main.py train` invocations. Nothing about a run depends on any other, so
they parallelize freely -- but they share one GPU, and launching all of
them at once exhausts it. This module is the throttle: it reads the jobs a
script queued, keeps at most `jobs` of them alive at a time, gives each its
own log file, and reports which ones failed.

Job file format: one job per line, `label<TAB>shell command`. A line with
no tab is its own label. Blank lines and `#` comments are skipped.
"""

import os
import shutil
import subprocess
import sys
import time


def read_jobs(path: str) -> list[tuple[str, str]]:
    """(label, command) pairs from a job file, or from stdin for '-'."""
    lines = (sys.stdin if path == "-" else open(path)).read().splitlines()
    jobs = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        label, _, command = line.partition("\t")
        jobs.append((label, command or label))
    return jobs


def _gpu_note() -> str:
    """Free GPU memory, so a run that later dies on an allocation says so
    in its own log next to what was free when it started."""
    try:
        import torch

        if not torch.cuda.is_available():
            return "no GPU visible -- jobs will train on CPU"
        free, total = torch.cuda.mem_get_info(0)
        return (f"GPU {torch.cuda.get_device_name(0)}, "
                f"{free / 2**30:.1f} of {total / 2**30:.1f} GiB free")
    except Exception as exc:                       # torch missing or CUDA broken
        return f"GPU state unknown ({exc})"


def run_jobs(jobs: list[tuple[str, str]], concurrency: int = 1,
             log_dir: str | None = None, keep_going: bool = True) -> int:
    """Run `jobs` at most `concurrency` at a time. Returns the failure count.

    Each job's output goes to `log_dir/<n>_<label>.log` so parallel jobs do
    not interleave; progress is one line per start and per finish.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    if not jobs:
        print("queue: nothing to do")
        return 0

    if log_dir:
        shutil.rmtree(log_dir, ignore_errors=True)
        os.makedirs(log_dir, exist_ok=True)

    total = len(jobs)
    width = len(str(total))
    print(f"queue: {total} jobs, {concurrency} at a time; {_gpu_note()}"
          + (f"; logs -> {log_dir}" if log_dir else ""), flush=True)

    pending = list(enumerate(jobs, 1))
    running: dict[int, tuple] = {}
    failed: list[tuple[str, int, str | None]] = []
    started = time.time()

    def launch(n, label, command):
        path = None
        if log_dir:
            safe = "".join(c if c.isalnum() or c in "-._" else "_" for c in label)[:80]
            path = os.path.join(log_dir, f"{n:0{width}d}_{safe}.log")
        out = open(path, "w") if path else None
        if out:
            out.write(f"$ {command}\n\n")
            out.flush()
        proc = subprocess.Popen(command, shell=True,
                                stdout=out or None,
                                stderr=subprocess.STDOUT if out else None)
        running[n] = (proc, label, out, path, time.time())
        print(f"[{n:{width}d}/{total}] start {label}", flush=True)

    while pending or running:
        while pending and len(running) < concurrency:
            n, (label, command) = pending.pop(0)
            launch(n, label, command)

        time.sleep(0.5)
        for n in [n for n, (p, *_) in running.items() if p.poll() is not None]:
            proc, label, out, path, t0 = running.pop(n)
            if out:
                out.close()
            secs = time.time() - t0
            if proc.returncode == 0:
                print(f"[{n:{width}d}/{total}] ok    {label} ({secs:.0f}s)", flush=True)
            else:
                failed.append((label, proc.returncode, path))
                print(f"[{n:{width}d}/{total}] FAIL  {label} "
                      f"(exit {proc.returncode}, {secs:.0f}s)"
                      + (f" -- {path}" if path else ""), flush=True)
                if not keep_going:
                    for p, *_ in running.values():
                        p.terminate()
                    pending.clear()

    elapsed = time.time() - started
    print(f"\nqueue: {total - len(failed)}/{total} ok in {elapsed / 60:.1f} min",
          flush=True)
    for label, code, path in failed:
        print(f"  FAILED {label} (exit {code})" + (f" -- {path}" if path else ""))
    return len(failed)
