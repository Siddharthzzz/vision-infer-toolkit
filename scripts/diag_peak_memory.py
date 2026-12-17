"""Diagnostic: peak device memory while a model's configs run round-robin, as latency.run
does during trials. Used to choose a process layout that stays under the 8 GB rule.

python scripts/diag_peak_memory.py --model segformer_b0 --batches 1,8,16
Appends one row to results/m2_diag_peak_memory.csv.
"""

from __future__ import annotations

import argparse
import itertools
import threading
import time

import pynvml as n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batches", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()

    n.nvmlInit()  # before torch creates a CUDA context, so the baseline is clean
    h = n.nvmlDeviceGetHandleByIndex(0)

    def used() -> float:
        return n.nvmlDeviceGetMemoryInfo(h).used / 2**20

    base = used()
    total = n.nvmlDeviceGetMemoryInfo(h).total / 2**20
    peak = [base]
    stop = threading.Event()

    def poll() -> None:
        while not stop.wait(0.02):
            peak.append(used())

    threading.Thread(target=poll, daemon=True).start()

    import torch

    from infer_toolkit.backends import BACKENDS, make_runner, warm_compile
    from infer_toolkit.benchmark.latency import load_inputs, make_fn
    from infer_toolkit.models import get_adapter
    from infer_toolkit.runinfo import RESULTS, append_rows, new_run

    batches = [int(b) for b in a.batches.split(",")]
    ad = get_adapter(a.model)
    model = ad.build("cuda")
    images = load_inputs(ad)
    fns = []
    for backend, batch in itertools.product(BACKENDS, batches):
        runner, info = make_runner(model, backend)
        fn = make_fn(runner, images, batch)
        warm_compile(lambda _x, f=fn: f(), None, info)
        fns.append(fn)
    torch.cuda.synchronize()
    build_peak = max(peak)
    for _ in range(a.rounds):
        for fn in fns:
            for _ in range(a.iters):
                fn()
            torch.cuda.synchronize()
    stop.set()
    time.sleep(0.05)
    row = {
        **new_run(),
        "model": a.model,
        "batches": a.batches,
        "backends": ",".join(BACKENDS),
        "rounds": a.rounds,
        "iters": a.iters,
        "baseline_used_mib": round(base, 1),
        "build_peak_used_mib": round(build_peak, 1),
        "trial_peak_used_mib": round(max(peak), 1),
        "device_total_mib": round(total, 1),
        "torch_reserved_end_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
    }
    append_rows(RESULTS / "m2_diag_peak_memory.csv", [row])
    print({k: row[k] for k in ["model", "batches", "build_peak_used_mib", "trial_peak_used_mib"]})


if __name__ == "__main__":
    main()
