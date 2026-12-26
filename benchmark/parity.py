"""Compare the same synthetic OE scenario across separate CPU and CUDA processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def scenario(device, folder, n, cells):
    import torch
    import virt_knock as vk
    from virt_knock.core import DEVICE
    from virt_overexpression import scTenifoldOECUDA
    if DEVICE.type != device:
        raise RuntimeError(f"Requested {device}, got {DEVICE}")
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
    data = pd.DataFrame(np.random.default_rng(123).poisson(100, (n, cells)),
                        index=[f"G{i}" for i in range(n)])
    config = dict(n_nets=2, n_samp_cells=cells, td_method="cp", td_max_iter=50,
                  q=.7, random_state=42)
    model = scTenifoldOECUDA(data, "G0", **config)
    t0 = time.perf_counter()
    result = model.run()
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    if result["Distance"].max() <= 0 or not np.isfinite(result.iloc[:, 1:]).all().all():
        raise RuntimeError("Expected a finite active perturbation")
    result = result.set_index("Gene").loc[data.index]
    np.savez(folder / device, wt=model.wt_tensor.values, oe=model.oe_tensor.values,
             distance=result.Distance, adj=result["adjusted_p-value"])
    print(json.dumps(dict(backend=vk.__version__, device=device, seconds=seconds,
                          peak_tensor_mib=torch.cuda.max_memory_allocated()/2**20
                          if device == "cuda" else None)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genes", type=int, default=64)
    parser.add_argument("--cells", type=int, default=80)
    parser.add_argument("--worker", choices=["cpu", "cuda"])
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    if args.worker:
        scenario(args.worker, args.folder, args.genes, args.cells)
        return
    with TemporaryDirectory() as tmp:
        for device in ("cpu", "cuda"):
            subprocess.run([sys.executable, __file__, "--worker", device, "--folder", tmp,
                            "--genes", str(args.genes), "--cells", str(args.cells)],
                           env=dict(os.environ, VIRT_KNOCK_DEVICE=device), check=True)
        with np.load(Path(tmp)/"cpu.npz") as cpu, np.load(Path(tmp)/"cuda.npz") as gpu:
            errors = {name: float(np.max(abs(cpu[name] - gpu[name]))) for name in cpu.files}
            print(json.dumps(dict(max_abs_error=errors,
                                  spearman=float(spearmanr(cpu["distance"], gpu["distance"])[0]),
                                  fdr_disagreements=int(np.sum((cpu["adj"] < .05) != (gpu["adj"] < .05))))))
            for name in cpu.files:
                np.testing.assert_allclose(cpu[name], gpu[name], rtol=1e-4, atol=1e-7)


if __name__ == "__main__":
    main()
