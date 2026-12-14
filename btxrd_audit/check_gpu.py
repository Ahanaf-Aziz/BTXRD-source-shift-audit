"""Check that PyTorch can use the GPU, and save the software versions to out/environment.txt.

    python check_gpu.py
"""
import platform
import sys
import time

import config as C


def main():
    lines = [f"python {sys.version.split()[0]}", f"system {platform.system()} {platform.release()}"]
    try:
        import torch
        import torchvision
    except ImportError as e:
        raise SystemExit(f"PyTorch is not installed in this environment: {e}")
    lines += [f"torch {torch.__version__}", f"torchvision {torchvision.__version__}"]
    ok = torch.cuda.is_available()
    lines.append(f"cuda available {ok}")
    if ok:
        lines.append(f"gpu {torch.cuda.get_device_name(0)}")
        lines.append(f"gpu memory {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
        lines.append(f"cuda build {torch.version.cuda}")
    for extra in ("numpy", "pandas", "sklearn", "PIL", "matplotlib", "openpyxl"):
        try:
            mod = __import__(extra)
            lines.append(f"{extra} {getattr(mod, '__version__', 'ok')}")
        except ImportError:
            lines.append(f"{extra} MISSING  -> pip install -r requirements.txt")
    print("\n".join(lines))

    if not ok:
        print("\nPROBLEM: PyTorch cannot see the graphics card. You probably have the CPU-only build.\n"
              "Uninstall it (pip uninstall torch torchvision) and install the CUDA build from\n"
              "https://pytorch.org/get-started/locally/ (choose Pip and the newest CUDA option).")
        result = "FAILED: no CUDA"
    else:
        try:
            import torchvision.models as M
            net = M.resnet18(weights=None).cuda()
            opt = torch.optim.SGD(net.parameters(), lr=0.01)
            x = torch.randn(32, 3, C.IMG_SIZE, C.IMG_SIZE, device="cuda")
            t0 = time.time()
            for _ in range(10):
                opt.zero_grad()
                with torch.autocast("cuda"):
                    loss = net(x).logsumexp(1).mean()
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            used = torch.cuda.max_memory_allocated() / 1024 ** 3
            result = (f"OK: 10 training steps at batch 32, {C.IMG_SIZE}px took {time.time() - t0:.1f}s, "
                      f"peak GPU memory {used:.1f} GB")
            print("\n" + result)
        except Exception as e:  # an old PyTorch build fails here on a new card
            result = f"FAILED on the GPU test: {type(e).__name__}: {e}"
            print("\nPROBLEM:", result)
            print("If the message mentions an unsupported or incompatible GPU, your PyTorch build is too old\n"
                  "for this card. Install a build made for CUDA 12.8 or newer.")
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / "environment.txt").write_text("\n".join(lines + [result]) + "\n", encoding="utf-8")
    print(f"\nData folder  : {C.DATA}  ({'found' if C.DATA.exists() else 'NOT FOUND'})")
    print(f"Output folder: {C.OUT}")
    print(f"Saved {C.OUT / 'environment.txt'}")


if __name__ == "__main__":
    main()
