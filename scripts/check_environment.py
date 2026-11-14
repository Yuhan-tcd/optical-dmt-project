"""Verify the pinned environment and noninteractive plotting. (环境与绘图检查)

Run from the repository root with the project Python interpreter.
Outputs go to .local/environment-check/; they are setup artifacts, not results.
"""

import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys


def main():
    """Check package versions, save a PNG, and record environment metadata.

    Inputs: no arguments; reads requirements-lock.txt beside the project README.
    Outputs: environment.json and plot_check.png in a local ignored directory.
    No allocation algorithm is tested here. (版本、绘图、记录；不是算法实验)
    """
    root = Path(__file__).resolve().parents[1]
    output = root / ".local" / "environment-check"
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12 and install requirements-lock.txt.")

    # Read exact pins and compare installed distribution versions. (核对锁定版本)
    versions = {}
    for line in (root / "requirements-lock.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==", 1)
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            # Explain the next step without an internal traceback. (缺依赖、安装提示)
            raise SystemExit(
                f"Missing dependency: {name}.\n"
                "Activate the project environment, then run:\n"
                "  python -m pip install -r requirements-lock.txt"
            ) from None
        if actual != expected:
            raise SystemExit(
                f"{name}: found {actual}; expected {expected}.\n"
                "Run: python -m pip install -r requirements-lock.txt"
            )
        versions[name] = actual

    # Create setup outputs only after the version checks pass. (通过检查后创建目录)
    output.mkdir(parents=True, exist_ok=True)

    # Keep the font cache writable without changing global user settings. (本地缓存)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))
    import numpy as np
    import matplotlib

    # Agg renders directly to a file and does not open a GUI window. (无窗口绘图)
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    # Use simple artificial points solely to verify the NumPy-to-PNG pipeline.
    # np.arange creates four x positions; x**2 squares each value. (数组、逐项平方)
    x = np.arange(4, dtype=float)
    figure = Figure(figsize=(5, 3), layout="constrained")
    axis = figure.subplots()
    axis.plot(x, x**2, marker="o")
    axis.set(xlabel="Test x", ylabel="Test x squared",
             title="Environment check (not experimental data)")
    figure.savefig(output / "plot_check.png", dpi=120)

    record = {
        "purpose": "Environment verification; no algorithm benchmark",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": versions,
        "matplotlib_backend": matplotlib.get_backend(),
        "plot": "plot_check.png",
    }
    (output / "environment.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Python {record['python']}; {record['machine']}")
    print(f"NumPy {np.__version__}; Matplotlib {matplotlib.__version__}")
    print(f"All {len(versions)} locked distributions match; PNG saved with Agg.")
    print("Setup artifacts: .local/environment-check/")


if __name__ == "__main__":
    main()
