#!/usr/bin/env python3
"""Single entry point for network phase transition research.
All parameters in config.yaml. Change config and run.

  python run.py verify [--quick|--fast]  Sweep; --quick/--fast = lighter; each run saves to runs/{mode}_{timestamp}/
  python run.py plot [--out DIR]   Generate PT figures
  python run.py clusters [--from-verify]  Cluster viz; --from-verify uses λ₂,c from χ peak
  python run.py test               Run quick verify + plot + clusters
"""
import sys
import os
from pathlib import Path

# Unbuffered output so progress is visible when run in background
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
elif os.environ.get("PYTHONUNBUFFERED") != "1":
    sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1].lower()
    args = sys.argv[2:]

    if cmd == "verify":
        from verify import main as verify_main
        verify_main(quick="--quick" in args, fast="--fast" in args)
    elif cmd == "plot":
        from plot_pt import main as plot_main
        dpi, out = 600, None
        for a in args:
            if a.startswith("--dpi="):
                dpi = int(a.split("=")[1])
            elif a.startswith("--out="):
                out = Path(a.split("=")[1])
        plot_main(dpi=dpi, output_dir=out)
    elif cmd == "clusters":
        from plot_clusters import main as clusters_main
        out = None
        from_verify = "--from-verify" in args
        for a in args:
            if a.startswith("--out="):
                out = Path(a.split("=")[1])
                break
        clusters_main(output_dir=out, from_verify=from_verify)
    elif cmd == "test":
        from verify import main as verify_main
        from plot_pt import main as plot_main
        from plot_clusters import main as clusters_main
        print("=== verify --quick ===")
        verify_main(quick=True)
        print("\n=== plot ===")
        plot_main(dpi=600)
        print("\n=== clusters ===")
        clusters_main()
        print("\n=== Done ===")
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
