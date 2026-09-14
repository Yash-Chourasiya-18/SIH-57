"""MarineEye AI4Shipwrecks — Final Dataset Generation Gatekeeper Forwarder

Forwards to dataset/raw/AI4Shipwrecks/check_final_dataset_gate.py
"""

from __future__ import annotations

from pathlib import Path
import sys

TARGET_SCRIPT = (
    Path(__file__).resolve().parent.parent.parent
    / "dataset"
    / "raw"
    / "AI4Shipwrecks"
    / "check_final_dataset_gate.py"
)

if __name__ == "__main__":
    if not TARGET_SCRIPT.exists():
        print(f"Error: Target gate script not found at {TARGET_SCRIPT}", file=sys.stderr)
        sys.exit(1)
    import subprocess
    cmd = [sys.executable, str(TARGET_SCRIPT)] + sys.argv[1:]
    result = subprocess.run(cmd)
    sys.exit(result.returncode)
