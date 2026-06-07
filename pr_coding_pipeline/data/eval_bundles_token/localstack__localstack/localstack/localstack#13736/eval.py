#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys

COMMAND = ["python", "-m", "pytest", "tests/aws/services/apigateway/test_apigateway_api.py", "tests/aws/services/cloudformation/resources/test_apigateway.py"]

cwd = Path.cwd()
pythonpath_parts = [str(cwd)]
for name in ("src", "lib", "localstack-core"):
    candidate = cwd / name
    if candidate.exists():
        pythonpath_parts.append(str(candidate))
env = os.environ.copy()
existing_pythonpath = env.get("PYTHONPATH", "")
if existing_pythonpath:
    pythonpath_parts.append(existing_pythonpath)
env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

proc = subprocess.run(COMMAND, capture_output=True, text=True, env=env)
payload = {
    "command": COMMAND,
    "pythonpath": env["PYTHONPATH"],
    "exit_code": proc.returncode,
    "stdout": proc.stdout,
    "stderr": proc.stderr,
}
print(json.dumps(payload, ensure_ascii=False))
sys.exit(proc.returncode)
