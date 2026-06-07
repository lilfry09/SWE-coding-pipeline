#!/usr/bin/env python3
import json
import subprocess
import sys

COMMAND = ["python", "-m", "pytest", "tests/aws/services/stepfunctions/v2/test_state/test_test_state_scenarios.py"]

proc = subprocess.run(COMMAND, capture_output=True, text=True)
payload = {
    "command": COMMAND,
    "exit_code": proc.returncode,
    "stdout": proc.stdout,
    "stderr": proc.stderr,
}
print(json.dumps(payload, ensure_ascii=False))
sys.exit(proc.returncode)
