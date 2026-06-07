#!/usr/bin/env python3
import json
import subprocess
import sys

COMMAND = ["python", "-m", "pytest", "tests/aws/services/apigateway/test_apigateway_api.py", "tests/aws/services/cloudformation/resources/test_apigateway.py"]

proc = subprocess.run(COMMAND, capture_output=True, text=True)
payload = {
    "command": COMMAND,
    "exit_code": proc.returncode,
    "stdout": proc.stdout,
    "stderr": proc.stderr,
}
print(json.dumps(payload, ensure_ascii=False))
sys.exit(proc.returncode)
