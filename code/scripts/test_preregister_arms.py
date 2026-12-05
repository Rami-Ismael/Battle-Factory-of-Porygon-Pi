"""Unit tests for the pre-registration arm parameters."""

import subprocess
import sys
from pathlib import Path

def test_preregister_script():
    script_path = Path(__file__).parent / "preregister_arms.py"
    assert script_path.exists()
    res = subprocess.run([sys.executable, str(script_path), "--verify"], capture_output=True, text=True)
    assert res.returncode == 0
    assert "PREREGISTRATION_VERIFY_PASS" in res.stdout