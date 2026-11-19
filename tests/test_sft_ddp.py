from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS torchrun TCPStore unavailable here; run on Linux")
def test_two_rank_equivalence():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                             "--nproc_per_node=2", "tests/sft_ddp_worker.py"],
                            cwd=root, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("train+uneven_eval PASS") == 3
    assert "global finite validation PASS" in result.stdout
