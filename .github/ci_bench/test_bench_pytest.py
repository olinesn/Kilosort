"""Temporary: the benchmark's spike detection timing, run inside pytest."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bench_spikedetect import child, system_info  # noqa: E402


def test_spike_detection_speed(tmp_path):
    out = tmp_path / 'result.json'
    child(os.environ.get('BENCH_LABEL', 'pytest'), out)
    print('\nBENCH_RESULT ' + out.read_text())
    info = system_info()
    info.pop('env_var_names')
    print('BENCH_INFO ' + json.dumps(info))
