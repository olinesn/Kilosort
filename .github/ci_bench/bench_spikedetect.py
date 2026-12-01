"""Temporary CI benchmark (to be removed before the PR is merged).

Times Kilosort's universal-template spike detection, the step that takes most
of the full-pipeline test, under several memory and thread settings on ONE
runner, so runner-to-runner speed differences don't enter the comparison.

Each setting runs in its own process (an allocator or thread setting must be in
the environment before torch loads). The process starts `run_kilosort` on the
test data and stops it after a few batches of spike detection. The "Error in
spikedetect.run" message each child logs is that deliberate stop.

Usage: python bench_spikedetect.py VARIANT [VARIANT ...]
"""
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

N_CALLS = 3  # template_match calls (= batches) timed per setting
BIN_URL = 'https://osf.io/download/67effd64f74150d8738b7f34/'  # as tests/conftest.py
JEMALLOC = '/usr/lib/x86_64-linux-gnu/libjemalloc.so.2'

VARIANTS = {
    'base': {},
    'thp': {'THP_MEM_ALLOC_ENABLE': '1'},
    'jemalloc': {'LD_PRELOAD': JEMALLOC},
    'glibc-heap': {'MALLOC_MMAP_MAX_': '0', 'MALLOC_TRIM_THRESHOLD_': '17179869184'},
    # OMP_NUM_THREADS=4 left torch at 2 threads (run 46632559166), so set them
    # the way Kilosort does: run_kilosort(torch_thread_lim=...).
    't4': {'BENCH_TORCH_THREADS': '4'},
    'thp-t4': {'THP_MEM_ALLOC_ENABLE': '1', 'BENCH_TORCH_THREADS': '4'},
}


def read_text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return 'n/a'


def system_info():
    import torch
    info = {
        'platform': platform.platform(),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'cpu_count': os.cpu_count(),
        'torch_threads_default': torch.get_num_threads(),
        'executable': sys.executable,
        'env_var_count': len(os.environ),
        'env_var_names': sorted(os.environ),
        'thread_env': {k: v for k, v in os.environ.items()
                       if k.startswith(('OMP', 'MKL', 'KMP', 'NUMBER_OF_PROC', 'PROCESSOR_'))},
        'parallel_info': torch.__config__.parallel_info().splitlines()[:10],
    }
    import numpy, scipy
    info['numpy'], info['scipy'] = numpy.__version__, scipy.__version__
    if sys.platform.startswith('linux'):
        models = [l.split(':', 1)[1].strip() for l in
                  read_text('/proc/cpuinfo').splitlines() if l.startswith('model name')]
        info['cpu'] = models[0] if models else 'n/a'
        info['thp_enabled'] = read_text('/sys/kernel/mm/transparent_hugepage/enabled')
        info['thp_defrag'] = read_text('/sys/kernel/mm/transparent_hugepage/defrag')
        info['glibc'] = platform.libc_ver()[1]
    else:
        info['cpu'] = platform.processor()
    return info


def download_data():
    from kilosort.utils import DOWNLOADS_DIR, download_probes
    data_dir = DOWNLOADS_DIR / '.test_data'
    data_dir.mkdir(parents=True, exist_ok=True)
    bin_path = data_dir / 'ZFM-02370_mini.imec0.ap.short.bin'
    if not bin_path.is_file():
        t = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
            zip_path = Path(tmp) / 'data.zip'
            with urlopen(BIN_URL) as r, open(zip_path, 'wb') as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(data_dir)
        print(f'Downloaded test data in {time.perf_counter() - t:.1f} s', flush=True)
    download_probes()
    return bin_path


class StopBench(BaseException):
    """Raised inside spike detection once enough batches are timed."""


def child(name, out_path):
    import torch
    from kilosort import run_kilosort, spikedetect
    from kilosort.utils import DOWNLOADS_DIR

    bin_path = DOWNLOADS_DIR / '.test_data' / 'ZFM-02370_mini.imec0.ap.short.bin'
    starts, ends, faults = [], [], []
    orig = spikedetect.template_match

    def minflt():
        if sys.platform.startswith('linux'):
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        return float('nan')

    def timed(*args, **kwargs):
        starts.append(time.perf_counter())
        f0 = minflt()
        out = orig(*args, **kwargs)
        ends.append(time.perf_counter())
        faults.append(minflt() - f0)
        if len(ends) >= N_CALLS:
            raise StopBench
        return out

    spikedetect.template_match = timed
    print(f'\n=== {name}: torch threads {torch.get_num_threads()} ===', flush=True)
    try:
        lim = os.environ.get('BENCH_TORCH_THREADS')
        run_kilosort(settings={'n_chan_bin': 385}, filename=bin_path,
                     device=torch.device('cpu'), probe_name='NeuroPix1_default.mat',
                     torch_thread_lim=int(lim) if lim else None)
    except StopBench:
        pass
    result = {
        'variant': name,
        'torch_threads': torch.get_num_threads(),
        'template_match_s': [round(e - s, 2) for s, e in zip(starts, ends)],
        'batch_interval_s': [round(b - a, 2) for a, b in zip(starts, starts[1:])],
        'minor_faults': faults,
    }
    Path(out_path).write_text(json.dumps(result))


def main(names):
    import statistics
    bin_path = download_data()
    print(json.dumps(system_info(), indent=1), flush=True)
    rows = []
    for name in names:
        env = {**os.environ, **VARIANTS[name.split(':')[0]]}
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
            out = f.name
        t = time.perf_counter()
        proc = subprocess.run([sys.executable, __file__, '--child', name, out], env=env)
        wall = time.perf_counter() - t
        if proc.returncode != 0:
            rows.append(f'| {name} | failed (exit {proc.returncode}) | | | | {wall:.0f} |')
            continue
        r = json.loads(Path(out).read_text())
        # First call warms up; report the later ones.
        tm = statistics.median(r['template_match_s'][1:])
        bi = statistics.median(r['batch_interval_s'][1:] or r['batch_interval_s'])
        mf = r['minor_faults'][1:]
        mf = f'{statistics.median(mf) / 1e3:,.0f} k' if mf and mf[0] == mf[0] else 'n/a'
        rows.append(f"| {name} | {r['torch_threads']} | {tm:.1f} | {bi:.1f} | {mf} | {wall:.0f} |")
        print(json.dumps(r), flush=True)
    table = '\n'.join([
        f"### Spike detection on {platform.system()}, {os.environ.get('BENCH_LABEL', '')}",
        '',
        '| Setting | torch threads | template_match s/batch | batch interval s | page faults per batch | process s |',
        '|---|---|---|---|---|---|',
        *rows,
    ])
    print('\n' + table, flush=True)
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a') as f:
            f.write(table + '\n\n```\n' + json.dumps(system_info(), indent=1) + '\n```\n')


if __name__ == '__main__':
    if sys.argv[1] == '--child':
        child(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1:])
