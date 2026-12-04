"""Temporary CI benchmark (to be removed before the PR is merged).

Compares Kilosort's universal-template spike detection on the CPU as on main
(`spikedetect_main.py`, which the workflow copies from main) with this branch,
on ONE runner, so runner-to-runner speed differences don't enter the comparison.

Each setting runs in its own process (an allocator setting must be in the
environment before torch loads). The process starts `run_kilosort` on the test
data and stops it after a few batches of spike detection. The "Error in
spikedetect.run" message each child logs is that deliberate stop.

`check` runs main's and this branch's `template_match` on the same batches and
compares their outputs bit for bit.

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

HERE = Path(__file__).resolve().parent
N_CALLS = 4        # template_match calls (= batches) timed per setting
N_CHECK_CALLS = 4  # batches compared by `check`
BIN_URL = 'https://osf.io/download/67effd64f74150d8738b7f34/'  # as tests/conftest.py

# name: (environment, implementation)
VARIANTS = {
    'main': ({}, 'main'),
    'new': ({}, 'new'),
    'main-thp': ({'THP_MEM_ALLOC_ENABLE': '1'}, 'main'),
    'new-thp': ({'THP_MEM_ALLOC_ENABLE': '1'}, 'new'),
    'new-gather': ({}, 'new-gather'),
    'check': ({}, 'check'),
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
        'mkl': torch.backends.mkl.is_available(),
        'cpu_count': os.cpu_count(),
        'torch_threads_default': torch.get_num_threads(),
    }
    if sys.platform.startswith('linux'):
        models = [l.split(':', 1)[1].strip() for l in
                  read_text('/proc/cpuinfo').splitlines() if l.startswith('model name')]
        if not models:  # Arm: /proc/cpuinfo has no model name
            try:
                out = subprocess.run(['lscpu'], capture_output=True, text=True,
                                     timeout=60).stdout
                models = [l.split(':', 1)[1].strip() for l in out.splitlines()
                          if l.startswith(('Model name', 'Vendor ID'))]
            except Exception:
                pass
        info['cpu'] = ' / '.join(models[:2]) if models else 'n/a'
        info['machine'] = platform.machine()
        cfg = torch.__config__.show()
        info['blas'] = ', '.join(l.strip() for l in cfg.splitlines()
                                 if 'BLAS_INFO' in l or 'LAPACK_INFO' in l) or 'n/a'
        info['thp_enabled'] = read_text('/sys/kernel/mm/transparent_hugepage/enabled')
        info['glibc'] = platform.libc_ver()[1]
    elif sys.platform == 'win32':
        try:
            out = subprocess.run(
                ['powershell', '-NoProfile', '-Command',
                 '(Get-CimInstance Win32_Processor).Name'],
                capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception:
            out = ''
        info['cpu'] = out or platform.processor()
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
    """Raised inside spike detection once enough batches are done."""


def page_faults():
    """Minor (soft) page faults of this process so far."""
    if sys.platform.startswith('linux'):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    if sys.platform == 'win32':
        import psutil
        return psutil.Process().memory_info().num_page_faults
    return float('nan')


def reset_peak():
    """Linux: restart the peak-RSS count (VmHWM)."""
    if sys.platform.startswith('linux'):
        Path('/proc/self/clear_refs').write_text('5')


def peak_mb():
    if sys.platform.startswith('linux'):
        for line in read_text('/proc/self/status').splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1]) / 1024
    if sys.platform == 'win32':
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    return float('nan')


def gather_max_over_nearest():
    """`_max_over_nearest` as one gather into a reused buffer and one max."""
    import torch
    mem = {}

    def f(Aa, iC2, out, scratch):
        n = iC2.numel() * Aa.shape[1]
        if mem.get('buf') is None or mem['buf'].numel() < n:
            mem['buf'] = torch.empty(n, dtype=Aa.dtype)
        buf = mem['buf'][:n].view(iC2.shape[0], *Aa.shape)
        torch.index_select(Aa, 0, iC2.reshape(-1), out=buf.view(-1, Aa.shape[1]))
        torch.amax(buf, 0, out=out)
    return f


def child(name, out_path):
    import torch
    from kilosort import run_kilosort, spikedetect
    from kilosort.utils import DOWNLOADS_DIR
    sys.path.insert(0, str(HERE))
    import spikedetect_main

    impl = VARIANTS[name.split(':')[0]][1]
    bin_path = DOWNLOADS_DIR / '.test_data' / 'ZFM-02370_mini.imec0.ap.short.bin'
    starts, ends, faults, peaks, checks = [], [], [], [], []
    branch_tm = spikedetect.template_match
    gather = gather_max_over_nearest()

    def with_gather(*args, **kwargs):
        orig = spikedetect._max_over_nearest
        spikedetect._max_over_nearest = gather
        try:
            return branch_tm(*args, **kwargs)
        finally:
            spikedetect._max_over_nearest = orig

    run_impl = {'main': spikedetect_main.template_match, 'new': branch_tm,
                'new-gather': with_gather}.get(impl)
    n_calls = N_CHECK_CALLS if impl == 'check' else N_CALLS

    def timed(*args, **kwargs):
        if impl == 'check':
            ref = spikedetect_main.template_match(*args, **kwargs)
            row = {'n_spikes': len(ref[0])}
            for label, f in [('new', branch_tm), ('new-gather', with_gather)]:
                out = f(*args, **kwargs)
                row[label] = {
                    k: bool(a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b))
                    for k, a, b in zip(['xy', 'imax', 'amp', 'adist'], ref, out)}
            checks.append(row)
            print(json.dumps(row), flush=True)
            out = ref
        else:
            reset_peak()
            starts.append(time.perf_counter())
            f0 = page_faults()
            out = run_impl(*args, **kwargs)
            ends.append(time.perf_counter())
            faults.append(page_faults() - f0)
            peaks.append(peak_mb())
        if max(len(ends), len(checks)) >= n_calls:
            raise StopBench
        return out

    spikedetect.template_match = timed
    print(f'\n=== {name}: torch threads {torch.get_num_threads()} ===', flush=True)
    try:
        run_kilosort(settings={'n_chan_bin': 385}, filename=bin_path,
                     device=torch.device('cpu'), probe_name='NeuroPix1_default.mat')
    except StopBench:
        pass
    result = {
        'variant': name,
        'torch_threads': torch.get_num_threads(),
        'template_match_s': [round(e - s, 2) for s, e in zip(starts, ends)],
        'minor_faults': faults,
        'peak_mb': [round(p) for p in peaks],
        'process_peak_mb': round(peak_mb()),
        'checks': checks,
    }
    Path(out_path).write_text(json.dumps(result))


def main(names):
    import statistics
    bin_path = download_data()
    info = system_info()
    print(json.dumps(info, indent=1), flush=True)
    rows, check_rows = [], []
    failed = False
    for name in names:
        env = {**os.environ, **VARIANTS[name.split(':')[0]][0]}
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
            out = f.name
        t = time.perf_counter()
        proc = subprocess.run([sys.executable, __file__, '--child', name, out], env=env)
        wall = time.perf_counter() - t
        if proc.returncode != 0:
            rows.append(f'| {name} | failed (exit {proc.returncode}) | | | | {wall:.0f} |')
            failed = True
            continue
        r = json.loads(Path(out).read_text())
        print(json.dumps(r), flush=True)
        if r['checks']:
            for i, c in enumerate(r['checks']):
                cells = [', '.join(k for k, v in c[label].items() if not v) or 'identical'
                         for label in ('new', 'new-gather')]
                check_rows.append(f"| {i} | {c['n_spikes']:,} | {cells[0]} | {cells[1]} |")
                failed |= cells[0] != 'identical'
            continue
        # The first call warms up; report the later ones.
        tm = statistics.median(r['template_match_s'][1:])
        mf = statistics.median(r['minor_faults'][1:])
        pk = statistics.median(r['peak_mb'][1:]) if sys.platform.startswith('linux') \
            else r['process_peak_mb']
        rows.append(f"| {name} | {r['torch_threads']} | {tm:.1f} | {mf / 1e6:.2f} M | "
                    f"{pk:,.0f} | {wall:.0f} |")
    peak_note = ('peak RSS during the call' if sys.platform.startswith('linux')
                 else 'peak working set of the whole process')
    parts = [f'### Spike detection on {platform.system()} (Python {platform.python_version()}, '
             f'torch {info["torch"]}): {info["cpu"]}', '']
    if rows:
        parts += ['| Setting | torch threads | template_match s/batch | page faults per batch '
                  f'| MB ({peak_note}) | process s |', '|---|---|---|---|---|---|', *rows, '']
    if check_rows:
        parts += ['Outputs that differ from main (xy, imax, amp, adist) per batch:', '',
                  '| batch | spikes | this branch | branch with one gather for the max |',
                  '|---|---|---|---|', *check_rows, '']
    table = '\n'.join(parts)
    print('\n' + table, flush=True)
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a') as f:
            f.write(table + '\n```\n' + json.dumps(info, indent=1) + '\n```\n\n')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    if sys.argv[1] == '--child':
        child(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1:])
