"""The `torch_compile` setting: compiled spike detection must find the same
spikes as the default code. The GPU tests need `--gpu` and Triton."""
import numpy as np
import pytest
import torch

from kilosort import compiled, run_kilosort, DEFAULT_SETTINGS
from kilosort.spikedetect import template_match
from kilosort.template_matching import run_matching, prepare_matching


def test_off_by_default():
    assert DEFAULT_SETTINGS['torch_compile'] is False
    gpu = torch.device('cuda')
    assert not compiled.use_compile({'settings': DEFAULT_SETTINGS}, gpu)
    assert not compiled.use_compile({'settings': {}}, gpu)
    assert not compiled.use_compile({}, gpu)
    # Never used on the CPU, even when asked for.
    on = {'settings': {**DEFAULT_SETTINGS, 'torch_compile': True}}
    assert not compiled.use_compile(on, torch.device('cpu'))
    assert compiled.use_compile(on, gpu)


def test_failed_compile_runs_default_code(monkeypatch):
    def plus_one(x):
        return x + 1

    # torch.compile itself fails.
    def no_compile(fn, **kwargs):
        raise RuntimeError('no compiler')
    monkeypatch.setattr(compiled.torch, 'compile', no_compile)
    f = compiled.get_compiled('test: compile fails', plus_one, plus_one)
    assert f.failed
    assert f(1) == 2

    # Compiling fails at the first call, as when Triton is missing.
    def fails_when_called(fn, **kwargs):
        def call(*args):
            raise RuntimeError('backend compiler failed')
        return call
    monkeypatch.setattr(compiled.torch, 'compile', fails_when_called)
    f = compiled.get_compiled('test: first call fails', plus_one, plus_one)
    assert not f.failed
    assert f(1) == 2
    assert f.failed
    assert f(2) == 3
    assert f.calls == 0


@pytest.fixture()
def compile_device(torch_device, monkeypatch):
    if torch_device.type != 'cuda':
        pytest.skip('torch_compile is only used on a GPU (run with --gpu).')
    pytest.importorskip('triton')
    # Each test starts with no compiled functions, so `compiled_ran` and the
    # compile counts only see what that test ran.
    monkeypatch.setattr(compiled, '_compiled', {})
    torch._dynamo.reset()
    return torch_device


def compiled_ran(name):
    """True if the compiled version of `name` ran in this test and never fell
    back to the default code."""
    wrappers = [w for (n, _), w in compiled._compiled.items() if n == name]
    return (any(w.calls > 0 for w in wrappers)
            and not any(w.failed for w in wrappers))


def shared_fraction(a, b):
    """Fraction of the rows of `a` that are also rows of `b`."""
    b = set(map(tuple, b.tolist()))
    return np.mean([tuple(r) in b for r in a.tolist()]) if len(a) else 1.0


def with_compile(ops, on):
    return {**ops, 'settings': {**ops['settings'], 'torch_compile': on}}


def test_template_match(bfile, saved_ops, compile_device):
    ops = saved_ops
    for ibatch in range(3):
        X = bfile.padded_batch_to_torch(ibatch)
        found = []
        for on in (False, True):
            xy, imax, amp, adist = template_match(
                X, with_compile(ops, on), ops['iC'], ops['iC2'], ops['weigh'],
                device=compile_device
                )
            spikes = torch.cat([xy, imax.unsqueeze(1)], 1).cpu().numpy()
            found.append((spikes, amp.cpu().numpy()))
        (s0, a0), (s1, a1) = found
        assert len(s0) > 1000
        # Same spikes (position, time and template), up to rare differences
        # at the threshold from float rounding.
        assert shared_fraction(s0, s1) >= 0.999
        assert shared_fraction(s1, s0) >= 0.999
        if len(s0) == len(s1) and (s0 == s1).all():
            np.testing.assert_allclose(a1, a0, rtol=1e-4, atol=1e-4)
    assert compiled_ran('universal template matching')


def learned_templates(ops, results_directory, device):
    templates = np.load(results_directory / 'templates.npy')
    # Saved templates are (units, time, channels); run_matching takes them in
    # PC space, (units, PCs, channels).
    U = torch.einsum('utc, pt -> upc', torch.from_numpy(templates).to(device),
                     ops['wPCA'])
    return U, prepare_matching(ops, U)


def test_run_matching(bfile, saved_ops, results_directory, compile_device):
    ops = {**saved_ops, 'max_peels': DEFAULT_SETTINGS['max_peels']}
    U, ctc = learned_templates(ops, results_directory, compile_device)
    for ibatch in range(3):
        X = bfile.padded_batch_to_torch(ibatch)
        found = []
        for on in (False, True):
            st, amps, th_amps, Xres = run_matching(
                with_compile(ops, on), X, U, ctc, device=compile_device
                )
            found.append((st.cpu().numpy(), amps.cpu().numpy(), Xres))
        (s0, a0, X0), (s1, a1, X1) = found
        assert len(s0) > 100
        assert shared_fraction(s0, s1) >= 0.999
        assert shared_fraction(s1, s0) >= 0.999
        if len(s0) == len(s1) and (s0 == s1).all():
            np.testing.assert_allclose(a1, a0, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(X1, X0, rtol=1e-4, atol=1e-3)
    assert compiled_ran('learned template matching (peaks)')
    assert compiled_ran('learned template matching (subtraction)')


def test_run_matching_any_unit_count(bfile, saved_ops, results_directory,
                                     compile_device):
    # Recordings differ in their number of units. Learned detection must
    # compile once for all of them: each compile takes seconds, and PyTorch
    # stops compiling a function after 8 versions.
    from torch._dynamo.utils import counters
    ops = {**saved_ops, 'max_peels': DEFAULT_SETTINGS['max_peels']}
    U_all, ctc_all = learned_templates(ops, results_directory, compile_device)
    X = bfile.padded_batch_to_torch(0)
    n = U_all.shape[0]
    new_graphs = []
    for k in np.linspace(n, n // 2, 10).astype(int):
        # New tensors, as Kilosort makes for each recording.
        U, ctc = U_all[:k].clone(), ctc_all[:k, :k].clone()
        before = counters['stats']['unique_graphs']
        st1 = run_matching(with_compile(ops, True), X, U, ctc,
                           device=compile_device)[0].cpu().numpy()
        new_graphs.append(counters['stats']['unique_graphs'] - before)
        st0 = run_matching(with_compile(ops, False), X, U, ctc,
                           device=compile_device)[0].cpu().numpy()
        assert shared_fraction(st0, st1) >= 0.999
        assert shared_fraction(st1, st0) >= 0.999
    # The first unit count compiles peak finding and subtraction; the others
    # reuse them.
    assert new_graphs[0] >= 2, new_graphs
    assert sum(new_graphs[1:]) == 0, new_graphs
    assert compiled_ran('learned template matching (peaks)')
    assert compiled_ran('learned template matching (subtraction)')


# Use `pytest --runslow` option to include this in tests.
@pytest.mark.slow
def test_pipeline_compiled(data_directory, results_directory, compile_device,
                           capture_mgr, tmp_path):
    # Same checks as test_full_pipeline.test_pipeline, with torch_compile on.
    bin_file = data_directory / 'ZFM-02370_mini.imec0.ap.short.bin'
    with capture_mgr.global_and_fixture_disabled():
        print('\nStarting run_kilosort test with torch_compile...')
        ops, st, clu, _, _, _, _, _, kept_spikes = run_kilosort(
            filename=bin_file, device=compile_device, results_dir=tmp_path,
            settings={'n_chan_bin': 385, 'cluster_downsampling': 20,
                      'max_cluster_subset': None, 'torch_compile': True},
            probe_name='NeuroPix1_default.mat',
            verbose_console=True
            )
    assert compiled_ran('universal template matching')
    assert compiled_ran('learned template matching (peaks)')
    assert compiled_ran('learned template matching (subtraction)')

    st = st[kept_spikes,0]
    clu = clu[kept_spikes]
    st_load = np.load(results_directory / 'spike_times.npy')
    clu_load = np.load(results_directory / 'spike_clusters.npy')
    spikes_error = np.abs(st.size - st_load.size)/np.max([st.size, st_load.size])
    n = np.unique(clu).size
    n_load = np.unique(clu_load).size
    unit_count_error = np.abs(n - n_load)/np.max([n, n_load])
    with capture_mgr.global_and_fixture_disabled():
        print(f'Proportion difference in total spike count: {spikes_error}')
        print(f'Proportion difference in number of units: {unit_count_error}')
    assert spikes_error <= 0.025
    assert unit_count_error <= 0.05
