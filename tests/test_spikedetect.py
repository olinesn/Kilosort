import pytest
import torch

from kilosort.spikedetect import (
    extract_wPCA_wTEMP, _match_chunks, _match_chunks_cpu
    )


def test_wpca_wtemp(bfile, saved_ops, torch_device):
    # Make sure extracting templates from data works, and with
    # differnt values than the default for n_templates, n_pcs
    ops = saved_ops.copy()
    ops['n_templates'] = 3
    ops['n_pcs'] = 5

    wPCA, wTEMP = extract_wPCA_wTEMP(ops, bfile, device=torch_device)


@pytest.mark.parametrize(
    'n_chans, n_pos, n_near, n_sizes, n_shapes, n_near_pos, NT', [
        (32, 60, 10, 5, 6, 20, 2001),  # last chunk shorter than the others
        (32, 60, 3, 5, 6, 20, 1000),   # fewer nearest channels than sizes
        # last chunk 1 sample wide; products small enough that bmm may use
        # its own loop instead of BLAS. (Below 1561 samples some chunks are
        # empty, which `_match_chunks` cannot handle.)
        (16, 30, 4, 2, 1, 1, 1561),
    ])
def test_match_chunks_cpu(n_chans, n_pos, n_near, n_sizes, n_shapes,
                          n_near_pos, NT):
    # The CPU version of the universal template loop must give exactly what
    # the loop used on the GPU gives, run on the CPU.
    gen = torch.Generator().manual_seed(0)
    B = torch.randn((n_chans, n_shapes, NT), generator=gen)
    iC = torch.stack([torch.randperm(n_chans, generator=gen)[:n_near]
                      for _ in range(n_pos)], 1)
    iC2 = torch.stack([torch.randperm(n_pos, generator=gen)[:n_near_pos]
                       for _ in range(n_pos)], 1)
    weigh = torch.rand((n_sizes, n_near, n_pos), generator=gen)
    niter = 40
    nb = (NT-1)//niter + 1

    expected = _match_chunks(B, iC, iC2, weigh, nb, niter,
                             device=torch.device('cpu'))
    result = _match_chunks_cpu(B, iC, iC2, weigh, nb, niter)
    for name, e, r in zip(['As', 'imaxs', 'Amaxs'], expected, result):
        assert r.dtype == e.dtype, name
        assert torch.equal(r, e), name
