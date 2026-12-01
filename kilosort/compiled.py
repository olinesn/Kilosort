"""Optional torch.compile for the two spike detection loops.

Used only when the `torch_compile` setting is True and Kilosort sorts on a GPU
(NVIDIA with CUDA, or AMD with ROCm, which PyTorch also calls "cuda").
`spikedetect.template_match` and `template_matching.run_matching` ask
`use_compile` whether to use it, and `get_compiled` for the compiled version of
a function. With the setting off (the default), they run their default code.

If compiling fails, for example because Triton is not installed, the function
logs a warning once and runs the default code for the rest of the sort.
"""
import logging

import torch

logger = logging.getLogger(__name__)

_compiled = {}
_warned = set()


def _warn_once(key, message):
    if key not in _warned:
        _warned.add(key)
        logger.warning(message)


def use_compile(ops, device):
    """True if the `torch_compile` setting is on and `device` is a GPU."""
    if not ops.get('settings', {}).get('torch_compile', False):
        return False
    if torch.device(device).type != 'cuda':
        _warn_once('cpu', 'The torch_compile setting is only used when sorting '
                          'on a GPU. Running the default code.')
        return False
    return True


class _CompiledOrDefault:
    """Calls `fn` compiled with torch.compile; if that fails, warns once and
    calls `default` from then on.

    `fullgraph=True` makes torch.compile compile the whole function as one
    graph at the first call (and again for new input shapes) before any of it
    runs, or raise. So a failure leaves the inputs as they were and `default`
    can start from them, even for functions that change their inputs in place.
    `calls` counts the calls that ran compiled.
    """
    def __init__(self, name, fn, default, compile_kwargs):
        self.name = name
        self.default = default
        self.failed = False
        self.calls = 0
        try:
            self.compiled = torch.compile(fn, fullgraph=True, **compile_kwargs)
        except Exception as e:
            self._fail(e)

    def _fail(self, e):
        self.failed = True
        _warn_once(self.name, f'torch.compile failed for {self.name}, using the '
                              f'default code instead: {e!r}')

    def __call__(self, *args):
        if not self.failed:
            try:
                out = self.compiled(*args)
                self.calls += 1
                return out
            except Exception as e:
                self._fail(e)
        return self.default(*args)


def get_compiled(name, fn, default, **compile_kwargs):
    """The compiled version of `fn`, made once per process and per set of
    `compile_kwargs`. `default` computes the same result without compiling and
    is used if compiling fails."""
    key = (name, repr(sorted(compile_kwargs.items())))
    if key not in _compiled:
        logger.info(f'Using torch.compile for {name} (torch_compile setting). '
                    'The first batches include the time to compile.')
        _compiled[key] = _CompiledOrDefault(name, fn, default, compile_kwargs)
    return _compiled[key]
