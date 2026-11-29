"""Lazy imports so pywt / scipy are only needed when you use them."""

import importlib


class _LazyModule:
    def __init__(self, name, package, extra):
        self._name, self._package, self._extra = name, package, extra
        self._module = None

    def __getattr__(self, attr):
        if self._module is None:
            try:
                self._module = importlib.import_module(self._name)
            except ImportError as exc:
                raise ImportError(
                    f"this feature needs {self._package}; install it with "
                    f"`pip install tsaida[{self._extra}]` or `pip install {self._package}`"
                ) from exc
        return getattr(self._module, attr)


def lazy_module(name, package, extra):
    return _LazyModule(name, package, extra)
