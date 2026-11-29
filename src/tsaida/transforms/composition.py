"""compose(f, g, h) -> window -> h(g(f(window))), e.g. dft_denoise then dct.
All steps but the last should keep the (d, w) shape. No checks.
"""


def compose(*steps):
    if not steps:
        raise ValueError("compose requires at least one step")

    def feature_map(window):
        value = window
        for step in steps:
            value = step(value)
        return value

    return feature_map
