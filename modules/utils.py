"""Small helpers used by several modules."""


def rnd(x, n=2):
    """Round a number for the JSON message (None stays None)."""
    return None if x is None else round(float(x), n)


def ema(prev, value, alpha):
    """Exponential smoothing. First value is taken as is."""
    return value if prev is None else alpha * prev + (1 - alpha) * value
