"""Conservative interpolation of tabulated densities in NumPy and JAX."""


def interpolate(value, x, y, xp, *, cumulative=None, support=None):
    """Interpolate along axis 0, with zero support beyond the table.

    Limit knot slopes to the smaller same-sign secant. A quartic correction
    to cubic Hermite restores the trapezoidal integral on every cell. The
    normalized endpoint slopes lie in [0, 1]. The derivative is affine in
    those slopes and nonnegative at all four corners of that square.
    If cumulative is supplied, return the integrated density instead.
    """
    n = len(x)
    value = xp.asarray(value)
    if n == 1:
        return (
            xp.where(
                (value == x[0])[..., None] if y.ndim == 2 else value == x[0], y[0], 0.0
            )
            if cumulative is None
            else xp.zeros_like(value)
        )
    i = xp.clip(xp.searchsorted(x, value, side="right") - 1, 0, n - 2)
    low, high = (0, n - 1) if support is None else support
    left, right = xp.maximum(i - 1, low), xp.minimum(i + 2, high)
    width = x[i + 1] - x[i]
    t = (value - x[i]) / width
    # Keep the full derivative at a knot (clip has a half derivative).
    t = xp.where(t < 0, 0.0, xp.where(t > 1, 1.0, t))

    def expand(a):
        return a[..., None] if y.ndim == 2 else a

    t = expand(t)
    a, b = y[i], y[i + 1]
    delta = b - a

    def limited(dy, dx):
        slope = dy * expand(width / xp.where(dx > 0, dx, 1.0))
        return xp.maximum(xp.minimum(delta, slope), 0.0) + xp.minimum(
            xp.maximum(delta, slope), 0.0
        )

    dl = limited(a - y[left], x[i] - x[left]) - delta
    dr = limited(y[right] - b, x[right] - x[i + 1]) - delta
    u = 1 - t
    if cumulative is not None:
        return cumulative[i] + width * (
            t * (a + 0.5 * t * delta) + 0.5 * t * t * u * u * (u * dl + t * dr)
        )
    result = a * u + b * t + t * u * (dl * u * (1 - 2.5 * t) + dr * t * (1.5 - 2.5 * t))
    return xp.where(expand((value >= x[0]) & (value <= x[-1])), result, 0.0)


def foreground_integral(ds_pc, x, y, cumulative, rates, xp):
    """Integrate from zero, including both exponential continuations."""
    left, right = rates
    first, last = positive_bounds(y, xp)
    start, end = x[first], x[last]
    origin = y[first] / left
    lower = -origin * xp.expm1(-left * start)
    dx = xp.where(ds_pc >= end, ds_pc - end, 0.0)
    upper = -y[last] / right * xp.expm1(-right * dx)
    inside = interpolate(ds_pc, x, y, xp, cumulative=cumulative, support=(first, last))
    inside = xp.where(ds_pc >= end, cumulative[last], inside) - cumulative[first]
    before = (
        origin
        * xp.exp(left * xp.minimum(ds_pc - start, 0.0))
        * (-xp.expm1(-left * xp.maximum(ds_pc, 0.0)))
    )
    return xp.where(ds_pc < start, before, lower + inside + upper)


def positive_bounds(y, xp):
    """Match the support used for exponential tails, ignoring zero padding."""
    return xp.argmax(y > 0), len(y) - 1 - xp.argmax(y[::-1] > 0)
