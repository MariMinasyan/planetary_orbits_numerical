"""Kepler's equation solvers, written from scratch (CS 112, Project 10).

f(E) = E - e sin E - M = 0,   f'(E) = 1 - e cos E.

Every solver returns (E, history, nfev) where history is the list of iterates
and nfev counts function evaluations (f and f' each count as one).
"""
import math
import numpy as np

TWO_PI = 2.0 * math.pi


def kepler_f(E, e, M):
    return E - e * math.sin(E) - M


def kepler_df(E, e):
    return 1.0 - e * math.cos(E)


def bisection(e, M, a=0.0, b=TWO_PI, tol=1e-15, maxit=200):
    """Bisection on [a, b]; f(0) = -M <= 0 and f(2 pi) = 2 pi - M >= 0."""
    fa = kepler_f(a, e, M)
    nfev = 2
    hist = []
    for _ in range(maxit):
        m = 0.5 * (a + b)
        fm = kepler_f(m, e, M)
        nfev += 1
        hist.append(m)
        if fm == 0.0 or 0.5 * (b - a) < tol:
            break
        if fa * fm <= 0.0:
            b = m
        else:
            a, fa = m, fm
    return hist[-1], hist, nfev


def newton(e, M, E0, tol=1e-15, maxit=100):
    """Newton: E <- E - f/f'.  f' >= 1 - e > 0 so no division by zero."""
    E = E0
    hist = [E]
    nfev = 0
    converged = False
    for _ in range(maxit):
        f = kepler_f(E, e, M)
        df = kepler_df(E, e)
        nfev += 2
        step = f / df
        E = E - step
        hist.append(E)
        if abs(step) < tol:
            converged = True
            break
    return E, hist, nfev, converged


def secant(e, M, E0, E1, tol=1e-15, maxit=100):
    """Secant method"""
    x0, x1 = E0, E1
    f0, f1 = kepler_f(x0, e, M), kepler_f(x1, e, M)
    nfev = 2
    hist = [x0, x1]
    converged = False
    for _ in range(maxit):
        if f1 == f0:          # converged to machine precision (or stalled)
            converged = True
            break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0 = x1, f1
        x1 = x2
        f1 = kepler_f(x1, e, M)
        nfev += 1
        hist.append(x1)
        if abs(x1 - x0) < tol:
            converged = True
            break
    return x1, hist, nfev, converged


def hybrid(e, M, tol=1e-14, maxit=200, E0=math.pi):
    """Safeguarded Newton/bisection on the bracket [0, 2 pi].

    Take the Newton step only if it stays strictly inside the current bracket,
    otherwise bisect.  The bracket is shrunk every iteration using the sign of
    f, so the method always converges (at worst like bisection).
    Returns (E, history, nfev, n_newton_steps, n_bisect_steps).
    """
    a, b = 0.0, TWO_PI
    fa = kepler_f(a, e, M)
    E = E0                                     # default: the safe guess pi
    nfev = 0
    hist = [E]
    nn = nb = 0
    for _ in range(maxit):
        f = kepler_f(E, e, M)
        df = kepler_df(E, e)
        nfev += 2
        # shrink the bracket with the sign of f at the current point
        if f == 0.0:
            break
        if f < 0.0:
            a = E
        else:
            b = E
        En = E - f / df
        if abs(f / df) < tol:       # already converged: take the step and stop
            hist.append(En)
            E = En
            break
        if a < En < b:
            nn += 1
        else:
            En = 0.5 * (a + b)
            nb += 1
        step = abs(En - E)
        E = En
        hist.append(E)
        if step < tol:
            break
    return E, hist, nfev, nn, nb


def reference_root(e, M):
    """High accuracy reference root: bisection to the bracket limit, then
    a few Newton polishing steps (all our own code)."""
    E, _, _ = bisection(e, M, tol=1e-12)
    for _ in range(5):
        E = E - kepler_f(E, e, M) / kepler_df(E, e)
    return E


def orbit_xy(E, e, a=1.0):
    """Position with the Sun at the origin."""
    return a * (np.cos(E) - e), a * math.sqrt(1.0 - e * e) * np.sin(E)
