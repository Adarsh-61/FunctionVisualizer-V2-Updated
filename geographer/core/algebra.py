"""Algebra utilities for visualization and analysis."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sympy import Symbol, solve, sympify

from .utils import ComputationResult, PlotElement


def solve_quadratic(a: float, b: float, c: float) -> ComputationResult:
    """
    Solve quadratic equation ax^2 + bx + c = 0 and visualize.
    """
    x = Symbol('x')
    expr = a * x**2 + b * x + c
    roots = solve(expr, x)
    
    # Vertex
    h = -b / (2 * a)
    k = a * h**2 + b * h + c
    
    steps = [
        f"Equation: ${a}x^2 + {b}x + {c} = 0$",
        f"Discriminant $\\Delta = b^2 - 4ac = {b**2 - 4*a*c}$",
        f"Vertex: $({h}, {k})$",
    ]
    
    payload = {
        "roots": [str(r) for r in roots],
        "vertex": (float(h), float(k)),
        "discriminant": b**2 - 4*a*c
    }
    
    for i, root in enumerate(roots):
        steps.append(f"Root {i+1}: ${root}$")

    # Plotting
    domain_width = max(abs(float(roots[0]) - float(roots[1])) if len(roots) >= 2 else 10, 10) * 1.5
    xs = np.linspace(h - domain_width/2, h + domain_width/2, 400)
    ys = a * xs**2 + b * xs + c
    
    plot = [
        PlotElement(
            type="curve",
            data={"points": list(zip(xs.tolist(), ys.tolist())), "label": "f(x)"},
            style={"color": "#1f77b4"},
        ),
        PlotElement(
            type="point",
            data={"coords": (float(h), float(k)), "label": "Vertex"},
            style={"color": "#d62728", "size": 10},
        )
    ]
    
    # Add roots to plot if real
    for root in roots:
        if root.is_real:
            plot.append(
                PlotElement(
                    type="point",
                    data={"coords": (float(root), 0), "label": f"Root: {float(root):.2f}"},
                    style={"color": "#2ca02c", "size": 10},
                )
            )

    return ComputationResult(
        status="ok",
        op="solve_quadratic",
        payload=payload,
        steps=steps,
        plot_elements=plot,
    )


def arithmetic_progression(a: float, d: float, n: int) -> ComputationResult:
    """
    Calculate properties of an Arithmetic Progression.
    """
    terms = [a + i * d for i in range(n)]
    nth_term = a + (n - 1) * d
    sum_n = (n / 2) * (2 * a + (n - 1) * d)
    
    steps = [
        f"First term $a = {a}$",
        f"Common difference $d = {d}$",
        f"Number of terms $n = {n}$",
        f"Nth term $a_n = a + (n-1)d = {nth_term}$",
        f"Sum of $n$ terms $S_n = \\frac{{n}}{{2}}(2a + (n-1)d) = {sum_n}$",
    ]
    
    payload = {
        "terms": terms,
        "nth_term": nth_term,
        "sum": sum_n
    }
    
    # Plotting terms
    plot = [
        PlotElement(
            type="scatter", # Assuming scatter is handled or we use points
            data={"points": list(zip(range(1, n + 1), terms)), "label": "Terms"},
            style={"color": "#1f77b4", "mode": "markers+lines"},
        )
    ]

    return ComputationResult(
        status="ok",
        op="arithmetic_progression",
        payload=payload,
        steps=steps,
        plot_elements=plot,
    )
