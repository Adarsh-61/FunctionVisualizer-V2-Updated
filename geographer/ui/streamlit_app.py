"""Streamlit front-end for Function Visualizer."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import json
from typing import Any, Dict, List, Tuple
import streamlit as st

try:
    from geographer.core import (
        FunctionAnalyzer, Point, angle_between_lines, circle_circle_intersection,
        distance, distance_from_point, ellipse_standard, eigen_analysis,
        foot_of_perpendicular, hyperbola_standard, intersection,
        line_circle_intersection, line_conic_intersection, line_from_points,
        matrix_transform, midpoint, parabola_x2_4ay, parabola_y2_4ax,
        plot_basic_trig, radical_axis, section_point, tangents_from_external_point,
        transform_trig, solve_quadratic, arithmetic_progression
    )
    from geographer.core.lines import Line
    from geographer.core.matrices import (
        matrix_addition, matrix_determinant, matrix_inverse, matrix_multiplication
    )
    from geographer.core.triangles import TriangleMetrics
    from geographer.viz import build_figure, export_json
    from geographer.core.circles import Circle
except ModuleNotFoundError as e:
    st.error(f"Failed to import 'geographer' package: {e}")
    raise

def _safe_latex(expr: str) -> str:
    e = expr.strip()
    if not e: return ""
    if (e.startswith("$") and e.endswith("$")) or (e.startswith("\\(") and e.endswith("\\)")):
        return e
    return f"${e}$"

def render_result(result: Any):
    if not result: return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Visualization")
        if hasattr(result, "plot_elements") and result.plot_elements:
            fig = build_figure(result.plot_elements)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No visualization available for this result.")
            
    with col2:
        st.subheader("Explanation & Steps")
        if hasattr(result, "steps"):
            for step in result.steps:
                st.markdown(f"- {_safe_latex(str(step))}")
        
        if hasattr(result, "payload"):
            st.subheader("Computed Values")
            st.json(result.payload)

def render_algebra():
    st.header("Algebra")
    topic = st.selectbox("Select Topic", ["Quadratic Equations", "Arithmetic Progression"])
    
    if topic == "Quadratic Equations":
        st.markdown("### Quadratic Equation Solver")
        st.markdown("Solve $ax^2 + bx + c = 0$")
        col1, col2, col3 = st.columns(3)
        a = col1.number_input("a", value=1.0)
        b = col2.number_input("b", value=-3.0)
        c = col3.number_input("c", value=2.0)
        
        if a == 0:
            st.error("Coefficient 'a' cannot be zero for a quadratic equation.")
        else:
            result = solve_quadratic(a, b, c)
            render_result(result)
            
    elif topic == "Arithmetic Progression":
        st.markdown("### Arithmetic Progression (AP)")
        col1, col2, col3 = st.columns(3)
        a = col1.number_input("First Term (a)", value=1.0)
        d = col2.number_input("Common Difference (d)", value=2.0)
        n = col3.number_input("Number of Terms (n)", value=10, min_value=1, step=1)
        
        result = arithmetic_progression(a, d, int(n))
        render_result(result)

def render_calculus():
    st.header("Calculus")
    topic = st.selectbox("Select Topic", ["Function Analysis", "Differentiation", "Integration"])
    
    expr = st.text_input("Enter Function f(x)", value="x**2 * sin(x)")
    analyzer = FunctionAnalyzer(expr)
    
    if topic == "Function Analysis":
        col1, col2 = st.columns(2)
        start = col1.number_input("Domain Start", value=-5.0)
        end = col2.number_input("Domain End", value=5.0)
        
        try:
            result = analyzer.plot((start, end))
            render_result(result)
        except Exception as e:
            st.error(f"Error analyzing function: {e}")
            
    elif topic == "Differentiation":
        x0 = st.number_input("Point to evaluate derivative at (x₀)", value=1.0)
        try:
            result = analyzer.derivative_at(x0)
            render_result(result)
        except Exception as e:
            st.error(f"Error calculating derivative: {e}")
            
    elif topic == "Integration":
        col1, col2 = st.columns(2)
        a = col1.number_input("Lower Limit (a)", value=0.0)
        b = col2.number_input("Upper Limit (b)", value=3.14)
        try:
            result = analyzer.definite_integral(a, b)
            render_result(result)
        except Exception as e:
            st.error(f"Error calculating integral: {e}")

def render_geometry():
    st.header("Coordinate Geometry")
    topic = st.selectbox("Select Topic", [
        "Points & Lines", "Circles", "Conic Sections", "Triangles"
    ])
    
    if topic == "Points & Lines":
        subtopic = st.radio("Operation", ["Distance", "Midpoint", "Section Formula", "Line from Points", "Line Intersection"])
        
        if subtopic == "Distance":
            c1, c2 = st.columns(2)
            p1 = Point(c1.number_input("x1", 0.0), c1.number_input("y1", 0.0), label="A")
            p2 = Point(c2.number_input("x2", 3.0), c2.number_input("y2", 4.0), label="B")
            render_result(distance(p1, p2))
            
        elif subtopic == "Midpoint":
            c1, c2 = st.columns(2)
            p1 = Point(c1.number_input("x1", 0.0), c1.number_input("y1", 0.0), label="A")
            p2 = Point(c2.number_input("x2", 4.0), c2.number_input("y2", 4.0), label="B")
            render_result(midpoint(p1, p2))
            
        elif subtopic == "Section Formula":
            c1, c2, c3 = st.columns(3)
            p1 = Point(c1.number_input("x1", 0.0), c1.number_input("y1", 0.0), label="A")
            p2 = Point(c2.number_input("x2", 5.0), c2.number_input("y2", 0.0), label="B")
            m = c3.number_input("m", 1.0)
            n = c3.number_input("n", 1.0)
            ext = c3.checkbox("External Division")
            render_result(section_point(p1, p2, (m, n), external=ext))
            
        elif subtopic == "Line from Points":
            c1, c2 = st.columns(2)
            p1 = Point(c1.number_input("x1", 0.0), c1.number_input("y1", 0.0), label="A")
            p2 = Point(c2.number_input("x2", 2.0), c2.number_input("y2", 2.0), label="B")
            render_result(line_from_points(p1, p2))
            
        elif subtopic == "Line Intersection":
            st.markdown("Line 1: $A_1x + B_1y + C_1 = 0$")
            c1, c2, c3 = st.columns(3)
            l1 = Line.from_general(c1.number_input("A1", 1.0), c2.number_input("B1", -1.0), c3.number_input("C1", 0.0))
            st.markdown("Line 2: $A_2x + B_2y + C_2 = 0$")
            c4, c5, c6 = st.columns(3)
            l2 = Line.from_general(c4.number_input("A2", 1.0), c5.number_input("B2", 1.0), c6.number_input("C2", -2.0))
            render_result(intersection(l1, l2))

    elif topic == "Circles":
        subtopic = st.radio("Operation", ["Circle-Line Intersection", "Circle-Circle Intersection", "Tangents"])
        
        if subtopic == "Circle-Line Intersection":
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("Circle")
                cx = st.number_input("Center x", 0.0)
                cy = st.number_input("Center y", 0.0)
                r = st.number_input("Radius", 1.0)
                circle = Circle(Point(cx, cy), r)
            with c2:
                st.markdown("Line: Ax + By + C = 0")
                la = st.number_input("A", 1.0)
                lb = st.number_input("B", 0.0)
                lc = st.number_input("C", 0.0)
                line = Line.from_general(la, lb, lc)
            render_result(line_circle_intersection(circle, line))
            
        elif subtopic == "Circle-Circle Intersection":
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("Circle 1")
                cx1 = st.number_input("C1 x", 0.0)
                cy1 = st.number_input("C1 y", 0.0)
                r1 = st.number_input("R1", 1.0)
                circle1 = Circle(Point(cx1, cy1), r1)
            with c2:
                st.markdown("Circle 2")
                cx2 = st.number_input("C2 x", 2.0)
                cy2 = st.number_input("C2 y", 0.0)
                r2 = st.number_input("R2", 1.0)
                circle2 = Circle(Point(cx2, cy2), r2)
            render_result(circle_circle_intersection(circle1, circle2))
            
        elif subtopic == "Tangents":
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("Circle")
                cx = st.number_input("Center x", 0.0)
                cy = st.number_input("Center y", 0.0)
                r = st.number_input("Radius", 1.0)
                circle = Circle(Point(cx, cy), r)
            with c2:
                st.markdown("External Point")
                px = st.number_input("Px", 2.0)
                py = st.number_input("Py", 2.0)
                p = Point(px, py)
            render_result(tangents_from_external_point(circle, p))

    elif topic == "Conic Sections":
        subtopic = st.selectbox("Type", ["Parabola", "Ellipse", "Hyperbola"])
        if subtopic == "Parabola":
            orient = st.radio("Orientation", ["y^2 = 4ax (Right)", "x^2 = 4ay (Up)"])
            a = st.number_input("a", 1.0)
            if orient.startswith("y"):
                render_result(parabola_y2_4ax(a))
            else:
                render_result(parabola_x2_4ay(a))
        elif subtopic == "Ellipse":
            a = st.number_input("Semi-major axis (a)", 3.0)
            b = st.number_input("Semi-minor axis (b)", 2.0)
            render_result(ellipse_standard(a, b))
        elif subtopic == "Hyperbola":
            a = st.number_input("Semi-transverse axis (a)", 2.0)
            b = st.number_input("Semi-conjugate axis (b)", 1.0)
            render_result(hyperbola_standard(a, b))

    elif topic == "Triangles":
        st.markdown("Define Triangle Vertices")
        c1, c2, c3 = st.columns(3)
        p1 = Point(c1.number_input("x1", 0.0), c1.number_input("y1", 0.0), label="A")
        p2 = Point(c2.number_input("x2", 4.0), c2.number_input("y2", 0.0), label="B")
        p3 = Point(c3.number_input("x3", 0.0), c3.number_input("y3", 3.0), label="C")
        render_result(TriangleMetrics(p1, p2, p3).summary())

def render_trigonometry():
    st.header("Trigonometry")
    topic = st.radio("Mode", ["Basic Plots", "Transformations"])
    
    if topic == "Basic Plots":
        func = st.selectbox("Function", ["sin", "cos", "tan"])
        start = st.number_input("Start", -6.28)
        end = st.number_input("End", 6.28)
        render_result(plot_basic_trig(func, (start, end)))
        
    elif topic == "Transformations":
        st.markdown("$y = A \\cdot f(B(x - C)) + D$")
        func = st.selectbox("Base Function", ["sin", "cos"])
        c1, c2 = st.columns(2)
        amp = c1.number_input("Amplitude (A)", 1.0)
        freq = c2.number_input("Frequency (B)", 1.0)
        phase = c1.number_input("Phase Shift (C)", 0.0)
        vert = c2.number_input("Vertical Shift (D)", 0.0)
        render_result(transform_trig(amp, freq, phase, vert, base=func, domain=(-6.28, 6.28)))

def render_matrices():
    st.header("Matrices")
    op = st.selectbox("Operation", ["Addition", "Multiplication", "Determinant", "Inverse", "Eigen Analysis", "Transform"])
    
    size = st.radio("Size", ["2x2", "3x3"])
    dim = 2 if size == "2x2" else 3
    
    def input_matrix(key_prefix, d):
        st.markdown(f"**Matrix {key_prefix}**")
        mat = []
        for i in range(d):
            cols = st.columns(d)
            row = []
            for j in range(d):
                val = cols[j].number_input(f"{key_prefix}_{i}_{j}", value=1.0 if i==j else 0.0, key=f"{key_prefix}_{i}_{j}")
                row.append(val)
            mat.append(row)
        return mat

    if op in ["Addition", "Multiplication"]:
        m1 = input_matrix("A", dim)
        m2 = input_matrix("B", dim)
        if op == "Addition":
            render_result(matrix_addition(m1, m2))
        else:
            render_result(matrix_multiplication(m1, m2))
            
    elif op in ["Determinant", "Inverse", "Eigen Analysis"]:
        m1 = input_matrix("A", dim)
        if op == "Determinant":
            render_result(matrix_determinant(m1))
        elif op == "Inverse":
            render_result(matrix_inverse(m1))
        elif op == "Eigen Analysis":
            render_result(eigen_analysis(m1))
            
    elif op == "Transform":
        m1 = input_matrix("T", dim)
        shape = st.selectbox("Shape", ["unit_circle", "grid"])
        render_result(matrix_transform(m1, shape=shape))

def main():
    st.set_page_config(page_title="Function Visualizer", layout="wide", page_icon="")
    
    with st.sidebar:
        st.title("Function Visualizer")
        st.info("Interactive Math Learning Tool for Grades 9-12")
        st.markdown("---")
        category = st.radio("Select Subject", [
            "Algebra", 
            "Calculus", 
            "Coordinate Geometry", 
            "Trigonometry", 
            "Matrices"
        ])
        st.markdown("---")
        st.markdown("### About")
        st.markdown("This tool helps visualize and understand mathematical concepts from NCERT Grades 9-12.")

    if category == "Algebra":
        render_algebra()
    elif category == "Calculus":
        render_calculus()
    elif category == "Coordinate Geometry":
        render_geometry()
    elif category == "Trigonometry":
        render_trigonometry()
    elif category == "Matrices":
        render_matrices()

if __name__ == "__main__":
    main()
