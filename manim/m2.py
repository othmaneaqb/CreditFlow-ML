# requires manim + LaTeX + FFmpeg

import numpy as np
from manim import (
    BLUE,
    GREEN,
    RED,
    UP,
    DOWN,
    LEFT,
    Axes,
    Dot,
    FadeIn,
    FadeOut,
    Scene,
    Text,
    Transform,
    VGroup,
    VMobject,
    config,
)
from equations import MathTex

config.frame_width = 14.222
config.frame_height = 8.0


def m2_fit_polynomial(x, y, degree, lam=0.0):
    m2_mu = x.mean()
    m2_sigma = x.std(ddof=0)
    if m2_sigma == 0:
        m2_sigma = 1.0
    m2_z = (x - m2_mu) / m2_sigma
    m2_terms = np.column_stack([m2_z ** m2_power for m2_power in range(1, degree + 1)])
    m2_mu2 = m2_terms.mean(axis=0)
    m2_sigma2 = m2_terms.std(axis=0, ddof=0)
    m2_sigma2[m2_sigma2 == 0] = 1.0
    m2_design = (m2_terms - m2_mu2) / m2_sigma2
    m2_weights = np.linalg.solve(
        m2_design.T @ m2_design + lam * np.eye(degree),
        m2_design.T @ (y - y.mean()),
    )
    m2_bias = float(y.mean())

    def m2_predict(x_query):
        m2_z_query = (np.asarray(x_query) - m2_mu) / m2_sigma
        m2_terms_query = np.column_stack([
            m2_z_query ** m2_power for m2_power in range(1, degree + 1)
        ])
        m2_design_query = (m2_terms_query - m2_mu2) / m2_sigma2
        return m2_design_query @ m2_weights + m2_bias

    return m2_predict


def m2_make_curve(m2_axes, m2_x_values, m2_predict, m2_color):
    m2_y_values = m2_predict(m2_x_values)
    m2_y_min = m2_axes.y_range[0]
    m2_y_max = m2_axes.y_range[1]
    m2_segments = []
    m2_segment = []

    for m2_x_value, m2_y_value in zip(m2_x_values, m2_y_values):
        if m2_y_min <= m2_y_value <= m2_y_max:
            m2_segment.append(m2_axes.c2p(float(m2_x_value), float(m2_y_value)))
        else:
            if len(m2_segment) > 1:
                m2_curve_segment = VMobject(stroke_width=4, stroke_color=m2_color)
                m2_curve_segment.set_points_smoothly(m2_segment)
                m2_segments.append(m2_curve_segment)
            m2_segment = []

    if len(m2_segment) > 1:
        m2_curve_segment = VMobject(stroke_width=4, stroke_color=m2_color)
        m2_curve_segment.set_points_smoothly(m2_segment)
        m2_segments.append(m2_curve_segment)
    return VGroup(*m2_segments)


class M2PolynomialRidge(Scene):
    def construct(self):
        m2_x = np.linspace(-2.0, 2.0, 10)
        m2_y = 0.8 + 0.5 * m2_x - 0.65 * m2_x ** 2 + 0.18 * m2_x ** 3
        m2_y += np.array([0.28, -0.18, 0.24, -0.22, 0.17, -0.2, 0.23, -0.15, 0.2, -0.25])

        m2_title = Text("Toy example", font_size=32).to_edge(UP).shift(UP * 0.12)
        m2_hypothesis = MathTex(
            r"\hat y=Zw+b,\qquad b\ \text{unpenalized}"
        ).scale(0.78).next_to(m2_title, DOWN, buff=0.12)
        m2_toy_label = Text("10 labeled toy data points", font_size=17).to_corner(UP + LEFT)

        m2_axes = Axes(
            x_range=[-2.3, 2.3, 1],
            y_range=[-6.5, 3.0, 1],
            x_length=8.5,
            y_length=4.4,
            axis_config={"include_tip": True},
        ).shift(DOWN * 0.45)
        m2_dots = VGroup(*[
            Dot(m2_axes.c2p(float(m2_x_value), float(m2_y_value)),
                radius=0.065, color=BLUE)
            for m2_x_value, m2_y_value in zip(m2_x, m2_y)
        ])
        m2_x_label = Text("Toy input x", font_size=17).next_to(m2_axes, DOWN, buff=0.08)
        m2_y_label = Text("Toy target y", font_size=17).rotate(np.pi / 2).next_to(m2_axes, LEFT, buff=0.1)

        self.play(
            FadeIn(m2_title), FadeIn(m2_hypothesis), FadeIn(m2_toy_label),
            FadeIn(m2_axes), FadeIn(m2_dots), FadeIn(m2_x_label), FadeIn(m2_y_label),
            run_time=1.2,
        )
        self.wait(1.0)

        m2_x_dense = np.linspace(-2.2, 2.2, 1200)
        m2_curve_1 = m2_make_curve(
            m2_axes, m2_x_dense, m2_fit_polynomial(m2_x, m2_y, 1), RED
        )
        m2_curve_label = Text("Underfit: degree 1", font_size=22).to_edge(DOWN)
        self.play(FadeIn(m2_curve_1), FadeIn(m2_curve_label), run_time=0.8)
        self.wait(1.2)

        m2_curve_3 = m2_make_curve(
            m2_axes, m2_x_dense, m2_fit_polynomial(m2_x, m2_y, 3), GREEN
        )
        m2_good_label = Text("Good fit: degree 3", font_size=22).to_edge(DOWN)
        self.play(
            Transform(m2_curve_1, m2_curve_3),
            Transform(m2_curve_label, m2_good_label),
            run_time=1.0,
        )
        self.wait(1.3)

        m2_curve_8 = m2_make_curve(
            m2_axes, m2_x_dense, m2_fit_polynomial(m2_x, m2_y, 8), RED
        )
        m2_overfit_label = Text("Overfit: degree 8", font_size=22).to_edge(DOWN)
        self.play(
            Transform(m2_curve_1, m2_curve_8),
            Transform(m2_curve_label, m2_overfit_label),
            run_time=1.0,
        )
        self.wait(1.6)

        m2_ridge_cost = MathTex(
            r"J(w,b)=\frac{\|Zw+b-y\|^2}{2m}"
            r"+\frac{\lambda\|w\|^2}{2m}"
        ).scale(0.82).next_to(m2_hypothesis, DOWN, buff=0.15)
        self.play(
            FadeOut(m2_axes), FadeOut(m2_dots), FadeOut(m2_curve_1),
            FadeOut(m2_curve_label), FadeOut(m2_x_label), FadeOut(m2_y_label),
            FadeOut(m2_hypothesis), FadeOut(m2_toy_label),
            FadeIn(m2_ridge_cost),
            run_time=0.9,
        )
        self.wait(0.8)

        m2_ridge_axes = Axes(
            x_range=[-2.3, 2.3, 1],
            y_range=[-6.5, 3.0, 1],
            x_length=8.5,
            y_length=4.4,
            axis_config={"include_tip": True},
        ).shift(DOWN * 0.45)
        m2_ridge_dots = VGroup(*[
            Dot(m2_ridge_axes.c2p(float(m2_x_value), float(m2_y_value)),
                radius=0.065, color=BLUE)
            for m2_x_value, m2_y_value in zip(m2_x, m2_y)
        ])
        m2_ridge_x_label = Text("Toy input x", font_size=17).next_to(m2_ridge_axes, DOWN, buff=0.08)
        m2_ridge_y_label = Text("Toy target y", font_size=17).rotate(np.pi / 2).next_to(m2_ridge_axes, LEFT, buff=0.1)
        m2_ridge_0 = m2_make_curve(
            m2_ridge_axes, m2_x_dense, m2_fit_polynomial(m2_x, m2_y, 8, 0.0), RED
        )
        m2_ridge_2 = m2_make_curve(
            m2_ridge_axes, m2_x_dense, m2_fit_polynomial(m2_x, m2_y, 8, 2.0), GREEN
        )
        m2_lambda_label = MathTex(r"\lambda=0").scale(0.9).to_corner(UP + LEFT).shift(DOWN * 0.75)
        m2_lambda_2 = MathTex(r"\lambda=2").scale(0.9).to_corner(UP + LEFT).shift(DOWN * 0.75)
        self.play(
            FadeIn(m2_ridge_axes), FadeIn(m2_ridge_dots),
            FadeIn(m2_ridge_x_label), FadeIn(m2_ridge_y_label),
            FadeIn(m2_ridge_0), FadeIn(m2_lambda_label),
            run_time=1.0,
        )
        self.wait(1.6)
        self.play(
            Transform(m2_ridge_0, m2_ridge_2),
            Transform(m2_lambda_label, m2_lambda_2),
            run_time=1.2,
        )
        self.wait(2.0)
        m2_end_label = Text(
            "Ridge smooths the curve; the bias stays unpenalized",
            font_size=19,
        ).to_edge(DOWN)
        self.play(Transform(m2_lambda_label, m2_end_label), run_time=0.7)
        self.wait(1.5)
