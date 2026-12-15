from manim import *
from equations import MathTex

class M1ResidualsGD(Scene):
    def construct(self):
        title = Text('Linear regression: residuals and GD', font_size=34).to_edge(UP)
        ax = Axes(x_range=[0,3,1], y_range=[0,3,1], x_length=5, y_length=4).shift(LEFT*3)
        dots = VGroup(*[Dot(ax.c2p(x,y),color=BLUE) for x,y in [(0,0),(2,2)]])
        line = ax.plot(lambda x:1, x_range=[0,2.5],color=YELLOW)
        residuals = VGroup(*[DashedLine(ax.c2p(x,1),ax.c2p(x,y),color=RED) for x,y in [(0,0),(2,2)]])
        formula = MathTex(r'J=\frac{1}{2m}\sum_i(\hat y_i-y_i)^2').scale(.75).shift(RIGHT*3+UP)
        update = MathTex(r'w\leftarrow w-\alpha\nabla_w J').scale(.75).shift(RIGHT*3)
        toy = VGroup(
            MathTex(r'\alpha=0.1,\quad w:0\to0.1'),
            MathTex(r'J:0.50\to0.41'),
        ).arrange(DOWN, buff=.2).scale(.65).shift(RIGHT*3+DOWN)
        self.play(Write(title),Create(ax),FadeIn(dots),run_time=3)
        self.play(Create(line),Create(residuals),Write(formula),run_time=4)
        self.play(Write(update),run_time=3)
        new_line=ax.plot(lambda x:1+.1*x,x_range=[0,2.5],color=YELLOW)
        new_res=VGroup(*[DashedLine(ax.c2p(x,1+.1*x),ax.c2p(x,y),color=RED) for x,y in [(0,0),(2,2)]])
        self.play(Transform(line,new_line),Transform(residuals,new_res),Write(toy),run_time=4)
        self.wait(5)
