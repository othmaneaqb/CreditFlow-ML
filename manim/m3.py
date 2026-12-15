from manim import *
from equations import MathTex
import numpy as np
class M3SigmoidLoss(Scene):
    def construct(self):
        title=Text('Régression logistique',font_size=40).to_edge(UP)
        ax=Axes(x_range=[-6,6,2],y_range=[0,1.1,.25],x_length=6,y_length=3.8).shift(LEFT*3+DOWN*.4)
        sigmoid=ax.plot(lambda z:1/(1+np.exp(-z)),color=BLUE)
        f=MathTex(r'z=w^Tx+b',r'\quad a=\frac{1}{1+e^{-z}}').scale(.76).shift(RIGHT*3+UP*1.5)
        loss=MathTex(r'J=-\frac1m\sum_i[y_i\ln a_i+(1-y_i)\ln(1-a_i)]').scale(.8).shift(RIGHT*2.9+UP*.2)
        grad=MathTex(r'\nabla_w J=\frac{X^T(a-y)}m').scale(.8).shift(RIGHT*3+DOWN*1.2)
        dot=Dot(ax.c2p(0,.5),color=YELLOW); threshold=DashedLine(ax.c2p(-6,.5),ax.c2p(6,.5))
        self.play(Write(title),Create(ax),run_time=3); self.play(Create(sigmoid),Write(f),run_time=4)
        self.play(Create(threshold),FadeIn(dot),run_time=3); self.play(Write(loss),run_time=4); self.play(Write(grad),run_time=3); self.wait(3)
