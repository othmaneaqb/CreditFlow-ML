from manim import *
from equations import MathTex
import numpy as np
class M4NonlinearBoundary(Scene):
    def construct(self):
        title=Text('Frontière non linéaire · exemple fictif',font_size=34).to_edge(UP)
        ax=Axes(x_range=[-3,3,1],y_range=[-3,3,1],x_length=5.3,y_length=5.3).shift(LEFT*3+DOWN*.3)
        inner=[(-.5,.3),(.4,.8),(.1,-.5),(-.9,-.4)]; outer=[(-2,0),(2,0),(0,-2),(0,2),(1.6,1.6),(-1.6,-1.6)]
        dots=VGroup(*[Dot(ax.c2p(x,y),color=BLUE) for x,y in inner],*[Dot(ax.c2p(x,y),color=RED) for x,y in outer])
        line=ax.plot(lambda x:0,color=YELLOW); circle=ParametricFunction(lambda t:ax.c2p(1.35*np.cos(t),1.35*np.sin(t)),t_range=[0,TAU],color=YELLOW)
        f=MathTex(r'\phi(x)=(x_1,x_2,x_1^2,x_1x_2,x_2^2)').scale(.67).shift(RIGHT*3+UP*1.5)
        b=MathTex(r'x_1^2+x_2^2-r^2=0').scale(.9).shift(RIGHT*3+DOWN*.1)
        note=Text('Le score reste linéaire en φ(x).',font_size=23).shift(RIGHT*3+DOWN*1.5)
        self.play(Write(title),Create(ax),FadeIn(dots),run_time=4); self.play(Create(line),run_time=3); self.play(Write(f),run_time=4); self.play(Transform(line,circle),Write(b),run_time=4); self.play(Write(note),run_time=2); self.wait(3)
