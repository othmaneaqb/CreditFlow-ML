from manim import *
from equations import MathTex
class M5Neighbors(Scene):
    def construct(self):
        title=Text('KNN · exemple fictif',font_size=40).to_edge(UP)
        ax=Axes(x_range=[-1,6,1],y_range=[-2,2,1],x_length=7,y_length=4).shift(LEFT*2.7+DOWN*.2)
        pts=[(0,0),(2,0),(5,0)]; dots=VGroup(*[Dot(ax.c2p(*p),color=c) for p,c in zip(pts,[BLUE,RED,RED])]); q=Dot(ax.c2p(1,0),color=YELLOW)
        lines=VGroup(*[Line(q.get_center(),ax.c2p(*p),color=GRAY) for p in pts]); formula=MathTex(r'd(x,z)=\sqrt{\sum_j(x_j-z_j)^2}').scale(.8).shift(RIGHT*3.2+UP*1.5)
        dist=MathTex(r'd_1=1,\ d_2=1,\ d_3=4').scale(.8).shift(RIGHT*3.2+UP*.6)
        vote=MathTex(r'k=3,\ s=\frac{2}{3},\ \hat y=1').scale(.85).shift(RIGHT*3.2+DOWN*1.3)
        self.play(Write(title),Create(ax),FadeIn(dots),FadeIn(q),run_time=4); self.play(Write(formula),Create(lines),run_time=4); self.play(Write(dist),run_time=3); self.play(Write(vote),run_time=4); self.wait(4)
