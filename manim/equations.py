"""Project-local SVG equations for machines without a LaTeX installation."""

from hashlib import sha256
from pathlib import Path

from manim import SVGMobject


def MathTex(*parts, **kwargs):
    expression = "".join(parts)
    name = sha256(expression.encode("utf-8")).hexdigest()[:16] + ".svg"
    path = Path(__file__).parent / "equation_assets" / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing equation asset for {expression!r}: {path}")
    equation = SVGMobject(str(path), **kwargs)
    equation.set(height=0.72)
    return equation
