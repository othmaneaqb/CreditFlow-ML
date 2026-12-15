"""Generate SVG equation assets with Matplotlib's bundled math renderer.

Run once with a Python installation that has matplotlib. Rendering the scenes
then requires only Manim, with no external TeX installation.
"""

import ast
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "manim" / "equation_assets"
ASSETS.mkdir(exist_ok=True)


def render(expression: str) -> None:
    # Mathtext's command names differ in two places from LaTeX.
    display = expression.replace(r"\text{", r"\mathrm{").replace(r"\|", r"\Vert ")
    display = display.replace(r"\frac1m", r"\frac{1}{m}").replace("}m", "}{m}")
    name = sha256(expression.encode("utf-8")).hexdigest()[:16] + ".svg"
    fig = plt.figure(figsize=(12, 2), dpi=160)
    fig.patch.set_alpha(0)
    fig.text(0, 0, f"${display}$", fontsize=32, color="white")
    fig.savefig(ASSETS / name, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"{name}: {expression}")


for script in sorted((ROOT / "manim").glob("m[1-5].py")):
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "MathTex":
            render("".join(ast.literal_eval(arg) for arg in node.args))
