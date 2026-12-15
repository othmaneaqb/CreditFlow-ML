"""Préparer le dataset, exécuter le notebook et mettre à jour les slides."""
from pathlib import Path
import sys, subprocess, argparse
p=argparse.ArgumentParser(); p.add_argument('--source'); a=p.parse_args(); root=Path(__file__).resolve().parent
def run(*args): subprocess.run([sys.executable,*args],cwd=root,check=True)
run('prepare_data.py',*(['--source',a.source] if a.source else []))
run('-m','jupyter','nbconvert','--to','notebook','--execute','--inplace','--ExecutePreprocessor.timeout=-1','CreditFlow_Final.ipynb')
run('make_slides.py')
