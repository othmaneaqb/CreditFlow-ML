"""Download the original UCI archive or normalize a locally supplied XLS/CSV."""
import argparse, io, zipfile, urllib.request
from pathlib import Path
import pandas as pd
from common import DATA, canonicalize
URL='https://archive.ics.uci.edu/static/public/350/default%2Bof%2Bcredit%2Bcard%2Bclients.zip'
def prepare(source=None):
    DATA.parent.mkdir(exist_ok=True)
    if source is None and DATA.exists():
        df=canonicalize(pd.read_csv(DATA)); print('Dataset déjà disponible:',DATA); return DATA
    if source is None:
        local = list(DATA.parent.glob('*.xls'))+list(DATA.parent.glob('*.xlsx'))+list(DATA.parent.glob('*.zip'))+list(DATA.parent.glob('*.csv'))
        if len(local)==1: source=local[0]
        elif len(local)>1: raise ValueError('Plusieurs sources : préciser --source FICHIER')
    if source is None:
        try:
            with urllib.request.urlopen(URL,timeout=90) as response: payload=response.read()
            with zipfile.ZipFile(io.BytesIO(payload)) as z:
                name=next(n for n in z.namelist() if n.lower().endswith('.xls'))
                df=pd.read_excel(io.BytesIO(z.read(name)),header=1,engine='xlrd')
        except Exception as exc:
            raise RuntimeError('Téléchargement UCI impossible. Télécharger '+URL+' puis python prepare_data.py --source chemin/du/fichier.zip') from exc
    else:
        source=Path(source); suffix=source.suffix.lower()
        if suffix=='.zip':
            with zipfile.ZipFile(source) as z:
                name=next(n for n in z.namelist() if n.lower().endswith('.xls'))
                df=pd.read_excel(io.BytesIO(z.read(name)),header=1,engine='xlrd')
        elif suffix in ('.xls','.xlsx'): df=pd.read_excel(source,header=1)
        elif suffix=='.csv': df=pd.read_csv(source)
        else: raise ValueError('Format attendu: ZIP, XLS, XLSX, CSV')
    canonicalize(df).to_csv(DATA,index=False); print('Dataset canonique :',DATA); return DATA
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--source'); args=parser.parse_args(); prepare(args.source)
