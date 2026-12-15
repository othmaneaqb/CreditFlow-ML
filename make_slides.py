"""Build the editable French presentation, including measured metrics if available."""
from pathlib import Path
import csv,json
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'presentation'; OUT.mkdir(exist_ok=True)
R=Presentation(); R.slide_width=Inches(13.333); R.slide_height=Inches(7.5)
BG='0D192A'; PANEL='172B40'; INK='EAF0F6'; MUTED='A8BACB'; ACC='40CFB6'; WHITE='FFFFFF'; DARK='132438'; LIGHT='F4F7FA'; TEXT='14263C'

def rgb(h): return RGBColor.from_string(h)
def shape(s,x,y,w,h,color,line=None):
    sh=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h)); sh.fill.solid(); sh.fill.fore_color.rgb=rgb(color); sh.line.fill.background() if line is None else None; return sh

def txt(s,t,x,y,w,h,size=24,color=INK,bold=False,align=None):
    sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=sh.text_frame; tf.clear(); tf.word_wrap=True; tf.margin_left=tf.margin_right=Inches(.025); tf.margin_top=tf.margin_bottom=Inches(.025)
    for i,st in enumerate(t.split('\n')):
        pp=tf.paragraphs[0] if i==0 else tf.add_paragraph(); pp.text=st; pp.font.name='Aptos'; pp.font.size=Pt(size); pp.font.bold=bold; pp.font.color.rgb=rgb(color); pp.space_after=Pt(7); pp.line_spacing=1.05
        if align is not None: pp.alignment=align
    return sh

def base(tag,title,sub='',dark=True):
    s=R.slides.add_slide(R.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=rgb(BG if dark else LIGHT)
    fg=INK if dark else TEXT; mt=MUTED if dark else '526A7E'
    shape(s,.45,.35,.06,.34,ACC); txt(s,'CREDITFLOW  /  '+tag,.65,.34,11,.32,12,ACC if dark else '137E76',True)
    txt(s,title,.65,.90,12.02,.85,34,fg,True)
    if sub: txt(s,sub,.68,1.82,11.9,.57,17,mt)
    shape(s,.65,7.03,12.0,.015,'33475A' if dark else 'D4DEE7'); txt(s,'ENSET MOHAMMEDIA  ·  PFM MACHINE LEARNING',.65,7.12,10,.24,10,mt); txt(s,f'{len(R.slides):02d}',12.0,7.1,.65,.25,10,mt,align=PP_ALIGN.RIGHT)
    return s

def panel(s,x,y,w,h,label,body,accent=ACC,dark=True):
    shape(s,x,y,w,h,PANEL if dark else WHITE); shape(s,x,y,.065,h,accent); txt(s,label,x+.22,y+.22,w-.45,.50,20,accent if dark else '137E76',True); txt(s,body,x+.22,y+.88,w-.45,h-1.0,19,INK if dark else TEXT)

def formula(s,formula,x,y,w):
    shape(s,x,y,w,.81,'223B50'); txt(s,formula,x+.20,y+.17,w-.4,.56,23,WHITE,True,PP_ALIGN.CENTER)

def metrics(path):
    if not path.exists():return []
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
rr=metrics(ROOT/'results/regression.csv'); cr=metrics(ROOT/'results/classification.csv'); ready=len(rr)==3 and len(cr)==4
sel=json.loads((ROOT/'results/selection.json').read_text()) if ready else {}
# Title
s=R.slides.add_slide(R.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=rgb(BG); shape(s,.70,.72,.12,1.12,ACC); txt(s,'PFM  /  MACHINE LEARNING',.99,.72,10,.38,15,ACC,True); txt(s,'CreditFlow',.95,1.50,11.5,1.10,66,WHITE,True); txt(s,'Prédiction du comportement financier\n& recommandation d’actions bancaires',1.0,2.85,11.2,1.44,30,INK); txt(s,'5 modèles from scratch  ·  NumPy  ·  Jupyter  ·  Manim',1.0,4.55,11.0,.58,20,ACC,True); txt(s,'ENSET Mohammedia  |  Pr. Bouchra Bouihi\nM1–M5 : compléter les cinq noms et filières',1.0,5.55,11.7,.9,17,MUTED)
# data
s=base('M1 · DONNÉES','Un dataset, deux dates de prévision','UCI · Default of Credit Card Clients · Taiwan, 2005 · montants en NT$',False)
for x,v,l in [(.67,'30 000','clients'),(4.72,'23','variables originales'),(8.77,'64 / 16 / 20 %','train / validation / test')]:
    shape(s,x,2.45,3.85,1.18,WHITE); txt(s,v,x+.2,2.60,3.45,.52,31,'137E76',True); txt(s,l,x+.2,3.12,3.45,.35,15,TEXT)
panel(s,.67,3.88,5.90,2.58,'R · Prévision au 31 août','Avril–août · 15 variables\nCible : paiement de septembre (PAY_AMT1)\nM1 et M2',dark=False)
panel(s,6.75,3.88,5.90,2.58,'C · Prévision au 30 septembre','Avril–septembre · 19 variables\nCible : défaut en octobre (0/1)\nM3, M4 et M5',dark=False)
# M1
s=base('M1 · RÉGRESSION','Régression linéaire','Simple : PAY_AMT2  |  Multiple : 15 variables financières')
formula(s,'ŷ = Xw + b      |      J = Σ(ŷ − y)² / 2m',.68,2.50,11.96)
panel(s,.68,3.57,5.82,2.68,'Apprentissage','Gradient : Xᵀ(ŷ − y) / m\nw ← w − α∇J\nStandardisation sur train uniquement')
panel(s,6.72,3.57,5.92,2.68,'Expériences','3 taux d’apprentissage\nSimple vs multiple\nComparaison avec la moyenne train')
# M2
s=base('M2 · RÉGRESSION','Complexité et régularisation','Régression polynomiale univariée et multivariée, entraînement par GD')
formula(s,'Jλ = Σ(ŷ − y)² / 2m + λ‖w‖² / 2m',.68,2.50,11.96)
panel(s,.68,3.57,5.82,2.68,'Degré optimal','Degrés 1–4 (1 variable)\nDegrés 1–3 (3 variables)\nRMSE validation · CV 3 folds · BIC')
panel(s,6.72,3.57,5.92,2.68,'Ridge (L2)','Pénalité sur les poids, pas le biais\nBalayage de λ\nCompromis biais / variance')
# M3
s=base('M3 · CLASSIFICATION','Régression logistique binaire','Score de défaut du mois suivant, 19 variables financières')
formula(s,'a = σ(z) = 1 / (1 + e⁻ᶻ)      |      z = Xw + b',.68,2.50,11.96)
panel(s,.68,3.57,5.82,2.68,'Fonction coût','J = −Σ[y ln a + (1−y) ln(1−a)] / m\nGradient : Xᵀ(a−y) / m')
panel(s,6.72,3.57,5.92,2.68,'Évaluation','Learning rates et seuils\nAccuracy · précision · rappel · F1\nMatrice de confusion')
# M4
s=base('M4 · CLASSIFICATION','Une frontière non linéaire','Expansion polynomiale indépendante de M3; même split et mêmes variables')
formula(s,'φ(x₁,x₂) = [x₁, x₂, x₁², x₁x₂, x₂²]',.68,2.50,11.96)
panel(s,.68,3.57,5.82,2.68,'19 → 209 termes','Degré 1 : 19 caractéristiques\nDegré 2 : carrés et interactions\nDeux mises à l’échelle sur train')
panel(s,6.72,3.57,5.92,2.68,'Comparaison','F1 train / validation\nFrontière 2D à variables fixées\nChoix du degré sur validation')
# M5
s=base('M5 · CLASSIFICATION','K plus proches voisins','KNN NumPy : mémoire des données, distances et vote')
formula(s,'d(x,z) = √Σ(xⱼ − zⱼ)²      |      s = Σ votes positifs / k',.68,2.50,11.96)
panel(s,.68,3.57,5.82,2.68,'Optimisation','Calcul par lots des distances\nk = 1, 3, 5, 9, 15, 25\nAvec / sans standardisation')
panel(s,6.72,3.57,5.92,2.68,'Choix final','F1 de validation maximal\nScore = proportion de voisins\nPas de probabilité calibrée')
# comparison
s=base('M5 · RÉSULTATS','Comparer avant de recommander','Choix des modèles sur validation; résultats affichés sur test',False)
if ready:
    for ix,(rows,keys,heading) in enumerate([(rr,['rmse','mae','r2'],'Régression · test'),(cr,['accuracy','recall','f1'],'Classification · test')]):
        x=.68+ix*6.03; shape(s,x,2.50,5.86,3.63,WHITE); txt(s,heading,x+.18,2.68,5.5,.48,20,'137E76',True)
        names=['Moyenne','M1','M2'] if ix==0 else ['Majorité','M3','M4','M5']; ww=[1.45,1.32,1.32,1.32]; xx=[x+.2,x+1.60,x+2.93,x+4.26]
        for i,k in enumerate(['Modèle']+keys): txt(s,k,xx[i],3.28,ww[i],.35,13,'526A7E',True)
        for j,row in enumerate(rows):
            yy=3.77+j*.49
            txt(s,names[j],xx[0],yy,ww[0],.38,15,TEXT,True)
            for i,k in enumerate(keys,1): txt(s, f'{float(row[k]):,.0f}' if k in ('rmse','mae') else f'{float(row[k]):.3f}',xx[i],yy,ww[i],.38,15,TEXT)
    txt(s,f"Démonstrateur : régression M{sel['regression_member']} / classification M{sel['classification_member']}",.70,6.40,11.9,.45,18,'137E76',True)
else:
    panel(s,.68,2.50,5.82,3.1,'Régression','M1 · M2 · baseline moyenne\nRMSE, MAE, MSE et R²\nRésultats à générer depuis le notebook.',dark=False)
    panel(s,6.72,2.50,5.92,3.1,'Classification','M3 · M4 · M5 · baseline majorité\nPrécision, rappel, F1, accuracy\nRésultats à générer depuis le notebook.',dark=False)
    txt(s,'Exécuter CreditFlow_Final.ipynb, puis relancer make_slides.py.',.70,6.16,11.9,.56,19,'137E76',True)
# demo and conclusion
s=base('M5 · DÉMONSTRATION','Next Best Action','Le notebook Jupyter sélectionne un client du test et calcule les deux prévisions.')
for x,a,b in [(.68,'< 0,30','Suivi courant'),(4.73,'0,30–< 0,70','Rappel'),(8.78,'≥ 0,70','Assistance')]:
    shape(s,x,2.55,3.87,1.67,PANEL); txt(s,a,x+.20,2.82,3.47,.51,29,ACC,True); txt(s,b,x+.20,3.43,3.47,.52,21,INK)
txt(s,'Score de défaut octobre → action pédagogique',.72,4.58,11.8,.54,24,WHITE,True)
txt(s,'Limites : historique 2005, classes déséquilibrées, scores non calibrés, seuils arbitraires. Aucune décision de crédit automatisée.',.72,5.28,11.75,1.10,21,MUTED)
# references
s=base('RÉFÉRENCES','Sources et reproductibilité','Un notebook intégré + le dataset + les animations Manim + la vidéo de 10 minutes',False)
txt(s,'Dataset',.72,2.62,11.7,.45,21,'137E76',True); txt(s,'Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository.\nDOI : 10.24432/C55S3H · CC BY 4.0',.72,3.17,11.7,1.15,20,TEXT)
txt(s,'Supports du cours',.72,4.66,11.7,.45,21,'137E76',True); txt(s,'Pr. Bouchra Bouihi, Machine Learning, cours 1–9, ENSET Mohammedia.',.72,5.18,11.7,.8,20,TEXT)
R.save(OUT/'CreditFlow_Presentation.pptx'); print('Présentation :',OUT/'CreditFlow_Presentation.pptx')
