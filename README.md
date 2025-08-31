# Resume Analyzer 2.0

Outil minimaliste pour comparer un CV à une offre :
- Similarité TF-IDF (vocabulaire)
- Similarité sémantique (OpenAI embeddings)
- Couverture des mots-clés du JD
- Coaching STAR (propositions de puces)
- Parsing ATS avec Affinda (CV et, si disponible, offre)

## 1) Installation

### Prérequis
- Python 3.12+
- (Windows) Visual C++ Build Tools **non requis** ici (pas de build natif nécessaire)
- Un compte OpenAI si vous voulez la sémantique/STAR (facultatif)
- Un compte Affinda pour le parsing ATS (recommandé)

### Environnement virtuel
```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
# macOS/Linux
source .venv/bin/activate
Dépendances
pip install -r requirements.txt
###3) Lancer l’application
streamlit run app.py


Ouvrez l’URL locale affichée (par défaut http://localhost:8501
).

Uploadez votre CV et l’offre (ou collez le texte de l’offre).

Cliquez sur Démarrer l’analyse.

###4) Comprendre les scores

Similarité TF-IDF : mesure l’overlap de vocabulaire entre CV et offre.

Similarité sémantique : mesure la proximité de sens (même si les mots diffèrent).

Couverture : pourcentage des mots-clés importants du JD présents dans le CV.

Score global : moyenne pondérée des trois métriques (poids par défaut 0.4/0.4/0.2).

Les pourcentages sont indicatifs. L’objectif est d’orienter la réécriture du CV.
