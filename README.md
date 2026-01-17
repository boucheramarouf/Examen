# Évaluation finale — Data Science avec Python (EDA + ML + FastAPI)

## Présentation
Ce projet couvre un pipeline Data Science complet :
- Analyse exploratoire (EDA) dans un notebook Jupyter
- Nettoyage et prétraitement des données
- Modèles supervisés (régression) et non supervisés (clustering)
- Sauvegarde des modèles au format `.pkl`
- Exposition des modèles via une **API FastAPI** (endpoints `/predict`)

L’API charge les modèles au démarrage et propose :
- **Prédiction supervisée** (Régression Linéaire / Random Forest)
- **Clustering non supervisé** (KMeans / KPrototypes)

---

## Arborescence du projet

```
ExamenData/
│
├── Final-exam 2.ipynb                 # Notebook EDA + entraînement
├── models/                            # Modèles sauvegardés (.pkl)
│   ├── sup_lin_reg_model.pkl
│   ├── sup_rand_for_model_1.pkl
│   ├── non_sup_kmeans_model.pkl
│   └── non_sup_kproto_model.pkl
│
└── api/                               # Application FastAPI
    ├── main.py
    ├── schemas.py
    ├── requirements.txt
    └── venv/                          # (optionnel) environnement virtuel local
```

---

## Schéma des données (dataset)
Exemple de colonnes :

- `student_id`
- `age`
- `gender`
- `course`
- `study_hours`
- `class_attendance`
- `internet_access`
- `sleep_hours`
- `sleep_quality`
- `study_method`
- `facility_rating`
- `exam_difficulty`
- `exam_score` *(cible)*

**Variable cible (y) :** `exam_score`

**Important :** les modèles ont été entraînés via des pipelines (avec preprocessing).  
En conséquence, l’API attend une **entrée structurée** (les mêmes colonnes que lors de l’entraînement), y compris `student_id` si ce champ était présent dans le pipeline.

---

## Installation et exécution (Windows / PowerShell)

### 1) Créer et activer un environnement virtuel
Depuis le dossier `api/` :

```powershell
cd api
py -m venv venv
venv\Scripts\activate
```

### 2) Installer les dépendances
⚠️ Utiliser le flag `-r` :

```powershell
python -m pip install -r requirements.txt
```

### 3) Lancer l’API
Port par défaut (8000) :

```powershell
python -m uvicorn main:app
```

Si le port 8000 est déjà utilisé, lancer sur un autre port :

```powershell
python -m uvicorn main:app --port 8001
```

### 4) Ouvrir Swagger (documentation interactive)
- `http://127.0.0.1:8001/docs` (si port 8001)
- `http://127.0.0.1:8000/docs` (port par défaut)

---

## Endpoints

### Vérification (health check)
**GET** `/`

Exemple de réponse :
```json
{ "message": "API Data Science opérationnelle" }
```

---

## Prédiction supervisée

### **POST** `/predict/supervised?model_type=linear`
### **POST** `/predict/supervised?model_type=random_forest`

#### Body JSON (format attendu)
Utiliser des valeurs catégorielles existantes dans le dataset.

```json
{
  "student_id": 1,
  "age": 20,
  "gender": "male",
  "course": "diploma",
  "study_hours": 2.78,
  "class_attendance": 92.9,
  "internet_access": "yes",
  "sleep_hours": 7.4,
  "sleep_quality": "poor",
  "study_method": "coaching",
  "facility_rating": "low",
  "exam_difficulty": "hard"
}
```

#### Exemple de réponse
```json
{
  "model_used": "Régression Linéaire",
  "prediction": 58.9
}
```

#### Remarques importantes
- Si vous envoyez une liste du type `{"features":[... ]}`, cela échouera si le modèle attend des **colonnes nommées**.
- Les catégories doivent correspondre à celles vues à l’entraînement (ex. `"yes"/"no"`, `"male"/"female"/"other"`, `"coaching"`, `"online videos"`, `"low"/"medium"/"high"`, `"easy"/"moderate"/"hard"`).

---

## Clustering non supervisé

### **POST** `/predict/unsupervised?model_type=kmeans`
### **POST** `/predict/unsupervised?model_type=kprototypes`

#### Body JSON (format attendu)
Même structure que pour le supervisé :

```json
{
  "student_id": 10,
  "age": 22,
  "gender": "male",
  "course": "b.sc",
  "study_hours": 7.88,
  "class_attendance": 76.8,
  "internet_access": "yes",
  "sleep_hours": 8.5,
  "sleep_quality": "poor",
  "study_method": "coaching",
  "facility_rating": "high",
  "exam_difficulty": "moderate"
}
```

#### Exemple de réponse
```json
{
  "model_used": "KMeans",
  "cluster": 2
}
```

---

## Tester l’API

### 1) Via Swagger (recommandé)
1. Ouvrir `http://127.0.0.1:8001/docs`
2. Sélectionner l’endpoint
3. Cliquer sur **Try it out**
4. Renseigner `model_type`
5. Coller le JSON
6. Cliquer sur **Execute**

### 2) Via cURL (PowerShell)
```powershell
curl -X POST "http://127.0.0.1:8001/predict/supervised?model_type=random_forest" `
  -H "Content-Type: application/json" `
  -d "{
    ""student_id"": 1,
    ""age"": 20,
    ""gender"": ""male"",
    ""course"": ""diploma"",
    ""study_hours"": 2.78,
    ""class_attendance"": 92.9,
    ""internet_access"": ""yes"",
    ""sleep_hours"": 7.4,
    ""sleep_quality"": ""poor"",
    ""study_method"": ""coaching"",
    ""facility_rating"": ""low"",
    ""exam_difficulty"": ""hard""
  }"
```

---

## Sauvegarde des modèles
Les modèles sont stockés au format `.pkl` et chargés par l’API via `joblib.load()`.

Fichiers :
- `sup_lin_reg_model.pkl`
- `sup_rand_for_model_1.pkl`
- `non_sup_kmeans_model.pkl`
- `non_sup_kproto_model.pkl`

---

## Problèmes fréquents et solutions

### 1) `pip install requirements.txt` ne marche pas
Il faut utiliser `-r` :
```powershell
pip install -r requirements.txt
```

### 2) `FileNotFoundError: xxx.pkl`
Le chemin vers le modèle est incorrect.
- Vérifier la présence des fichiers : `dir`
- Vérifier les chemins dans `joblib.load(...)`

### 3) Erreur de port `WinError 10048`
Le port est déjà utilisé :
```powershell
uvicorn main:app --port 8001
```

### 4) `ColumnTransformer ... expecting N features` / `columns are missing`
L’entrée envoyée ne correspond pas à la **signature du pipeline**.
- Envoyer le JSON complet (toutes les colonnes attendues)
- Utiliser des catégories valides (présentes dans le dataset)

---

## Analyse métier (résumé)
Cette solution peut aider à :
- **Prédire** un score d’examen à partir d’indicateurs académiques et contextuels (heures d’étude, assiduité, sommeil, etc.)
- **Segmenter** les profils étudiants via clustering pour des actions ciblées (accompagnement, coaching, amélioration des habitudes)

Limites :
- Performance dépendante de la qualité et représentativité des données
- Le clustering nécessite une analyse post-hoc pour interpréter les groupes
- Les entrées doivent respecter le schéma et les catégories du dataset

---

## Reproduire l’entraînement (Notebook)
Ouvrir et exécuter :
- `Final-exam 2.ipynb`

Le notebook contient :
- EDA
- Prétraitement
- Entraînement supervisé / non supervisé
- Évaluation
- Export des modèles (`joblib.dump`)

---

## Bonus (optionnel)
- Dockerfile + docker-compose pour déploiement reproductible
- Tests automatisés (pytest) sur les endpoints
- Validation plus stricte des catégories (valeurs autorisées)
