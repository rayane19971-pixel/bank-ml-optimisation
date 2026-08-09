# 🏦 Bank Marketing ML & Optimisation — Ciblage Prospect & ROI Financier

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Production%20Ready-0E9F6E?style=for-the-badge)

Application web interactive et modèle de Machine Learning optimisé pour la prédiction de la souscription de dépôts à terme dans le secteur bancaire (*Bank Marketing Dataset*).

---

## 📌 Présentation du Projet

Dans le secteur bancaire, les campagnes de télémarketing direct sont coûteuses et ont des taux de conversion historiquement bas (~11%). Ce projet vise à **optimiser le ciblage commercial** en identifiant au amont les prospects présentant la plus forte inclinaison à souscrire, tout en mesurant le **ROI financier** de chaque appel.

### 💡 Points Forts & Innovations :
1. **Prévention du Data Leakage (Fuite de Données)** : Correction d'un piège classique en Data Science lié à la variable `duration`.
2. **Gestion du Déséquilibre des Classes** : Utilisation du pondérage `class_weight='balanced'` et optimisation du F1-Score / ROC-AUC.
3. **Calculateur de ROI Métier** : Estimation dynamique du gain net par appel basé sur les coûts marketing et la marge par souscription.
4. **Déploiement Web Interactif** : Interface utilisateur sous Streamlit permettant aux conseillers bancaires d'évaluer n'importe quel prospect en temps réel.

---

## ⚠️ Décision Critique : Correction du *Data Leakage* (`duration`)

Dans le jeu de données initial, la variable `duration` (durée du dernier appel) présente une corrélation artificielle très forte avec la souscription (`y`).

> [!WARNING]
> **Pourquoi la variable `duration` ne doit PAS être utilisée en production ?**
> La durée d'un appel n'est connue **qu'une fois l'appel terminé**. Elle est inutilisable au moment où le système doit décider *quel client appeler en priorité*. 
> Inclure `duration` créerait un modèle biaisé et inefficace sur le terrain.

### Tableau Comparatif des Modèles

| Modèle | Variable `duration` | Data Leakage | ROC-AUC | Exploitable en Prod ? |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Naïf)** | Inclus | 🔴 OUI | ~0.92 | ❌ Impossible |
| **Random Forest Optimisé** | Supprimée | 🟢 NON | **0.74+** | 🟢 **Prêt pour la Prod** |

---

## 🚀 Application Web Interactive (Streamlit)

L'application `app.py` propose :
- 👤 **Simulateur de Profil Client** : Saisie intuitive des paramètres démographiques, financiers et d'historique de contact.
- 🎯 **Score & Niveau de Priorité** :
  - 🟢 **Priorité Haute (≥ 55%)** : Appeler en priorité.
  - 🟡 **Priorité Moyenne (35% - 55%)** : Relancer par canal digital (e-mail/SMS).
  - 🔴 **Priorité Basse (< 35%)** : Ne pas contacter (économie de budget).
- 💰 **Calculateur de ROI** : Calcul en temps réel du gain financier espéré par prospect.
- 📊 **Dashboard d'Explicabilité (XAI)** : Visualisation des variables clés (succès des campagnes passées `poutcome`, solde `balance`, âge...).

---

## 🛠️ Guide d'Installation et d'Exécution

### 1. Prérequis & Installation des Dépendances
Assurez-vous d'avoir Python 3.10+ installé, puis lancez :

```bash
pip install -r requirements.txt
```

### 2. Entraîner et Export du Modèle ML
Exécutez le script d'entraînement pour générer le fichier `model_pipeline.joblib` :

```bash
python train_and_save_model.py
```

### 3. Lancer l'Application Web Interactive
Lancez le serveur Streamlit pour ouvrir l'application dans votre navigateur :

```bash
streamlit run app.py
```

---

## 📁 Structure des Fichiers du Projet

```
OPTIMISATION/
├── app.py                      # Application Web Streamlit interactive
├── train_and_save_model.py     # Script d'entraînement et export du modèle
├── projet_ml_optimisation.ipynb # Notebook Jupyter d'exploration initiale
├── bank.csv                    # Dataset Bank Marketing (Clean CSV)
├── bank.csv.xlsx               # Dataset d'origine au format Excel
├── model_pipeline.joblib       # Pipeline ML entraîné & sérialisé
├── metrics.json                # Métriques de performance validées
├── requirements.txt            # Liste des dépendances Python
└── README.md                   # Documentation complète du projet
```

---

## 📊 Principales Variables Prédictives

1. **`poutcome_success`** : Succès de la précédente campagne marketing auprès du client.
2. **`balance`** : Solde du compte bancaire annuel.
3. **`age`** : Âge du prospect.
4. **`housing`** : Détention d'un prêt immobilier.
5. **`contact`** : Mode de communication privilégié (téléphone portable vs fixe).

---

## 🎓 Auteur & Contexte

Projet réalisé dans le cadre du module **Machine Learning & Optimisation**.
- **Objectif métier** : Maximisation de la rentabilité des campagnes bancaires.
- **Approche technique** : Scikit-Learn, Random Forest, Feature Engineering, Streamlit.
