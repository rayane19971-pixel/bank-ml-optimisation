import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration de la page
st.set_page_config(
    page_title="Bank AI Predictor — Machine Learning & Optimisation",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS pour une esthétique moderne et financière
st.markdown("""
<style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .high-priority {
        background-color: #DEF7EC;
        border-left: 5px solid #0E9F6E;
        padding: 15px;
        border-radius: 8px;
        color: #03543F;
    }
    .medium-priority {
        background-color: #FEF08A;
        border-left: 5px solid #D97706;
        padding: 15px;
        border-radius: 8px;
        color: #78350F;
    }
    .low-priority {
        background-color: #FDE8E8;
        border-left: 5px solid #E02424;
        padding: 15px;
        border-radius: 8px;
        color: #9B1C1C;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_pipeline():
    model_path = 'model_pipeline.joblib'
    if not os.path.exists(model_path):
        st.error(f"Fichier modèle introuvable ({model_path}). Exécutez d'abord `train_and_save_model.py`.")
        st.stop()
    return joblib.load(model_path)

pipeline = load_pipeline()
model = pipeline['model']
feature_names = pipeline['feature_names']
categorical_options = pipeline['categorical_options']
metrics = pipeline['metrics']
feature_importance = pipeline['feature_importance']

# Header principal
st.markdown('<div class="main-header">🏦 Bank AI Predictor — Ciblage Marketing Optimisé</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Système d\'aide à la décision par Machine Learning pour la souscription de dépôts à terme</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bank-building.png", width=80)
    st.title("📌 Vue d'ensemble")
    st.info("Ce modèle prédit la probabilité qu'un client souscrive à une offre bancaire **SANS** utiliser la durée d'appel (*Data Leakage Prevention*).")
    
    st.subheader("⚡ Performances Modèle")
    col_sb1, col_sb2 = st.columns(2)
    col_sb1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    col_sb2.metric("ROC-AUC", f"{metrics['roc_auc']:.2f}")
    
    col_sb3, col_sb4 = st.columns(2)
    col_sb3.metric("F1-Score", f"{metrics['f1_score']:.2f}")
    col_sb4.metric("Rappel", f"{metrics['recall']:.1%}")
    
    st.divider()
    st.caption("Projet Machine Learning & Optimisation — Bank Marketing Dataset")

# Onglets principaux
tab1, tab2, tab3 = st.tabs(["🎯 Simulation & Prédiction Prospect", "📊 Facteurs Clés & Explicabilité", "⚙️ Détails Techniques du Modèle"])

with tab1:
    st.subheader("📋 Saisie des caractéristiques du prospect")
    
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 👤 Profil Client")
            age = st.number_input("Âge du client", min_value=18, max_value=100, value=38)
            job = st.selectbox("Secteur / Métier", categorical_options['job'], index=categorical_options['job'].index('management') if 'management' in categorical_options['job'] else 0)
            marital = st.selectbox("Statut marital", categorical_options['marital'])
            education = st.selectbox("Niveau d'études", categorical_options['education'])
            
        with col2:
            st.markdown("### 💳 Situation Financière")
            balance = st.number_input("Solde bancaire annuel (€)", value=1500, step=100)
            default = st.selectbox("Défaut de paiement bancaire ?", categorical_options['default'])
            housing = st.selectbox("Crédit immobilier en cours ?", categorical_options['housing'])
            loan = st.selectbox("Crédit personnel en cours ?", categorical_options['loan'])
            
        with col3:
            st.markdown("### 📞 Historique de Contact")
            contact = st.selectbox("Moyen de contact", categorical_options['contact'])
            month = st.selectbox("Dernier mois de contact", categorical_options['month'])
            day = st.slider("Jour du mois", 1, 31, 15)
            campaign = st.number_input("Nombre de contacts dans cette campagne", min_value=1, max_value=50, value=2)
            pdays = st.number_input("Jours écoulés depuis le dernier contact (-1 si jamais)", value=-1)
            previous = st.number_input("Nombre de contacts antérieurs", min_value=0, max_value=50, value=0)
            poutcome = st.selectbox("Résultat de la campagne précédente", categorical_options['poutcome'])
            
        submit_button = st.form_submit_button("🔮 Évaluer la probabilité de souscription", use_container_width=True)

    if submit_button:
        # Construction du DataFrame avec 1 ligne
        input_data = pd.DataFrame([{
            'age': age,
            'job': job,
            'marital': marital,
            'education': education,
            'default': default,
            'balance': balance,
            'housing': housing,
            'loan': loan,
            'contact': contact,
            'day': day,
            'month': month,
            'campaign': campaign,
            'pdays': pdays,
            'previous': previous,
            'poutcome': poutcome
        }])
        
        # Encoding One-Hot identique à l'entraînement
        input_encoded = pd.get_dummies(input_data)
        
        # Alignement strict des colonnes avec le modèle
        full_encoded = pd.DataFrame(0, index=[0], columns=feature_names)
        for col in input_encoded.columns:
            if col in full_encoded.columns:
                full_encoded[col] = input_encoded[col].values
                
        # Prédiction
        prob = model.predict_proba(full_encoded)[0, 1]
        prob_pct = prob * 100
        
        st.divider()
        st.subheader("🎯 Résultat de l'Évaluation")
        
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            st.metric(label="Probabilité de souscription", value=f"{prob_pct:.1f} %")
            st.progress(prob)
            
        with res_col2:
            if prob_pct >= 55.0:
                st.markdown(f"""
                <div class="high-priority">
                    <h3>🟢 PRIORITÉ HAUTE — Prospect très favorable</h3>
                    <p>Ce client présente un profil fortement réceptif. <b>Recommandation :</b> Déclencher un appel prioritaire avec une proposition personnalisée.</p>
                </div>
                """, unsafe_allow_html=True)
            elif prob_pct >= 35.0:
                st.markdown(f"""
                <div class="medium-priority">
                    <h3>🟡 PRIORITÉ MOYENNE — Prospect hésitant</h3>
                    <p>Ce client a un potentiel modéré. <b>Recommandation :</b> Envoyer un e-mail/SMS d'information avant un éventuel relance téléphonique.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="low-priority">
                    <h3>🔴 PRIORITÉ BASSE — Faible probabilité</h3>
                    <p>La probabilité de conversion est très faible. <b>Recommandation :</b> Ne pas solliciter par téléphone pour optimiser le budget marketing.</p>
                </div>
                """, unsafe_allow_html=True)
                
        # Calculateur de ROI Financier
        st.markdown("---")
        st.subheader("💰 Calculateur d'Impact Financier (ROI Marketing)")
        roi_col1, roi_col2, roi_col3 = st.columns(3)
        cost_per_call = roi_col1.number_input("Coût moyen d'un appel téléphonique (€)", value=5.0, step=1.0)
        margin_per_contract = roi_col2.number_input("Gain net moyen par souscription (€)", value=120.0, step=10.0)
        
        expected_gain = (prob * margin_per_contract) - cost_per_call
        roi_col3.metric("Gain net espéré par cet appel", f"{expected_gain:+.2f} €", delta_color="normal")

with tab2:
    st.subheader("📊 Variables les plus influentes dans la prise de décision")
    st.write("Ce graphique montre les 10 caractéristiques qui pèsent le plus dans les prédictions du modèle Random Forest.")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    df_imp = pd.DataFrame(list(feature_importance.items()), columns=['Variable', 'Importance']).sort_values('Importance', ascending=True)
    
    ax.barh(df_imp['Variable'], df_imp['Importance'], color='#1E3A8A')
    ax.set_xlabel("Niveau d'importance relatif")
    ax.set_title("Top 10 des facteurs prédictifs (Random Forest Optimisé)")
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("""
    #### 💡 Insights clés :
    - **`poutcome_success`** (Succès lors de la dernière campagne) est l'un des indicateurs les plus puissants.
    - **`balance`** (Solde bancaire) et **`age`** influencent fortement l'appétence financière.
    - **`housing_yes`** (Avoir un crédit immo) réduit la capacité d'épargne disponible pour un dépôt à terme.
    """)

with tab3:
    st.subheader("⚙️ Pourquoi avoir supprimé la variable `duration` ?")
    st.warning("""
    **Concept majeur : Détection et correction de Data Leakage (Fuite de données)**
    
    Dans le jeu de données initial, la variable `duration` (durée de l'appel téléphonique) semblait être la plus prédictive.
    Cependant, **la durée d'un appel n'est connue qu'APRÈS l'appel**.
    - Utiliser `duration` pour décider *qui appeler* est impossible en conditions réelles.
    - Conserver cette variable créerait une fausse illusion de précision (90%+) qui s'effondrerait en production.
    - **Solution appliquée :** La variable `duration` a été supprimée, et le modèle a été ré-optimisé avec `class_weight='balanced'` et `RandomizedSearchCV` pour maintenir une grande valeur opérationnelle.
    """)
    
    st.subheader("📊 Matrice de Confusion sur le jeu de test")
    cm = metrics['confusion_matrix']
    fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Non Souscrit', 'Souscrit'], yticklabels=['Non Souscrit', 'Souscrit'], ax=ax_cm)
    ax_cm.set_ylabel('Réalité')
    ax_cm.set_xlabel('Prédiction Modèle')
    ax_cm.set_title('Matrice de Confusion')
    st.pyplot(fig_cm)
