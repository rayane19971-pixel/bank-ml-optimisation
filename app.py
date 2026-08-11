import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import json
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
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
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
    st.info("Ce modèle prédit la probabilité qu'un client souscrive à une offre bancaire **SANS** utiliser la durée d'appel (*Prévention du Data Leakage*).")
    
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
        
        # Encodage One-Hot complet (avec dtype=int)
        input_encoded = pd.get_dummies(input_data, drop_first=False, dtype=int)
        
        # Alignement strict avec toutes les colonnes attendues par le modèle
        full_encoded = pd.DataFrame(0, index=[0], columns=feature_names, dtype=int)
        for col in input_encoded.columns:
            if col in full_encoded.columns:
                full_encoded[col] = input_encoded[col].values.astype(int)
                
        # Prédiction des probabilités via Random Forest
        prob = float(model.predict_proba(full_encoded)[0, 1])
        prob_pct = prob * 100
        
        st.divider()
        st.subheader("🎯 Résultat de l'Évaluation")
        
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            st.metric(label="Probabilité de souscription", value=f"{prob_pct:.1f} %")
            st.progress(min(1.0, max(0.0, prob)))
            
        with res_col2:
            if prob_pct >= 50.0:
                st.markdown(f"""
                <div class="high-priority">
                    <h3>🟢 PRIORITÉ HAUTE — Prospect très favorable ({prob_pct:.1f} %)</h3>
                    <p>Ce client présente un profil fortement réceptif. <b>Recommandation :</b> Déclencher un appel prioritaire avec une proposition personnalisée de dépôt à terme.</p>
                </div>
                """, unsafe_allow_html=True)
            elif prob_pct >= 30.0:
                st.markdown(f"""
                <div class="medium-priority">
                    <h3>🟡 PRIORITÉ MOYENNE — Prospect potentiel ({prob_pct:.1f} %)</h3>
                    <p>Ce client a un potentiel modéré. <b>Recommandation :</b> Envoyer un e-mail/SMS d'information avant une éventuelle relance téléphonique.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="low-priority">
                    <h3>🔴 PRIORITÉ BASSE — Prospect peu réceptif ({prob_pct:.1f} %)</h3>
                    <p>La probabilité de conversion est faible. <b>Recommandation :</b> Ne pas solliciter par téléphone pour optimiser le budget et le temps des conseillers.</p>
                </div>
                """, unsafe_allow_html=True)

with tab2:
    st.subheader("📊 Facteurs influençant le plus les décisions de souscription")
    
    if feature_importance:
        fi_df = pd.DataFrame(list(feature_importance.items()), columns=['Caractéristique', 'Importance']).sort_values('Importance', ascending=True)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=fi_df, x='Importance', y='Caractéristique', palette='Blues_r', ax=ax)
        ax.set_title("Top 10 des variables les plus déterminantes (Random Forest)")
        ax.set_xlabel("Poids d'importance dans le modèle")
        st.pyplot(fig)
    else:
        st.info("Aucune importance de variable disponible.")

with tab3:
    st.subheader("⚙️ Détails Techniques & Métriques de Validation")
    st.write("Ce modèle a été entraîné sur le jeu de données **Bank Marketing (UCI)** en supprimant volontairement la durée d'appel (`duration`) afin d'éviter tout *Data Leakage* avant l'appel réel.")
    
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.json(metrics)
    with col_t2:
        st.markdown("""
        ### 💡 Pourquoi avoir supprimé la variable `duration` ?
        Dans le dataset d'origine, la durée de la communication (`duration`) est très fortement corrélée avec la souscription (un appel long signifie presque toujours un accord).
        Cependant, **au moment où la banque cible un prospect, la durée d'appel n'est pas encore connue**. Conserver cette variable créerait un problème majeur de **Data Leakage** qui fausserait totalement le modèle en production.
        """)
