import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

def train_and_save():
    data_path = 'bank-full.csv'
    if not os.path.exists(data_path):
        data_path = 'bank.csv'
    
    print(f"Chargement du jeu de données depuis {data_path}...")
    df = pd.read_csv(data_path, sep=';')
    print(f"Nombre total de lignes : {len(df):,}")
    
    # 1. Conversion de la variable cible y ('yes' -> 1, 'no' -> 0)
    df['y_num'] = df['y'].map({'yes': 1, 'no': 0})
    
    # Options catégorielles pour l'UI Streamlit
    cat_columns = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome']
    categorical_options = {col: sorted(df[col].dropna().unique().tolist()) for col in cat_columns}
    
    # 2. Suppression de 'y' et de 'duration' (Prévention du Data Leakage)
    df_clean = df.drop(columns=['y', 'duration'])
    
    # 3. Séparation features / target
    X_raw = df_clean.drop(columns=['y_num'])
    y = df_clean['y_num']
    
    # 4. Encodage One-Hot SANS drop_first (avec dtype=int pour éviter le bug pandas True/False)
    X_encoded = pd.get_dummies(X_raw, drop_first=False, dtype=int)
    feature_names = X_encoded.columns.tolist()
    
    # 5. Séparation Train / Test stratifiée
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("Entraînement du modèle Random Forest optimisé (sans data leakage)...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=16,
        min_samples_split=6,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # 6. Évaluation des métriques sur le jeu de test
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': round(accuracy_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall': round(recall_score(y_test, y_pred), 4),
        'f1_score': round(f1_score(y_test, y_pred), 4),
        'roc_auc': round(roc_auc_score(y_test, y_prob), 4),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'test_samples': len(y_test)
    }
    
    print("\n--- Métriques du Modèle Optimisé ---")
    for k, v in metrics.items():
        if k != 'confusion_matrix':
            print(f"{k.capitalize()}: {v}")
            
    # 7. Importance des 12 variables clés
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(12).to_dict()
    
    # 8. Sauvegarde du Pipeline complet
    pipeline_data = {
        'model': model,
        'feature_names': feature_names,
        'categorical_options': categorical_options,
        'raw_columns': X_raw.columns.tolist(),
        'metrics': metrics,
        'feature_importance': feat_imp
    }
    
    output_model_path = 'model_pipeline.joblib'
    joblib.dump(pipeline_data, output_model_path)
    print(f"\nModèle et pipeline sauvegardés avec succès dans '{output_model_path}' !")
    
    with open('metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

if __name__ == '__main__':
    train_and_save()
