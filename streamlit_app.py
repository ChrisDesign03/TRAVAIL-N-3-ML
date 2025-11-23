# -------------------------------------------------
# Installer Streamlit :
# pip install streamlit joblib scikit-learn matplotlib
# -------------------------------------------------

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import joblib

st.title("SYSTEME YA PREDICTION NA MODELES NA BISO (SVM, KNN, RANDOM FOREST)")
st.write("Remplissez les informations pona kosala prédiction en temps réel.")

# -------------------------------------------------
# 1. Chargement des modèles (SVM, KNN, RandomForest)
# -------------------------------------------------
@st.cache_resource
def load_models():
    models = {
        "SVM": joblib.load("svm_model.pkl"),    # Mets les noms EXACTS de tes fichiers
        "KNN": joblib.load("knn_model.pkl"),
        "Random Forest": joblib.load("rf_model.pkl")
    }
    return models

models = load_models()

# Noms des classes (adapte selon ton dataset)
classes = ['AKUFI', 'AKUFI TE']

# -------------------------------------------------
# 2. Interface utilisateur (vos features)
# -------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    sex = st.selectbox("Sexe (0=Homme, 1=Femme)", [0, 1])
    age = st.number_input("Âge", min_value=0, max_value=100, value=25)

with col2:
    fare = st.number_input("Tarif YA Billet (fare)", min_value=0.0, value=32.2)

# Convertir en tableau
input_data = np.array([[sex, age, fare]])

# -------------------------------------------------
# 3. Choix du modèle
# -------------------------------------------------
chosen_model_name = st.selectbox("Choisissez le modèle", list(models.keys()))
chosen_model = models[chosen_model_name]

# -------------------------------------------------
# 4. Bouton de prédiction
# -------------------------------------------------
if st.button("🔎 Prédire"):

    # prédiction
    pred = chosen_model.predict(input_data)[0]

    # probabilité (si le modèle supporte)
    if hasattr(chosen_model, "predict_proba"):
        proba = chosen_model.predict_proba(input_data)[0]
    else:
        proba = [0, 0]  # modèle sans predict_proba

    # Résultat
    st.subheader("🔽 Résultat YA PREDICTION 🔽")
    st.write(f"**Modèle utilisé :** {chosen_model_name}")
    st.write(f"**Classe prédite :** {classes[pred]}")

   
    st.subheader("Probabilités (si disponible)")
    st.write(f"- {classes[0]} : {proba[0]:.4f}")
    st.write(f"- {classes[1]} : {proba[1]:.4f}")

    
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(classes, proba)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probabilité")
    ax.set_title(f"Graphique des probabilités — {chosen_model_name}")
    st.pyplot(fig)



