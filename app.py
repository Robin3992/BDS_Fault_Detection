# -*- coding: utf-8 -*-
"""
app.py — Application Streamlit : détection et diagnostic des défauts de roulement
====================================================================================
Lancement (depuis n'importe quel dossier, le script retrouve la racine du dépôt) :

    streamlit run app.py

Principe : on envoie un fichier .mat du banc CWRU (12 kHz). L'app découpe le
signal en fenêtres de 0,2 s, calcule les 9 indicateurs retenus par le projet
(4 temporels + 5 spectraux "Mourad", même pipeline que features.construire_table_SpecMourad),
puis prédit l'état du roulement fenêtre par fenêtre avec la Random Forest entraînée
(Sources/Fitted_models/modele_RF.joblib, cible "defaut" : Sain / IR / B / OR).

Note : le modèle a été entraîné sur des features standardisées (StandardScaler fit
sur le train DE), mais un arbre de décision est invariant à toute transformation
strictement monotone d'une feature : prédire sur les features BRUTES donne exactement
les mêmes décisions. Aucun scaler n'est donc nécessaire à l'inférence.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# --- Racine du dépôt : rend le package Sources/ importable ----------------------
# Streamlit met dans sys.path le dossier DU SCRIPT lancé, pas le dossier depuis
# lequel on tape la commande : si app.py n'est pas à la racine du dépôt,
# `from Sources import ...` échoue (ModuleNotFoundError). On remonte donc
# explicitement jusqu'au dossier qui contient Sources/.
def trouver_racine(depart=Path(__file__).resolve()):
    for parent in (depart, *depart.parents):
        if (parent / "Sources" / "__init__.py").is_file():
            return parent
    raise FileNotFoundError("Dossier 'Sources/' introuvable : place app.py à la racine du dépôt.")


RACINE = trouver_racine()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from scipy.io import loadmat          # noqa: E402
import joblib                         # noqa: E402
import matplotlib.pyplot as plt     # noqa: E402

from Sources import features, indicateurs, signaux   # noqa: E402

# Les 9 features du modèle retenu (même ordre que RandomForest.py : le .joblib y est lié)
FEATURES = indicateurs.COLONNES_TEMPORELS + indicateurs.COLONNES_Mourad
MODELE_RF = RACINE / "Sources" / "Fitted_models" / "modele_RF_trained_DE_charge_0_1_2.joblib"

LIBELLES = {"Sain": "Roulement sain", "IR": "Défaut bague intérieure (IR)",
            "B": "Défaut de bille (B)", "OR": "Défaut bague extérieure (OR)"}


# --- Chargement du fichier .mat uploadé ------------------------------------------
def lire_mat(fichier):
    """Lit un .mat CWRU uploadé : renvoie ({canal: signal}, rpm mesuré ou None)."""
    mat = loadmat(fichier)

    def choisir(suffixe):
        cles = [k for k in mat if k.endswith(suffixe) and not k.startswith("__")]
        return cles[0] if cles else None

    signaux = {}
    for canal in ("DE", "FE", "BA"):
        cle = choisir(f"_{canal}_time")
        if cle is not None:
            signaux[canal] = np.ravel(mat[cle])
    cle_rpm = choisir("RPM")
    rpm = float(np.squeeze(mat[cle_rpm])) if cle_rpm else None
    return signaux, rpm


# --- Features d'un fichier : identique à construire_table_SpecMourad, 1 fichier ---
def table_fenetres(x, fs, rpm, roulement):
    """Une ligne par fenêtre de 0,2 s, avec les 9 features du modèle.

    Filtrage passe-bande + enveloppe (Hilbert) calculés UNE FOIS sur le fichier
    entier, puis découpés fenêtre par fenêtre — comme dans features.construire_table_SpecMourad.
    """
    sos = signaux.creer_filtre(fs)
    x_filt, env = signaux.M_up_enveloppe_bande(x, fs, sos=sos)
    lignes = []
    for i, w in enumerate(features.fenetrer(x, fs)):
        res = indicateurs.indicateurs_temporels(w)                 # RMS, Pic, Crete, Kurtosis
        sl = slice(i * len(w), (i + 1) * len(w))
        res.update(indicateurs.indicateurs_spectraux_Mourad(        # RMS_bande + Env_BPFI/BPFO/BSF/FTF
            x_filt[sl], env[sl], fs, rpm, roulement=roulement))
        res["fenetre"] = i
        lignes.append(res)
    return pd.DataFrame(lignes)


@st.cache_resource
def charger_modele():
    return joblib.load(MODELE_RF)


# --- Mise en page -----------------------------------------------------------------
st.set_page_config(page_title="Détection de défauts de roulement — CWRU", layout="wide")
st.title("Détection et diagnostic des défauts de roulement")
st.caption("Banc d'essai CWRU — Random Forest sur 9 indicateurs vibratoires par fenêtre de 0,2 s "
           "(modèle : `Sources/Fitted_models/modele_RF.joblib`, entraîné sur le capteur DE).")

fichier = st.file_uploader("Fichier `.mat` CWRU (12 kHz)", type=["mat"])

if fichier is not None:
    signaux_dispo, rpm_mesure = lire_mat(fichier)
    st.write(f"**{fichier.name}** — canaux présents : {', '.join(signaux_dispo)}"
             + (f" — RPM mesuré : {rpm_mesure:.0f} tr/min" if rpm_mesure else " — RPM non trouvé dans le fichier"))

    col1, col2, col3 = st.columns(3)
    canal = col1.radio("Capteur (canal)", [c for c in ("DE", "FE") if c in signaux_dispo], horizontal=True)
    roulement = col2.radio("Roulement (géométrie des fréquences caractéristiques)",
                           ["DE", "FE"], horizontal=True,
                           index=0 if canal == "DE" else 1)
    fs = col3.number_input("Fréquence d'échantillonnage (Hz)", min_value=1000, value=12000, step=1000)
    rpm = st.number_input("Vitesse de rotation (tr/min)", min_value=1.0,
                          value=float(rpm_mesure or 1797), step=1.0)

    if st.button("Analyser", type="primary"):
        x = signaux_dispo[canal]
        with st.spinner("Calcul des indicateurs (fenêtres de 0,2 s)..."):
            table = table_fenetres(x, fs, rpm, roulement)

        rf = charger_modele()
        # Prédiction sur features brutes : équivalent à la prédiction sur features
        # standardisées (transformation affine croissante par feature).
        table["prediction"] = rf.predict(table[FEATURES])
        proba = pd.DataFrame(rf.predict_proba(table[FEATURES]),
                             columns=[LIBELLES.get(c, c) for c in rf.classes_])

        comptes = table["prediction"].value_counts()
        diagnostic = comptes.index[0]
        confiance = comptes.iloc[0] / len(table)

        st.subheader("Résultat")
        m1, m2, m3 = st.columns(3)
        m1.metric("Diagnostic (vote majoritaire)", LIBELLES.get(diagnostic, diagnostic))
        m2.metric("Fenêtres de cette classe", f"{comptes.iloc[0]} / {len(table)}")
        m3.metric("Confiance", f"{confiance:.0%}")

        c1, c2 = st.columns(2)
        with c1:
            st.write("**Prédiction par fenêtre de 0,2 s**")
            st.bar_chart(comptes.rename_axis("classe").to_frame("fenêtres"))
        with c2:
            st.write("**Probabilité moyenne par classe**")
            st.bar_chart(proba.mean().rename("probabilité moyenne"))

        st.write("**Importance des 9 indicateurs dans la forêt aléatoire**")
        imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(imp.index, imp.values, color="#C82909")
        ax.set_xlabel("importance (Gini)")
        st.pyplot(fig)

        st.write("**Indicateurs moyens par fenêtre**")
        st.dataframe(table[FEATURES].describe().T.round(4))

        st.write("**Spectre d'enveloppe moyenné sur les fenêtres (basses fréquences, raies caractéristiques)**")
        sos = signaux.creer_filtre(fs)
        specles = [signaux.spectre_enveloppe(w, fs, sos=sos) for w in features.fenetrer(x, fs)]
        freqs = specles[0][0]
        amp = np.mean([a for _, a in specles], axis=0)
        fc = signaux.freqs_caracteristiques(roulement, rpm)
        masque = freqs <= 1000
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        ax2.plot(freqs[masque], amp[masque], color="black", lw=0.8)
        for nom, f in fc.items():
            for k in (1, 2, 3):
                if k * f <= 1000:
                    ax2.axvline(k * f, color="purple" if nom == "BPFI" else "blue",
                                ls="--" if k > 1 else "-", alpha=0.7,
                                label=nom if k == 1 else None)
        ax2.set_xlabel("fréquence (Hz)")
        ax2.set_ylabel("amplitude")
        ax2.legend(title="raie caractéristique")
        st.pyplot(fig2)

        st.write("**Détail fenêtre par fenêtre**")
        st.dataframe(table[["fenetre"] + FEATURES + ["prediction"]])
else:
    st.info("Envoyez un fichier `.mat` du banc CWRU pour lancer l'analyse "
            "(ex. un fichier du cache `data/cwru_cache/`, comme `12kDE_IR007_L0__105.mat`).")