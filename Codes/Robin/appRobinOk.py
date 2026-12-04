# -*- coding: utf-8 -*-
"""
app.py — Application Streamlit : détection et diagnostic des défauts de roulement
=================================================================================
Lancement (depuis n'importe quel dossier, le script retrouve la racine du dépôt) :

    streamlit run app.py

Principe : on envoie un fichier .mat du banc CWRU (12 kHz). L'app découpe le
signal en fenêtres de 0,2 s, calcule les 9 indicateurs retenus par le projet
(4 temporels + 5 spectraux "Mourad", même pipeline que features.construire_table_SpecMourad),
puis prédit l'état du roulement fenêtre par fenêtre avec la Random Forest entraînée
dans RandomForest.py (Sources/Fitted_models/modele_RF_trained_DE_charge_0_1_2.joblib,
cible "defaut" : Sain / IR / B / OR).

Domaine de validité du modèle : capteur DE, charges 0-2 HP (entraînement) ;
la charge 3 HP (≈1730 tr/min) est hors domaine d'entraînement (test du script).
L'app le signale si le régime du fichier uploadé correspond à la charge 3.

Note : le modèle a été entraîné sur des features standardisées. Le scaler
(entraînement) est sauvegardé AVEC le modèle dans le .joblib : l'app applique
`scaler.transform` avant `predict`. Prédire sur les features brutes serait faux
(les seuils des arbres sont exprimés en z-scores).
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
# Modèle entraîné dans RandomForest.py : canal DE, charges 0-2 HP (test = charge 3)
MODELE_RF = RACINE / "Sources" / "Fitted_models" / "modele_RF_trained_DE_charge_0_1_2.joblib"

# Régimes nominaux CWRU par charge (Sources/config.py) : pour avertir hors domaine
RPM_PAR_CHARGE = {0: 1797, 1: 1772, 2: 1750, 3: 1730}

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


def charge_estimee(rpm):
    """Charge HP la plus proche du régime mesuré (None si rpm inconnu)."""
    if rpm is None:
        return None
    return min(RPM_PAR_CHARGE, key=lambda c: abs(RPM_PAR_CHARGE[c] - rpm))

def defaut_attendu(nom_fichier):
    """Défaut attendu d'après le nom du fichier CWRU :
    '12kDE_OR007at6_L3__133.mat' -> 'OR', '12kDE_B014_L1__186.mat' -> 'B',
    '12kDE_IR007_L0__105.mat' -> 'IR', 'Normal_L0__97.mat' -> 'Sain'."""
    if "Normal" in nom_fichier:
        return "Sain"
    for d in ("IR", "OR", "B"):
        if f"_{d}" in nom_fichier:
            return d
    return None

def canal_par_defaut(nom_fichier):
    """Canal du défaut d'après le nom du fichier : '12kFE_...' -> 'FE', sinon 'DE'.
    Fichiers 'Normal_Lx' (sains) : pas de défaut -> 'DE' par défaut."""
    return "FE" if "FE" in nom_fichier else "DE"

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
    bundle = joblib.load(MODELE_RF)
    return bundle["modele"], bundle["scaler"]


# --- Mise en page -----------------------------------------------------------------
st.set_page_config(page_title="Détection de défauts de roulement — CWRU", layout="wide")
# st.title("Détection des défauts de roulement")
st.markdown("<h1 style='text-align: center;'>Détection et diagnostic des défauts de roulement</h1>",
            unsafe_allow_html=True)
st.caption("Banc d'essai CWRU — Random Forest sur 9 indicateurs vibratoires par fenêtre de 0,2 s "
           "(modèle entraîné sur le capteur DE, charges 0-2 HP).")

# st.divider()
st.markdown("# ⚙️ Input")

# fichier = st.file_uploader("Fichier `.mat` CWRU (12 kHz)", type=["mat"])
defaut = None
col1, col2, col3 , col4, col5 = st.columns([3,4,2,2,2])
with col1:
    fichier = st.file_uploader("Fichier `.mat` CWRU (12 kHz)", type=["mat"])
with col2:
    if fichier is not None:
        defaut = defaut_attendu(fichier.name)
        if defaut is not None:
            st.metric("Défaut attendu", LIBELLES.get(defaut, defaut))   # ex. "Défaut de bille (B)" en grand
with col3:
    if fichier is not None:
        signaux_dispo, rpm_mesure = lire_mat(fichier)
        charge = charge_estimee(rpm_mesure)
        canaux_dispo = [c for c in ("DE", "FE") if c in signaux_dispo]
        canal_defaut = canal_par_defaut(fichier.name)          # ex. 12kFE_... -> "FE", Normal -> "DE"
        index_defaut = canaux_dispo.index(canal_defaut) if canal_defaut in canaux_dispo else 0
        canal = col3.radio("Capteur (canal)", canaux_dispo, horizontal=True, index=index_defaut)
        roulement = canal   # géométrie des fréquences = capteur
with col4:
    if fichier is not None:
        fs = col4.number_input("Fréquence d'échantillonnage (Hz)", min_value=1000, value=12000, step=1000)
with col5:
    if fichier is not None:
        signaux_dispo, rpm_mesure = lire_mat(fichier)
        rpm = col5.number_input("Vitesse de rotation (tr/min)", min_value=1.0,
                               value=float(rpm_mesure or 1797), step=1.0)  
        
if fichier is not None:
    col6, col7 = st.columns([1, 18])
    with col7:
    # Avertissement UNIQUEMENT si canal DE (domaine d'entraînement) et charge L0/L1/L2
        if canal == "DE" and charge in (0, 1, 2):
            st.warning(f"⚠️ Canal DE + charge {charge} HP (L{charge}) : ce fichier fait partie du "
                        "**jeu d'entraînement** du modèle (DE, charges 0-2). Le diagnostic est "
                        "optimiste.")
        elif canal == "DE" and charge == 3:
            st.info(f"✅ Canal DE + charge 3 HP (L3) : hors domaine en charge — "
                    "c'est le **vrai test** du modèle (extrapolation en charge).")
        elif canal == "FE":
            st.info(f"ℹ️ Canal FE + charge estimée {charge} HP : capteur **inconnu** "
                    "(entraînement sur DE uniquement) — on évalue la **généralisation** du modèle "
                    "à un nouveau roulement. Pas de fuite (aucun fichier FE en entraînement).")
    with col6:
        Go_Analyse = st.button("Analyser", type="primary")
    
    if Go_Analyse:
        x = signaux_dispo[canal]
        with st.spinner("Calcul des indicateurs (fenêtres de 0,2 s)..."):
            table = table_fenetres(x, fs, rpm, roulement)

        rf, scaler = charger_modele()
        X = scaler.transform(table[FEATURES])     # INDISPENSABLE : mêmes stats que l'entraînement
        table["prediction"] = rf.predict(X)
        proba = pd.DataFrame(rf.predict_proba(X),
                             columns=[LIBELLES.get(c, c) for c in rf.classes_])

        comptes = table["prediction"].value_counts()
        diagnostic = comptes.index[0]
        confiance = proba[LIBELLES.get(diagnostic, diagnostic)].mean()

        st.divider()
        st.markdown("# 📊 Résultats")

    

        # st.subheader("Résultat")
        with st.container(border=True):
            # st.markdown("**🎯 KPIs principaux**")
            m1, m2, m3 = st.columns(3)
            m1.metric("Diagnostic (par vote majoritaire)", LIBELLES.get(diagnostic, diagnostic))
            m2.metric("Fenêtres de cette classe", f"{comptes.iloc[0]} / {len(table)}")
            m3.metric("Probabilité moyenne", f"{confiance:.0%}")

        if defaut is not None:
            if diagnostic == defaut:
                st.success(f"✅ La prédiction correspond au défaut attendu.")
            else:
                st.error(f"❌ La prédiction ({LIBELLES.get(diagnostic, diagnostic)}) ne correspond pas "
                         f"au défaut attendu ({LIBELLES.get(defaut, defaut)}).")


        ORDRE_CLASSES = ["Sain", "IR", "B", "OR"]   # ordre fixe d'affichage des classes
        libelles = [LIBELLES.get(c, c) for c in ORDRE_CLASSES]
        tableau = pd.DataFrame({
            "défaut": libelles,
            "prédiction par fenêtre": comptes.reindex(ORDRE_CLASSES, fill_value=0).to_numpy(),
            "probabilité moyenne": [f"{p:.0%}" for p in proba.mean().reindex(libelles, fill_value=0.0)],
        })
        st.write("**Récapitulatif par classe**")
        st.dataframe(tableau, hide_index=True)

        with st.expander("Détail fenêtre par fenêtre", expanded=False):
            detail = table[["fenetre"] + FEATURES + ["prediction"]].copy()
            for c in proba.columns:                      # une colonne de proba par classe, après "prediction"
                detail[f"proba {c}"] = [f"{p:.0%}" for p in proba[c]]
            st.dataframe(detail, hide_index=True, use_container_width=True)
else:
    st.info("Sélectionnez un fichier `.mat` du banc CWRU pour lancer l'analyse "
            "Modèle : Random Forest entraînée sur le canal DE, charges 0-2 HP (testé en charge 3).")