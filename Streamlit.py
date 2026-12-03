# Streamlit FAULT VIBRATION 
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import sys
def trouver_racine(depart=Path(__file__).resolve()):
    for parent in (depart, *depart.parents):
        if (parent / "Sources" / "__init__.py").is_file():
            return parent
    raise FileNotFoundError("Dossier 'Sources/' introuvable : place app.py à la racine du dépôt.")

RACINE = trouver_racine()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

# st.set_page_config(layout="wide")
st.set_page_config(page_title="Détection de défauts de roulement — CWRU", layout="wide")

# st.title("Projet : Détection de défauts roulement")
st.sidebar.title("Sommaire")

pages=["1.  Introduction projet", 
       "2.  Présentation du contexte",
       "3.	Analyse Exploratoire", 
       "4.	Pseudo Réplicat : un piège ?",
       "5.	Choix du modèle Machine Learning",
       "6.	Prédition avec random forest", 
       "7.	Conclusion", 
       "8.  Annexes"]

page=st.sidebar.radio("Aller vers", pages)


Tabulation_text = [1, 20]


##############################################################################################################################
#################################################### Définition des pages ####################################################
##############################################################################################################################

# Page Presentation projet 
if page == pages[0] : 
    st.write(f"## {pages[0]}")
    # Crée une marge à gauche
    col_marge, col_contenu = st.columns(Tabulation_text)
    with col_contenu:
        st.write(":blue[VIBRATION FAULT DETECTION]")
        st.write(":blue[Detection de dysfonctionnements de roulements à l'aide de signaux vibratoires]")        
    
    
    st.write("### Equipe Projet ")
    # Crée une marge à gauche 
    col_marge, col_contenu = st.columns(Tabulation_text)
    with col_contenu:
        st.write(":blue[Robin GRIVET]")
        st.write(":blue[Mourad MELLAL]")
        st.write(":blue[Blaise BOUTOLLEAU]")
    
    st.write("### Formation Liora : data scientist")
    # Crée une marge à gauche
    col_marge, col_contenu = st.columns(Tabulation_text)
    with col_contenu:
        st.write(":blue[Bootcamp septembre 2026]")

    st.write("### Soutenance Projet")
    # Crée une marge à gauche
    col_marge, col_contenu = st.columns(Tabulation_text)
    with col_contenu:
        st.write(":blue[8 decembre 2026]")
    





if page == pages[1] : 
    st.write(f"## {pages[1]}")       
    st.write("### 2.1 Objectifs :")
        
    col_marge, col_texte = st.columns(Tabulation_text)

    with col_texte:
        data = {
        "Objectifs": ["O1", "O2", "O3"],
        "Cible": [
            "Détection : \n sain / défectueux",
            "Localisation (defaut) : \nSain / IR (bague interne) / B (bille) / OR (bague externe) \n 4 classes",
            "Localisation × diamètre  \nSain / IR / B / OR — 0,000 (sain) et 0,007_0,014_0,021 \n 10 classes",
        ],
        "Intérêt": [
            (
                "Cas d'usage industriel principal: \n« pas de dégradation » / «"
                " dégradation », \nsuivi par:\n  * les défauts manqués \n  * les fausses"
                " alertes"
            ),
            (
                "Caractériser la position du défaut, \n pour une interprétation plus"
                " fine par l'exploitant"
            ),
            'Approche de la sévérité \n (diamètres 0,007", 0,014", 0,021")',
        ],
        }   
        # Utilise le même dictionnaire `data` que l'option 2
        df = pd.DataFrame(data)
        
        # Remplace chaque saut de ligne \n par une balise HTML <br>
        df_html = df.replace(r"\n", "<br>", regex=True)

        # Génère un tableau HTML propre sans la colonne d'index (0, 1, 2)
        st.markdown(
            "<style>th { text-align: center !important; vertical-align: middle !important; }</style>"
            + df_html.to_html(index=False, escape=False),
            unsafe_allow_html=True,
        )
  
    st.write("### 2.2 Plan d’expérience (banc d’essai)") 
    
    # Indentation du texte de présentation via une colonne de marge
    col_marge, col_texte = st.columns(Tabulation_text)

    with col_texte:
        st.markdown("""
        Le jeu de données **:blue[CWRU]** (*Case Western Reserve University*) repose sur un banc d'essai composé d'un **moteur électrique de 2 CV**, d'un capteur de couple et d'un dynamomètre. 
        
        Un roulement sain sans défauts  :
        * :orange[**Sain**] :                               1 roulement
        
        Des défauts calibrés de différents diamètres (**0,007, 0,014 et 0,021 pouce**) sont créés par électro-érosion sur les roulements :
        * :orange[**Bague interne**]    (*Inner Race*) :    3 roulements
        * :orange[**Bague externe**]    (*Outer Race*) :    3 roulements
        * :orange[**Bille**]            (*Ball*) :          3 roulements
        
        Les signaux vibratoires sont enregistrés via des accéléromètres à **:green[12 kHz]** (120 000 valeurs sur 10s) et **:green[48 kHz]** sous quatre niveaux de charge moteur différents (**0 à 3 CV**).
        """)

        
        st.caption(
            "**Tableau 1 :** Nombre de fichiers du catalogue CWRU par source et type de"
            " défaut."
        )

        data = {
            "Source": ["Normal", "12kDE", "48kDE", "12kFE"],
            "Sain": [4,0,0,0],
            "Bague int. (IR)":[0,16,12,12],
            "Bille (B)":[0,16,12,12],
            "Bague ext. (OR)":[0,28,28,21]
        }

        df = pd.DataFrame(data)

        # Remplace les éventuels \n par <br> et aligne les colonnes numériques à droite
        df_html = df.replace(r"\n", "<br>", regex=True)

        styler = df_html.style.hide(axis="index").set_properties(
            subset=["Sain", "Bague int. (IR)", "Bille (B)", "Bague ext. (OR)"],
            **{"text-align": "right"},
        )

        st.markdown(
            styler.to_html(escape=False),
            unsafe_allow_html=True,
        )

        st.markdown("""
        Chaque fichier `.mat` contient plusieurs canaux : `*_DE_time` (accéléromètre côté moteur, *Drive End*), `*_FE_time` (côté ventilateur, *Fan End*), `*_BA_time` (base) et `*RPM` (vitesse mesurée au démarrage).
        """)   
        
        # Depuis un fichier local (placé dans le même dossier que votre script)
        # Construit le chemin vers l'image (remonte d'un dossier puis va dans 'images')

        chemin_image = RACINE / "images" / "SchemasBancTestCRWU.png"
        st.image(str(chemin_image), caption="Schemas Banc Test CRWU", width=600)
        
        chemin_image = RACINE / "images" / "ListeDefautsRoulements.png"
        st.image(str(chemin_image), caption="Defauts Roulements", width=600)
        
        
        
    


if page == pages[2] : 
    st.write(f"## {pages[2]}")
    st.write("### Donnees Signal Brut  ")
    st.write("### Les indicateurs ")
    





if page == pages[3] : 
    st.write(f"## {pages[3]}")
    st.write("### Pseudo réplicat : un piège ?  ")







if page == pages[4] :
    st.write(f"## {pages[4]}")
    
    st.write("## Pourquoi le choix de Random Forest en modèle? ")
    
    st.write("### Selection de Random Forest parmi les modèles de Machines Learning ")
    
    col_marge, col_texte = st.columns(Tabulation_text)
    with col_texte:
        
        st.write(":blue[5 modèles de Machine Learning ont été testés  avec une grille d'hyperparamètres]")

    col_marge, col_texte = st.columns([4, 12])
    with col_texte:    
        st.markdown("""
        **:blue[Regression Logistique]**, \\
        **:blue[Random Forest]**, \\
        **:blue[SVM RBF]**, \\
        **:blue[KNN]**, \\
        **:blue[Gradient Boosting]**
        """)
    
    
    col_marge, col_texte = st.columns(Tabulation_text)
    with col_texte:        
        st.write(":blue[Synthèse des prédictions sur FE (Comparaison des modèles)]**")
    
    col_marge, col_texte = st.columns([4, 12])
    with col_texte:   
        st.write(":blue[Les 5 modèles ont été testé sur 4 combinaisons : ]")
        st.write(":blue[defaut /classe        &      Indicateurs Temporels / Spectraux  ]")
        
    data = {
        "Cible": ["defaut", "defaut","defaut","defaut","classe","classe","classe","classe",],
        "Variables": ["Temporels","Temporels","Temp. + spectraux","Temp. + spectraux","Temporels","Temporels","Temp. + spectraux","Temp. + spectraux",],
        "Modèle": [
            "SVM RBF",
            "Random Forest",
            "Gradient Boosting",
            "Random Forest",
            "Régression logistique",
            "Random Forest",
            "Random Forest",
            "Gradient Boosting",
        ],
        "Défauts manqués": [
            "1",
            "1",
            "0",
            "1",
            "0",
            "1",
            "2",
            "3",
        ],
        "Fausses alertes": [
            "153 (22 %)",
            "164 (23 %)",
            "67 (9,5 %)",
            "77 (10,9 %)",
            "190 (27 %)",
            "144 (20 %)",
            "59 (8,4 %)",
            "54 (7,6 %)",
        ],
        "F1 Macro": [
            "68 %",
            "60 %",
            "65 %",
            "71 %",
            "19 %",
            "17 %",
            "34 %",
            "34 %",
        ],
    }

    
    df = pd.DataFrame(data)

    # Création de deux colonnes pour aligner les menus déroulants horizontalement
    col1, col2 = st.columns(2)

    with col1:
        options_cible = ["Toutes"] + df["Cible"].unique().tolist()
        choix_cible = st.selectbox("Filtrer par Cible :", options=options_cible)

    with col2:
        options_variables = ["Toutes"] + df["Variables"].unique().tolist()
        choix_variables = st.selectbox(
            "Filtrer par Groupe Indicateurs:", options=options_variables
        )

    # Application des filtres sur les lignes
    df_filtre = df.copy()

    if choix_cible != "Toutes":
        df_filtre = df_filtre[df_filtre["Cible"] == choix_cible]

    if choix_variables != "Toutes":
        df_filtre = df_filtre[df_filtre["Variables"] == choix_variables]

    # Rendu HTML identique à votre code d'origine
    df_html = df_filtre.replace(r"\n", "<br>", regex=True)

    styler = df_html.style.hide(axis="index").set_properties(
        subset=["Défauts manqués", "Fausses alertes", "F1 Macro"],
        **{"text-align": "left"},
    )

    st.markdown(
        styler.to_html(escape=False),
        unsafe_allow_html=True,
    )
    
    
    
    st.write(":blue[Commentaires selection Machine Learning]")

    st.markdown("""
       :blue[**Modèle recommandé** : Random Forest offre le meilleur compromis : 0 à 1 défaut manqué et environ 10 % de fausses alertes sur FE.]
    """)
    
    
    st.write("## Comparaison Deep Learning et Machines Learning ")    
    

            
    data = {
        "Objectif": ["O1", "O2", "O3"],
        "Cible": [
            "Détection : \n sain / défectueux",
            "Localisation (defaut) : \nSain / IR (bague interne) / B (bille) / OR (bague externe) \n 4 classes",
            "Localisation × diamètre  \nSain / IR / B / OR — 0,000 (sain) et 0,007_0,014_0,021 \n 10 classes",
        ],
        "Machine Learning \n Random Forest": [
            "Bon ","Bon",
            "Faible \n jeu de données insuffisant",
        ],
        "Deep Learning \n CNN 1D": [
                "Bon ","Bon",
                "Faible \n jeu de données insuffisant",
        ],
        "Deep Lerning \n AUTOENCODER": [
                "Bon ","Non applicable",
                "Non applicable",
        ],
        }   
        # Utilise le même dictionnaire `data` que l'option 2
    df = pd.DataFrame(data)
        
    # Remplace chaque saut de ligne \n par une balise HTML <br>
    df_html = df.replace(r"\n", "<br>", regex=True)

    df_html.columns = [col.replace("\n", "<br>") for col in df_html.columns]


    
    # Génère un tableau HTML propre sans la colonne d'index (0, 1, 2)
    st.markdown(
        "<style>th { text-align: center !important; vertical-align: middle !important; }</style>"
        + df_html.to_html(index=False, escape=False),
        unsafe_allow_html=True,
    )
    
    st.write(":blue[Pour le choix du modèle, le modèle le plus simple et efficace a été retenu: Random Forest.]")
    st.write(":blue[L'auto-encoder ne couvrant pas toutes les tâches a été écarté.]")
    st.write(":blue[Le Deep Learning a été écarté car il ne surpasse pas les résultats de Random Forest, il est moins facile à interpreter et plus gourmand en ressources]")    
        
        

        






    
if page == pages[5] : 
    st.write(f"## {pages[5]}")

    from scipy.io import loadmat          # noqa: E402
    import joblib                         # noqa: E402

    from Sources import features, indicateurs, signaux   # noqa: E402

    FEATURES = indicateurs.COLONNES_TEMPORELS + indicateurs.COLONNES_Mourad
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
    st.title("Détection des défauts de roulement")
    # st.markdown("<h1 style='text-align: center;'>Détection et diagnostic des défauts de roulement</h1>", unsafe_allow_html=True)
    st.caption("Banc d'essai CWRU — Random Forest sur 9 indicateurs vibratoires par fenêtre de 0,2 s "
            "(modèle entraîné sur le capteur DE, charges 0-2 HP).")

    # st.divider()
    st.markdown("# ⚙️ Input")

    # fichier = st.file_uploader("Fichier `.mat` CWRU (12 kHz)", type=["mat"])
    defaut = None
    col1, col2, col3 , col4, col5 = st.columns([3,4,1,2,2])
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
        col6, col7 = st.columns([1, 15])
        with col7:
        # Avertissement UNIQUEMENT si canal DE (domaine d'entraînement) et charge L0/L1/L2
            if canal == "DE" and charge in (0, 1, 2):
                st.warning(f"⚠️ Canal DE à charge {charge} HP (L{charge}) : ce fichier fait partie du "
                            "**jeu d'entraînement** du modèle (DE, charges 0-2). Le diagnostic est donc"
                            "optimiste.")
            elif canal == "DE" and charge == 3:
                st.info(f"✅ Canal DE à charge 3 HP (L3) : hors domaine d'entraînenement, "
                        "c'est le **vrai test** du modèle (extrapolation en charge).")
            elif canal == "FE":
                st.info(f"ℹ️ Canal FE : roulement **inconnu** "
                        "— on évalue la **généralisation** du modèle "
                        "à un nouveau roulement.")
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
 
    
    







if page == pages[6] :
    st.write(f"## {pages[6]}")
    st.write(f"### Conclusion du projet")










if page == pages[7] :
    st.write(f"## {pages[7]}")

    st.write("### Tableau comparatif des modèles de Machine Learning et Deep Learning")
    html_table = """
    <style>
        .comp-table {
            width: 100%;
            border-collapse: collapse;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            font-size: 13.5px;
            color: #1f2937;
            margin-bottom: 1.5rem;
        }
        .comp-table th, .comp-table td {
            border: 1px solid #cbd5e1;
            padding: 8px 10px;
            vertical-align: middle;
            line-height: 1.35;
        }
        /* En-têtes */
        .th-top {
            background-color: #d9e2ec;
            color: #102a43;
            font-weight: 700;
            text-align: center;
        }
        .th-sub {
            background-color: #2b547e;
            color: #ffffff;
            font-weight: 700;
            text-align: center;
        }
        .th-model {
            background-color: #e6ecf5;
            color: #102a43;
            text-align: center;
            vertical-align: top;
        }
        .th-criteres {
            background-color: #1b365d;
            color: #ffffff;
            font-weight: 700;
            text-align: center;
            font-size: 14.5px;
        }
        /* Sections intermédiaires */
        .sec-row {
            background-color: #c6d9f1;
            color: #1f497d;
            font-weight: 700;
            font-style: italic;
            text-align: left;
        }
        /* Colonne Critères */
        .crit-col {
            background-color: #ffffff;
            text-align: left;
            width: 24%;
        }
        .crit-bold {
            font-weight: 700;
        }
        .crit-sub {
            font-weight: 700;
            font-size: 12.5px;
        }
        /* Couleurs des cellules de résultats */
        .bg-green {
            background-color: #eaf4e7;
            text-align: center;
        }
        .bg-green-left {
            background-color: #eaf4e7;
            text-align: left;
        }
        .bg-red {
            background-color: #fbeaea;
            text-align: center;
        }
        .bg-red-left {
            background-color: #fbeaea;
            text-align: left;
        }
        .bg-gray {
            background-color: #f3f4f6;
            text-align: center;
        }
        .bg-white-left {
            background-color: #ffffff;
            text-align: left;
        }
        .small-note {
            font-size: 11.5px;
            font-weight: 400;
            display: block;
            margin-top: 3px;
        }
    </style>

    <table class="comp-table">
        <thead>
            <tr>
                <th style="border: none; background: transparent;"></th>
                <th colspan="3" class="th-top">Modèles</th>
            </tr>
            <tr>
                <th style="border: none; background: transparent;"></th>
                <th class="th-sub" style="width: 25%;">Machine Learning</th>
                <th colspan="2" class="th-sub" style="width: 51%;">Deep Learning</th>
            </tr>
            <tr>
                <th class="th-criteres">Critères</th>
                <th class="th-model">
                    <b>Random Forest</b>
                    <span class="small-note">(également testés :<br>régression logistique, k-NN,<br>SVM à noyau RBF, Gradient Boosting)</span>
                </th>
                <th class="th-model" style="width: 25.5%;">
                    <b>Réseau de neurones convolutif<br>1D (CNN)</b>
                </th>
                <th class="th-model" style="width: 25.5%;">
                    <b>Auto-encodeur<br>convolutif (Conv1D-AE)</b>
                </th>
            </tr>
        </thead>
        <tbody>
            <!-- SECTION 1 -->
            <tr>
                <td colspan="4" class="sec-row">1. Évaluation des tâches</td>
            </tr>
            <tr>
                <td class="crit-col"><span class="crit-bold">Détection</span><br><span class="crit-sub">sain / défectueux</span></td>
                <td class="bg-green"><b>Bon</b></td>
                <td class="bg-green"><b>Bon</b></td>
                <td class="bg-green"><b>Bon</b></td>
            </tr>
            <tr>
                <td class="crit-col"><span class="crit-bold">Localisation (defaut)</span><br><span class="crit-sub">Sain / IR / B / OR — 4 classes</span></td>
                <td class="bg-green"><b>Bon</b></td>
                <td class="bg-green"><b>Bon</b></td>
                <td class="bg-gray">Non applicable</td>
            </tr>
            <tr>
                <td class="crit-col"><span class="crit-bold">Sévérité : diamètre (classe)</span><br><span class="crit-sub">10 classes</span></td>
                <td class="bg-red"><b>Faible</b><br>(jeu de données insuffisant)</td>
                <td class="bg-red"><b>Faible</b><br>(jeu de données insuffisant)</td>
                <td class="bg-gray">Non applicable</td>
            </tr>
            <tr>
                <td class="crit-col"><span class="crit-bold">Couverture des tâches</span></td>
                <td class="bg-green">+ Couvre l'ensemble des tâches</td>
                <td class="bg-green">+ Couvre l'ensemble des tâches</td>
                <td class="bg-white-left">– Pas de prédiction du type de défaut ni de la sévérité</td>
            </tr>
            <tr>
                <td class="crit-col"><span class="crit-bold">Performance obtenue</span></td>
                <td class="bg-green">+ Résultats satisfaisants<br>dans un contexte maîtrisé (CWRU)</td>
                <td class="bg-red">– Ne surpasse pas Machine Learning<br>(jeu de test CWRU)</td>
                <td class="bg-green">+ Résultats satisfaisants<br>dans des contextes variés</td>
            </tr>

            
        </tbody>
    </table>
    """

    st.markdown(html_table, unsafe_allow_html=True)
        
    html_table_sec2 = """
    <style>
        .comp-table-2 {
            width: 100%;
            border-collapse: collapse;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            font-size: 13.5px;
            color: #1f2937;
            margin-bottom: 1.5rem;
        }
        .comp-table-2 th, .comp-table-2 td {
            border: 1px solid #cbd5e1;
            padding: 8px 10px;
            vertical-align: middle;
            line-height: 1.35;
        }
        .th-model-2 {
            background-color: #d9e2ec;
            color: #102a43;
            text-align: center;
            vertical-align: top;
            font-weight: 700;
        }
        .th-criteres-2 {
            background-color: #1b365d;
            color: #ffffff;
            font-weight: 700;
            text-align: center;
            font-size: 14.5px;
        }
        .sec-row-2 {
            background-color: #c6d9f1;
            color: #1f497d;
            font-weight: 700;
            font-style: italic;
            text-align: left;
        }
        .crit-col-2 {
            background-color: #ffffff;
            text-align: left;
            font-weight: 700;
            width: 24%;
        }
        .bg-green-left {
            background-color: #eaf4e7;
            text-align: left;
        }
        .bg-red-left {
            background-color: #fbeaea;
            text-align: left;
        }
        .small-note-2 {
            font-size: 11.5px;
            font-weight: 400;
            display: block;
            margin-top: 3px;
        }
    </style>

    <table class="comp-table-2">
        <thead>
            <tr>
                <th style="border: none; background: transparent;"></th>
                <th class="th-model-2" style="width: 25%;">
                    Random Forest
                    <span class="small-note-2">(également testés :<br>régression logistique, k-NN,<br>SVM à noyau RBF, Gradient Boosting)</span>
                </th>
                <th class="th-model-2" style="width: 25.5%;">
                    Réseau de neurones convolutif<br>1D (CNN)
                </th>
                <th class="th-model-2" style="width: 25.5%;">
                    Auto-encodeur<br>convolutif (Conv1D-AE)
                </th>
            </tr>
            <tr>
                <th class="th-criteres-2">Critères</th>
                <th colspan="3" style="background-color: #e6ecf5; border-bottom: none;"></th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td colspan="4" class="sec-row-2">2. Avantages et limites (cadre projet CWRU)</td>
            </tr>
            <tr>
                <td class="crit-col-2">Préparation des données</td>
                <td class="bg-red-left">– Dépend de la qualité des indicateurs (choix et calcul manuels)</td>
                <td class="bg-green-left">+ Pas de calcul d'indicateurs : apprend directement sur signal brut</td>
                <td class="bg-green-left">+ Pas de calcul d'indicateurs</td>
            </tr>
            <tr>
                <td class="crit-col-2">Mise en place et optimisation</td>
                <td class="bg-green-left">+ Facile à mettre en place et à optimiser</td>
                <td class="bg-red-left">– Complexe à optimiser et à maîtriser</td>
                <td class="bg-red-left">– Complexe à optimiser et à maîtriser</td>
            </tr>
            <tr>
                <td class="crit-col-2">Temps (coût) d'entraînement</td>
                <td class="bg-green-left">+ Faible</td>
                <td class="bg-red-left">– Temps de calcul plus long</td>
                <td class="bg-red-left">– Temps d'entraînement élevé</td>
            </tr>
            <tr>
                <td class="crit-col-2">Sensibilité aux conditions de fonctionnement</td>
                <td class="bg-red-left">– Sensible aux variations de conditions : vitesse de rotation, charge, fréquence d'échantillonnage</td>
                <td class="bg-green-left">+ Peu sensible aux variations de conditions</td>
                <td class="bg-green-left">+ Peu sensible aux variations de conditions</td>
            </tr>
            <tr>
                <td class="crit-col-2">Interprétabilité</td>
                <td class="bg-green-left">+ Facile à interpréter (indicateurs physiques)</td>
                <td class="bg-red-left">– Difficile à interpréter</td>
                <td class="bg-red-left">– Difficile à interpréter</td>
            </tr>
        </tbody>
    </table>
    """

    st.markdown(html_table_sec2, unsafe_allow_html=True)