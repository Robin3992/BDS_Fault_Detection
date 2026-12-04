

# Streamlit FAULT VIBRATION 

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


st.set_page_config(layout="wide")




# Creation des pages Streamlit

st.title("Projet: VIBRATION FAULT DETECTION")


st.sidebar.title("Sommaire")
pages=["PROJET", "1 Présentation projet", "2.	Analyse Exploratoire", "3.	Pseudo Réplicat : un piège ?","4.	Choix du modèle Machine Learning","Conclusion", "Annexes"]

page=st.sidebar.radio("Aller vers", pages)

# Récupère le dossier exact où se trouve Streamlit_Vibration.py
dossier_script = Path(__file__).parent



# Page Presentation projet 
if page == pages[0] : 
    st.write("## PROJET")
    # Crée une marge à gauche
    col_marge, col_contenu = st.columns([2, 14])
    with col_contenu:
        st.write(":blue[VIBRATION FAULT DETECTION]")
        st.write(":blue[Detection de dysfonctionnements de roulements à l'aide de signaux vibratoires]")        
    
    
    st.write("### Equipe Projet ")
    # Crée une marge à gauche 
    col_marge, col_contenu = st.columns([2, 14])
    with col_contenu:
        st.write(":blue[Robin GRIVET]")
        st.write(":blue[Mourad MELLAL]")
        st.write(":blue[Blaise BOUTOLLEAU]")
    
    st.write("### Formation Liora: DATA SCIENTIST")
    # Crée une marge à gauche
    col_marge, col_contenu = st.columns([2, 14])
    with col_contenu:
        st.write(":blue[Bootcamp septembre 2026]")

    st.write("### Soutenance Projet")
    # Crée une marge à gauche
    col_marge, col_contenu = st.columns([2, 14])
    with col_contenu:
        st.write(":blue[8 decembre 2026]")
    
if page == pages[1] : 
    st.write("## Présentation Projet")   
    
    
        
    st.write("### Objectifs:")
        
    col_marge, col_texte = st.columns([2, 14])

    with col_texte:
        data = {
        "Objectif": ["O1", "O2", "O3"],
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


    
    
    
    
    
    
    
        
    st.write("### Plan d’expérience (banc d’essai)") 
    
    # Indentation du texte de présentation via une colonne de marge
    col_marge, col_texte = st.columns([2, 14])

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
        chemin_image = dossier_script.parent / "images" / "SchemasBancTestCRWU.png"
        st.image(str(chemin_image), caption="Schemas Banc Test CRWU", width=600)
        
        chemin_image = dossier_script.parent / "images" / "ListeDefautsRoulements.png"
        st.image(str(chemin_image), caption="Defauts Roulements", width=600)
        
        
        
    


if page == pages[2] : 
    st.write("## 2.	Analyse Exploratoire ")
    st.write("### Donnees Signal Brut  ")
    st.write("### Les indicateurs ")
    



if page == pages[4] :
    
    
    st.write("## Pourquoi le choix de Random Forest en modèle? ")
    
    st.write("### Selection de Random Forest parmi les modèles de Machines Learning ")
    
    col_marge, col_texte = st.columns([2, 14])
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
    
    
    col_marge, col_texte = st.columns([2, 14])
    with col_texte:        
        st.write(":blue[Les résultats etant très bons pour DE, afin de privilégier un modèle plus robuste, nous avons pris également en compte les prédictions sur FE.]")
        st.write(":blue[Synthèse des prédictions sur FE (Comparaison des modèles)]")
        st.write(":blue[Les 5 modèles ont été testé sur 4 combinaisons : ]")        
    
    col_marge, col_texte = st.columns([4, 12])
    with col_texte:   
    
        st.write("**:blue[             Defaut      /     Classe]**")
        st.write("**:blue[ Indicateurs Temporels    /     Indicateurs Temporels + Spectraux]**")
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
        "Défauts manqués FE": [
            "1",
            "1",
            "0",
            "1",
            "0",
            "1",
            "2",
            "3",
        ],
        "Fausses alertes FE": [
            "153 (22 %)",
            "164 (23 %)",
            "67 (9,5 %)",
            "77 (10,9 %)",
            "190 (27 %)",
            "144 (20 %)",
            "59 (8,4 %)",
            "54 (7,6 %)",
        ],
        "F1 Macro FE": [
            "68 %",
            "60 %",
            "65 %",
            "71 %",
            "19 %",
            "17 %",
            "34 %",
            "34 %",
        ],
        "F1 Macro DE": [
                    "97 %",
                    "96 %",
                    "99 %",
                    "99 %",
                    "91 %",
                    "93 %",
                    "97 %",
                    "97 %",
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
        subset=["Défauts manqués FE", "Fausses alertes FE", "F1 Macro FE","F1 Macro DE"],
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
        
        
        
    
    
    
    







if page == pages[6] :
    
    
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
    
