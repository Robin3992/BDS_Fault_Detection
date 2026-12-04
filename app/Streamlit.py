# Streamlit FAULT VIBRATION 
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from matplotlib.lines import Line2D
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis
import time
from sklearn.tree import plot_tree
from scipy.io import loadmat          # noqa: E402
import joblib                         # noqa: E402


import sys
def trouver_racine(depart=Path(__file__).resolve()):
    for parent in (depart, *depart.parents):
        if (parent / "Sources" / "__init__.py").is_file():
            return parent
    raise FileNotFoundError("Dossier 'Sources/' introuvable : place app.py à la racine du dépôt.")

RACINE = trouver_racine()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from Sources import features, indicateurs, signaux   # noqa: E402


# st.set_page_config(layout="wide")
st.set_page_config(page_title="Détection de défauts de roulement — CWRU", layout="wide")

# Remonter en haut de la page à chaque changement de page (sommaire)
_page = st.query_params.get("page", "")
if st.session_state.get("_page") != _page:
    st.session_state["_page"] = _page
    st.markdown("<script>window.parent.scrollTo(0, 0);</script>", unsafe_allow_html=True)


# st.title("Projet : Détection de défauts roulement")
st.sidebar.title("Sommaire")

pages=["1.  Introduction projet", 
       "2.  Présentation du contexte",
       "3.	Analyse Exploratoire", 
       "4.	Pseudo Réplicat : un piège ?",
       "5.	Choix du modèle Machine Learning",
       "6.	Random Forest",
       "7.	Prédition avec random forest", 
       "8.	Conclusion"]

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
    


    # DONNEES = Path(__file__).resolve().parents[1] / "donnees"
    FS = 12000
    COEF = {"DE": {"BPFI": 5.4152, "BPFO": 3.5848, "BSF": 4.7135, "FTF": 0.39828},   # SKF 6205
            "FE": {"BPFI": 4.9469, "BPFO": 3.0530, "BSF": 3.9874, "FTF": 0.3817}}    # SKF 6203
    FREQ_DEFAUT = {"IR": "BPFI", "OR": "BPFO", "B": "BSF"}
    NOMS = {"Sain": "Sain", "IR": "Bague intérieure (IR)", "B": "Bille (B)", "OR": "Bague extérieure (OR)"}
    ROULEMENTS = {"DE": "Côté entraînement (DE)", "FE": "Côté ventilateur (FE)"}
    ORDRE = ["Sain", "IR", "B", "OR"]
    COULEURS = {"Sain": "tab:green", "IR": "tab:red", "B": "tab:orange", "OR": "tab:blue"}


    @st.cache_data
    def charger_donnees():
        fichiers = pd.read_csv(RACINE / "app" / "donnees" / "fichiers.csv", dtype={"position": "string"})
        extraits = dict(np.load(RACINE / "app" / "donnees" / "extraits_signal.npz"))
        table = pd.read_csv(RACINE / "app" / "donnees" / "indicateurs.csv", dtype={"position": "string"})
        return fichiers, extraits, table


    def plan_equilibre(df):
        """Un enregistrement par (roulement, défaut, diamètre, charge) : pour la bague extérieure,
        position 6 h de préférence, sinon 3 h, sinon 12 h (le plan FE est incomplet)."""
        priorite = df["position"].map({"6": 0, "3": 1, "12": 2}).fillna(0)
        choisis = (df.assign(_p=priorite)
                .sort_values("_p")
                .drop_duplicates(["roulement", "defaut", "diametre", "charge"])["cle"])
        return df[df["cle"].isin(set(choisis))]


    fichiers, extraits, table = charger_donnees()
    amplitude_max = max(np.abs(x).max() for x in extraits.values())

    st.title("2. Analyse exploratoire")

    # ---------------------------------------------------------------- 2.1 Signal brut
    st.header("2.1 Le signal brut")

    roulement = st.radio("Roulement (et capteur)", list(ROULEMENTS), format_func=ROULEMENTS.get,
                        horizontal=True, key="roulement_21")
    dispo = fichiers[fichiers["roulement"] == roulement]

    col1, col2, col3, col4 = st.columns(4)
    defaut = col1.selectbox("État du roulement", ORDRE, format_func=NOMS.get)
    dispo = dispo[dispo["defaut"] == defaut]
    if defaut == "Sain":
        col2.selectbox("Diamètre du défaut", ["—"], disabled=True)
    else:
        diametre = col2.selectbox("Diamètre du défaut", sorted(dispo["diametre"].unique()),
                                format_func=lambda d: f'0,{d:03d}"')
        dispo = dispo[dispo["diametre"] == diametre]
    charge = col3.selectbox("Charge (HP)", sorted(dispo["charge"].unique()))
    dispo = dispo[dispo["charge"] == charge]
    if defaut == "OR":
        positions = sorted(dispo["position"].dropna().unique(), key=int)
        position = col4.selectbox("Position du défaut", positions, format_func=lambda p: f"{p} h")
        dispo = dispo[dispo["position"] == position]
    else:
        col4.selectbox("Position du défaut", ["—"], disabled=True)

    info = dispo.iloc[0]
    x = extraits[info["cle"]]

    col5, col6 = st.columns([3, 1])
    duree = col5.slider("Durée affichée (ms)", 20, 200, 100, step=10)
    echelle_commune = col6.checkbox("Même échelle pour tous", value=True)

    n = int(duree / 1000 * FS)
    t = np.arange(n) / FS * 1000
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(t, x[:n], lw=0.7)
    ax.set_xlabel("Temps (ms)")
    ax.set_ylabel("Accélération (g)")
    if echelle_commune:
        ax.set_ylim(-amplitude_max, amplitude_max)
    if defaut != "Sain" and st.checkbox("Marquer l'intervalle attendu entre deux chocs"):
        f_def = COEF[roulement][FREQ_DEFAUT[defaut]] * info["rpm"] / 60
        periode = 1000 / f_def                                    # en ms
        debut = t[np.argmax(np.abs(x[: int(periode / 1000 * FS)]))]  # plus grand choc de la 1re période
        for k in np.arange(debut, duree, periode):
            ax.axvline(k, color="tab:red", ls=":", lw=0.8)
    ax.set_title(f"{NOMS[defaut]} — {info['fichier']} — capteur {roulement} — {info['rpm']:.0f} tr/min")
    st.pyplot(fig)
    st.caption("Accélération en g (1 g ≈ 9,81 m/s²). L'unité n'est pas documentée par le CWRU ; "
            "le g est la convention retenue dans la littérature.")
    portion = x[:n]                                   # exactement le signal affiché
    rms = np.sqrt(np.mean(portion ** 2))
    pic = np.abs(portion).max()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RMS", f"{rms:.3f} g")
    m2.metric("Pic", f"{pic:.2f} g")
    m3.metric("Facteur de crête", f"{pic / rms:.1f}")
    m4.metric("Kurtosis", f"{kurtosis(portion, fisher=False):.1f}")
    st.caption(f"Indicateurs calculés sur les {duree} ms affichées. Kurtosis : 3 pour un bruit gaussien.")

    with st.expander("Que mesurent ces indicateurs ?"):
        st.markdown(
            "- **RMS** (moyenne quadratique) : l'énergie moyenne du signal. Pour un signal centré, "
            "c'est son écart-type. Un roulement défectueux vibre davantage.\n"
            "- **Pic** : la plus forte valeur absolue atteinte. Il réagit aux chocs isolés.\n"
            "- **Facteur de crête** (pic / RMS).\n" 
            "- **kurtosis** : ils mesurent le caractère impulsionnel du signal. La kurtosis vaut 3 pour un bruit gaussien, et augmente avec les chocs."
        )

    f_rot = info["rpm"] / 60
    coefs = COEF[roulement]
    if defaut == "Sain":
        st.info("Signal faible et régulier : aucune impulsion marquée.")
    else:
        nom_f = FREQ_DEFAUT[defaut]
        f_def = coefs[nom_f] * f_rot
        st.info(f"Fréquence caractéristique {nom_f} = {f_def:.0f} Hz : "
                f"un choc attendu toutes les {1000 / f_def:.1f} ms.")

    with st.expander("Résonance et rythme : écouter la différence"):
        st.video(str(RACINE / "app" / "donnees" / "chocs_rythme_vers_son.mp4"))
        st.caption("Chaque choc fait résonner la structure vers 3 500 Hz (le timbre aigu). Quand les chocs "
                "s'accélèrent, l'oreille finit par entendre leur rythme comme un son grave : 160 chocs "
                "par seconde donnent un son de 160 Hz. Le spectre d'enveloppe mesure ce rythme.")

    if st.checkbox("Afficher le spectre d'enveloppe"):
        sos = butter(4, (2000, 5000), btype="bandpass", fs=FS, output="sos")
        env = np.abs(hilbert(sosfiltfilt(sos, x)))
        amp = np.abs(np.fft.rfft(env - env.mean())) * 2 / len(env)
        freqs = np.fft.rfftfreq(len(env), d=1 / FS)
        garde = freqs <= 600
        fig2, ax2 = plt.subplots(figsize=(11, 3))
        ax2.plot(freqs[garde], amp[garde], lw=0.8, color="black")
        for (nom_f, coef), couleur in zip(coefs.items(), ["tab:red", "tab:blue", "tab:green", "tab:purple"]):
            for k in (1, 2, 3):
                ax2.axvline(k * coef * f_rot, color=couleur, ls="--", lw=0.8,
                            label=nom_f if k == 1 else None)
        ax2.set_xlabel("Fréquence (Hz)")
        ax2.set_ylabel("Amplitude de l'enveloppe")
        ax2.legend()
        with st.expander("Comment lire ce graphique ?"):
            st.markdown(
                "1. **Filtrage** : on ne garde que la bande 2–5 kHz, où les chocs font résonner la structure.\n"
                "2. **Enveloppe** (transformée de Hilbert) : on extrait le contour du signal filtré. "
                "On garde le *rythme* des chocs et on oublie leur forme.\n"
                "3. **Transformée de Fourier** : elle décompose ce rythme en fréquences, comme un prisme "
                "décompose la lumière.\n\n"
                "Chaque type de défaut produit des chocs à une fréquence fixée par la géométrie du roulement "
                "et la vitesse de rotation : **BPFI** pour la bague intérieure, **BPFO** pour la bague "
                "extérieure, **BSF** pour la bille. Un pic sur un pointillé désigne donc l'endroit du défaut. "
                "Les deux roulements n'ayant pas la même géométrie, leurs fréquences diffèrent."
                "\n\n**Les indicateurs Env_BPFI, Env_BPFO, Env_BSF et Env_FTF** additionnent les pics "
                "de ce spectre aux trois premières harmoniques de chaque fréquence, puis divisent cette "
                "somme par le bruit de fond (la médiane du spectre entre 10 et 1 000 Hz). Ce sont des "
                "rapports signal sur bruit, sans unité : une valeur de 30 signifie que les pics dépassent "
                "30 fois le niveau de bruit."
            )
        st.pyplot(fig2)
        st.caption("Pointillés : 1re, 2e et 3e harmoniques des fréquences caractéristiques du roulement choisi. "
                "Bande filtrée avant l'enveloppe : 2–5 kHz.")

    # ---------------------------------------------------------------- 2.2 Indicateurs
    st.header("2.2 Les indicateurs")

    INDICATEURS = {
        "RMS": ("Énergie moyenne du signal", "temporel"),
        "Pic": ("Plus forte valeur absolue", "temporel"),
        "Crete": ("Pic / RMS : caractère impulsionnel", "temporel"),
        "Kurtosis": ("Présence de chocs (3 = bruit gaussien)", "temporel"),
        "RMS_bande": ("Énergie dans la bande de résonance 2–5 kHz", "spectral"),
        "Env_BPFI": ("Pics d'enveloppe à BPFI (3 harmoniques) / bruit de fond du spectre", "spectral"),
        "Env_BPFO": ("Pics d'enveloppe à BPFO (3 harmoniques) / bruit de fond du spectre", "spectral"),
        "Env_BSF": ("Pics d'enveloppe à BSF (3 harmoniques) / bruit de fond du spectre", "spectral"),
        "Env_FTF": ("Pics d'enveloppe à FTF (3 harmoniques) / bruit de fond du spectre", "spectral"),
    }
    MESSAGES = {
        "RMS": "Sépare sains et défauts, mais de justesse pour les défauts les plus faibles (B014, OR014).",
        "Pic": "Même tendance que le RMS, plus sensible aux chocs isolés.",
        "Crete": "Utile pour repérer des chocs, mais les classes se chevauchent : insuffisant seul.",
        "Kurtosis": "Proche de 3 pour le sain ; élevée pour certains défauts seulement : insuffisante seule.",
        "RMS_bande": "Le meilleur détecteur : sains et défauts sont nettement séparés.",
        "Env_BPFI": "Élevé pour les défauts de bague intérieure : il identifie l'endroit du défaut.",
        "Env_BPFO": "Élevé pour les défauts de bague extérieure, sauf OR014, très faible.",
        "Env_BSF": "Pas de signature nette pour la bille : la classe la plus difficile à reconnaître.",
        "Env_FTF": "Fréquence de la cage qui guide les billes : en théorie liée aux défauts de bille, peu discriminante ici.",
    }

    st.markdown(
        "Chaque enregistrement (environ 10 s pour un défaut, 20 s pour un sain) est **découpé en "
        "fenêtres de 0,2 s**, sur lesquelles on calcule 9 indicateurs. Une fenêtre devient ainsi une "
        "ligne de la table, et un enregistrement en donne 50 à 100."
    )
    with st.expander("Pourquoi des fenêtres de 0,2 s ?"):
        st.markdown(
            "- **Assez long pour contenir le phénomène** : 0,2 s représente environ 6 tours d'arbre, "
            "une trentaine de chocs pour un défaut de bague intérieure et une vingtaine pour la bague "
            "extérieure. Les indicateurs et le spectre d'enveloppe (résolution de 5 Hz) restent fiables.\n"
            "- **Assez court pour multiplier les exemples** : 40 enregistrements deviennent plusieurs "
            "milliers de fenêtres, ce dont les modèles ont besoin pour apprendre.\n"
            "- **Proche de l'usage industriel** : une machine surveillée est mesurée par de courtes "
            "acquisitions répétées, pas par un long enregistrement continu.\n\n"
            "Le revers : les fenêtres d'un même enregistrement se ressemblent énormément. "
            "Ce ne sont pas des observations indépendantes (partie 3)."
        )
    fig_f, ax_f = plt.subplots(figsize=(11, 2.2))
    t_1s = np.arange(len(x)) / FS
    ax_f.plot(t_1s, x, lw=0.4, color="gray")
    for k, debut in enumerate(np.arange(0, 1, 0.2)):
        ax_f.axvspan(debut, debut + 0.2, color="tab:blue", alpha=0.08 if k % 2 else 0.18)
        ax_f.text(debut + 0.1, 0.92, f"fenêtre {k + 1}", transform=ax_f.get_xaxis_transform(),
                ha="center", fontsize=8)
    ax_f.set_xlabel("Temps (s)")
    ax_f.set_ylabel("g")
    ax_f.set_title(f"1 s de signal ({info['fichier']}) découpée en 5 fenêtres de 0,2 s")
    st.pyplot(fig_f)
    with st.expander("Les 9 indicateurs calculés sur chaque fenêtre de 0,2 s"):
        st.dataframe(pd.DataFrame([(k, v[1], v[0]) for k, v in INDICATEURS.items()],
                                columns=["Indicateur", "Type", "Ce qu'il mesure"]),
                    hide_index=True)

    plan = plan_equilibre(table)

    c1, c2, c3, c4 = st.columns([2, 1.3, 1, 1])
    indicateur = c1.selectbox("Indicateur", list(INDICATEURS))
    roulement_22 = c2.radio("Roulement", list(ROULEMENTS), horizontal=True, key="roulement_22")
    par_diametre = c3.checkbox("Détailler par diamètre")
    echelle_log = c4.checkbox("Échelle log.")

    donnees = plan[plan["roulement"] == roulement_22]
    if par_diametre:
        groupes = [("Sain", 0)] + [(d, m) for d in ORDRE[1:] for m in (7, 14, 21)]
        etiquettes = ["Sain"] + [f"{d}{m:03d}" for d, m in groupes[1:]]
    else:
        groupes = [(d, None) for d in ORDRE]
        etiquettes = ORDRE
    valeurs = [donnees.loc[(donnees["defaut"] == d) & ((donnees["diametre"] == m) if m is not None else True),
                        indicateur] for d, m in groupes]

    fig3, ax3 = plt.subplots(figsize=(11, 3.5))
    boites = ax3.boxplot(valeurs, patch_artist=True, showfliers=False)
    ax3.set_xticks(range(1, len(etiquettes) + 1), etiquettes)
    for boite, (d, _) in zip(boites["boxes"], groupes):
        boite.set_facecolor(COULEURS[d])
        boite.set_alpha(0.6)
    if echelle_log:
        ax3.set_yscale("log")
    ax3.set_ylabel(indicateur)
    ax3.set_title(f"{indicateur} : {INDICATEURS[indicateur][0]} — roulement {roulement_22}")
    st.pyplot(fig3)
    if roulement_22 == "DE":
        st.info(MESSAGES[indicateur])

    # ---------------------------------------------------------------- 2.3 DE contre FE
    st.header("2.3 Deux roulements, deux signatures")
    st.write("Les mêmes défauts ont été créés sur les deux roulements. Ont-ils la même signature ?")

    c5, c6, c7 = st.columns([2, 1, 1])
    indicateur_23 = c5.selectbox("Indicateur", list(INDICATEURS), key="indicateur_23")
    par_diametre_23 = c6.checkbox("Détailler par diamètre", key="diametre_23")
    echelle_log_23 = c7.checkbox("Échelle log.", key="log_23")

    if par_diametre_23:
        groupes = [("Sain", 0)] + [(d, m) for d in ORDRE[1:] for m in (7, 14, 21)]
        etiquettes = ["Sain"] + [f"{d}{m:03d}" for d, m in groupes[1:]]
    else:
        groupes = [(d, None) for d in ORDRE]
        etiquettes = ORDRE

    fig4, ax4 = plt.subplots(figsize=(12, 3.8))
    for decalage, (roul, hachures) in zip((-0.2, 0.2), (("DE", ""), ("FE", "//"))):
        sous = plan[plan["roulement"] == roul]
        vals = [sous.loc[(sous["defaut"] == d) & ((sous["diametre"] == m) if m is not None else True),
                        indicateur_23] for d, m in groupes]
        b = ax4.boxplot(vals, positions=np.arange(1, len(groupes) + 1) + decalage, widths=0.35,
                        patch_artist=True, showfliers=False)
        for boite, (d, _) in zip(b["boxes"], groupes):
            boite.set_facecolor(COULEURS[d])
            boite.set_alpha(0.75 if roul == "DE" else 0.35)
            boite.set_hatch(hachures)
    ax4.set_xticks(range(1, len(etiquettes) + 1), etiquettes)
    if echelle_log_23:
        ax4.set_yscale("log")
    ax4.set_ylabel(indicateur_23)
    ax4.set_title(f"{indicateur_23} — à gauche : roulement DE (plein) ; à droite : roulement FE (hachuré)")
    st.pyplot(fig4)

    medianes = (plan.groupby(["defaut", "roulement"])[indicateur_23].median().unstack()
                .reindex(ORDRE).rename(columns={"DE": "Médiane DE", "FE": "Médiane FE"}))
    medianes["Rapport FE / DE"] = medianes["Médiane FE"] / medianes["Médiane DE"]
    st.dataframe(medianes.style.format("{:.3g}"))
    st.info("Un même type de défaut ne produit pas les mêmes valeurs sur les deux roulements : "
            "la géométrie, le montage et la position du capteur changent la signature. Des seuils "
            "appris sur un roulement ne se transposent donc pas tels quels à l'autre.")
    st.caption("Pour la bague extérieure côté ventilateur, le plan est incomplet : un enregistrement "
            "par diamètre et par charge est retenu, à 6 h de préférence, sinon à 3 h ou 12 h.")




if page == pages[3] : 
    st.write(f"## {pages[3]}")
    st.write("### Pseudo réplicat : un piège ?  ")




    # DONNEES = Path(__file__).resolve().parents[1] / "donnees"
    ORDRE = ["Sain", "IR", "B", "OR"]
    COULEURS = {"Sain": "tab:green", "IR": "tab:red", "B": "tab:orange", "OR": "tab:blue"}
    INDICATEURS = ["RMS", "Pic", "Crete", "Kurtosis", "RMS_bande", "Env_BPFI", "Env_BPFO", "Env_BSF", "Env_FTF"]


    @st.cache_data
    def charger_table():
        return pd.read_csv(RACINE / "app" / "donnees" / "indicateurs.csv", dtype={"position": "string"})


    def eta2(table, variable):
        """Part de la variance située entre fichiers (1 - variance intra / variance totale)."""
        moy = table.groupby("fichier")[variable].transform("mean")
        intra = ((table[variable] - moy) ** 2).sum()
        totale = ((table[variable] - table[variable].mean()) ** 2).sum()
        return 1 - intra / totale

    def decomposition(table, variable):
        """Décomposition emboîtée de la variance : type de défaut > roulement > enregistrement > fenêtre."""
        x = table[variable]
        m = x.mean()
        m_def = table.groupby("defaut")[variable].transform("mean")
        m_roul = table.groupby(["defaut", "diametre"])[variable].transform("mean")
        m_fich = table.groupby("cle")[variable].transform("mean")
        sc = {"Type de défaut": ((m_def - m) ** 2).sum(),
            "Roulement (diamètre), à type de défaut fixé": ((m_roul - m_def) ** 2).sum(),
            "Charge, à roulement fixé": ((m_fich - m_roul) ** 2).sum(),
            "Fenêtres d'un même enregistrement": ((x - m_fich) ** 2).sum()}
        total = sum(sc.values())
        return pd.Series({k: 100 * v / total for k, v in sc.items()})

    def plan_equilibre(df):
        """Un enregistrement par (défaut, diamètre, charge) : pour la bague extérieure côté FE,
        position 6 h de préférence, sinon 3 h, sinon 12 h."""
        priorite = df["position"].map({"6": 0, "3": 1, "12": 2}).fillna(0)
        choisis = (df.assign(_p=priorite).sort_values("_p")
                .drop_duplicates(["roulement", "defaut", "diametre", "charge"])["cle"])
        return df[df["cle"].isin(set(choisis))]


    toutes = charger_table()

    st.title("3. Pseudo-réplicats : un piège ?")

    roulement_3 = st.radio("Roulement étudié (sections 3.1 à 3.3)", ["DE", "FE"], horizontal=True,
                        format_func={"DE": "Côté entraînement (DE)", "FE": "Côté ventilateur (FE)"}.get,
                        key="roulement_3")
    table = plan_equilibre(toutes[toutes["roulement"] == roulement_3])
    if roulement_3 == "FE":
        st.caption("Côté ventilateur, le défaut de bague extérieure n'existe pas à la même position pour "
                "tous les diamètres et toutes les charges : un enregistrement par diamètre et par charge "
                "est retenu (6 h de préférence, sinon 3 h ou 12 h). Pour la bague extérieure, un "
                "« roulement » peut donc regrouper des positions différentes.")

    # ---------------------------------------------------------------- 3.1
    st.header("3.1 Des fenêtres presque identiques")

    indicateur = st.selectbox("Indicateur", INDICATEURS, index=0)

    echelle_log_31 = st.checkbox("Échelle logarithmique", key="log_31")

    enregistrements = (table[["cle", "defaut", "diametre", "charge"]].drop_duplicates()
                    .assign(rang=lambda d: d["defaut"].map({c: i for i, c in enumerate(ORDRE)}))
                    .sort_values(["rang", "diametre", "charge"]).reset_index(drop=True))
    position = {c: i for i, c in enumerate(enregistrements["cle"])}
    enregistrements["pos"] = enregistrements.index
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(12, 4.5))
    for defaut in ORDRE:                                         # les fenêtres
        sous = table[table["defaut"] == defaut]
        x = sous["cle"].map(position) + rng.uniform(-0.25, 0.25, len(sous))
        ax.scatter(x, sous[indicateur], s=3, alpha=0.35, color=COULEURS[defaut])

    moy_fich = table.groupby("cle")[indicateur].mean()
    for cle, p in position.items():                              # moyenne de chaque enregistrement
        ax.hlines(moy_fich[cle], p - 0.35, p + 0.35, color="black", lw=1.2)

    for (defaut, diametre), grp in enregistrements.groupby(["defaut", "diametre"]):   # chaque roulement
        m = table.loc[(table["defaut"] == defaut) & (table["diametre"] == diametre), indicateur].mean()
        ax.hlines(m, grp["pos"].min() - 0.45, grp["pos"].max() + 0.45, color="tab:purple", lw=2)
        ax.axvline(grp["pos"].max() + 0.5, color="lightgray", lw=0.6)

    for defaut, grp in enregistrements.groupby("defaut"):        # chaque type de défaut
        m = table.loc[table["defaut"] == defaut, indicateur].mean()
        ax.hlines(m, grp["pos"].min() - 0.5, grp["pos"].max() + 0.5, color=COULEURS[defaut],
                lw=2.5, ls="--")
        ax.axvline(grp["pos"].max() + 0.5, color="gray", lw=1.2)

    ax.axhline(table[indicateur].mean(), color="gray", ls=":", lw=1)   # moyenne générale

    # axe horizontal à trois niveaux : charge, diamètre, type de défaut
    ax.set_xticks(enregistrements["pos"], [f"L{c}" for c in enregistrements["charge"]], fontsize=7)
    ax.set_xlim(-0.6, len(enregistrements) - 0.4)
    for (defaut, diametre), grp in enregistrements.groupby(["defaut", "diametre"]):
        if defaut != "Sain":
            ax.text(grp["pos"].mean(), -0.09, f'0,{diametre:03d}"', transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8)
    for defaut, grp in enregistrements.groupby("defaut"):
        ax.text(grp["pos"].mean(), -0.17, defaut, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=10, fontweight="bold", color=COULEURS[defaut])

    ax.legend(handles=[Line2D([], [], color="black", lw=1.2, label="Moyenne de l'enregistrement"),
                    Line2D([], [], color="tab:purple", lw=2, label="Moyenne du roulement"),
                    Line2D([], [], color="gray", lw=2.5, ls="--", label="Moyenne du type de défaut"),
                    Line2D([], [], color="gray", lw=1, ls=":", label="Moyenne générale")],
            fontsize=8, loc="upper left", ncols=2)
    if echelle_log_31:
        ax.set_yscale("log")
    ax.set_ylabel(indicateur)
    ax.set_title(f"{indicateur} : fenêtres (points) et moyennes à chaque niveau")
    fig.subplots_adjust(bottom=0.2)
    st.pyplot(fig)

    parts = decomposition(table, indicateur)

    fig_v, ax_v = plt.subplots(figsize=(9, 2.4))
    barres = ax_v.barh(parts.index[::-1], parts.values[::-1],
                    color=["tab:gray", "tab:purple", "tab:blue", "tab:green"])
    ax_v.bar_label(barres, fmt="%.1f %%", padding=3)
    ax_v.set_xlim(0, 110)
    ax_v.set_xlabel("Part de la variance totale (%)")
    ax_v.set_title(f"Décomposition de la variance de {indicateur}")
    st.pyplot(fig_v)

    st.info(f"Seulement **{parts.iloc[-1]:.1f} %** de la variance se situe entre les fenêtres d'un même "
            "enregistrement : une fenêtre de plus n'apporte presque aucune information nouvelle. "
            "Ces fenêtres sont des **pseudo-réplicats**, et l'unité d'information est l'enregistrement, "
            "voire le roulement.")
    st.caption("Décomposition emboîtée et séquentielle. Un seul roulement par diamètre : la ligne "
            "« roulement » mélange l'effet de la taille du défaut et celui du roulement lui-même.")

    # ---------------------------------------------------------------- 3.2
    st.header("3.2 Quarante enregistrements, mais dix roulements")

    LOCALISATION = {"Sain": "Sain", "IR": "Bague intérieure", "B": "Bille",
                    "OR": "Bague extérieure (6 h)" if roulement_3 == "DE" else "Bague extérieure (3, 6 ou 12 h)"}
    roulements = (table.groupby(["defaut", "diametre"])
                .agg(Enregistrements=("cle", "nunique"), Fenêtres=("cle", "size"))
                .reset_index())
    roulements["rang"] = roulements["defaut"].map({c: i for i, c in enumerate(ORDRE)})
    roulements = roulements.sort_values(["rang", "diametre"]).reset_index(drop=True)
    roulements.insert(0, "Roulement", range(1, len(roulements) + 1))
    roulements["Localisation"] = roulements["defaut"].map(LOCALISATION)
    roulements["Diamètre"] = roulements["diametre"].map(lambda d: "—" if d == 0 else f'0,{d:03d}"')
    roulements["Charges"] = "0, 1, 2 et 3 HP"

    st.dataframe(roulements[["Roulement", "Localisation", "Diamètre", "Charges",
                            "Enregistrements", "Fenêtres"]], hide_index=True)
    st.markdown(
        "- Un roulement par combinaison **localisation × diamètre**, plus **un seul roulement sain**.\n"
        "- Les 4 charges sont des **mesures répétées du même roulement**.\n"
        f"- {len(table):,} fenêtres, {roulements['Enregistrements'].sum()} enregistrements… "
        f"mais **{len(roulements)} roulements**.".replace(",", " ")
    )
    st.info("La taille d'échantillon réelle n'est pas le nombre de fenêtres, mais le nombre de roulements.")

    # # ---------------------------------------------------------------- 3.3
    # st.header("3.3 Le piège en chiffres")
    # st.write("Peut-on prédire le **diamètre du défaut** (0,007\", 0,014\" ou 0,021\") à partir des "
    #          "9 indicateurs ? Une forêt aléatoire est évaluée de deux façons :")
    # st.markdown(
    #     "- **Fenêtres tirées au hasard** : des fenêtres d'un même enregistrement se retrouvent "
    #     "en apprentissage et en test ;\n"
    #     "- **Roulements nouveaux** : on apprend sur deux localisations et on teste sur la "
    #     "troisième, dont les roulements n'ont jamais été vus."
    # )


    # @st.cache_data
    # def demonstration(table):
    #     defauts = table[table["defaut"] != "Sain"]
    #     X, y, groupes = defauts[INDICATEURS], defauts["diametre"], defauts["defaut"]
    #     modele = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
    #     hasard = cross_val_score(modele, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean()
    #     nouveaux = cross_val_score(modele, X, y, cv=GroupKFold(3), groups=groupes).mean()
    #     return hasard, nouveaux


    # if st.button("Lancer la démonstration"):
    #     with st.spinner("Apprentissage en cours…"):
    #         hasard, nouveaux = demonstration(table)
    #     fig2, ax2 = plt.subplots(figsize=(8, 3.2))
    #     noms = ["Fenêtres tirées\nau hasard", "Roulements\nnouveaux"]
    #     barres = ax2.bar(noms, [100 * hasard, 100 * nouveaux], color=["tab:gray", "tab:red"], width=0.5)
    #     ax2.bar_label(barres, fmt="%.0f %%")
    #     ax2.axhline(100 / 3, color="black", ls="--", lw=1)
    #     ax2.text(1.3, 100 / 3 + 2, "hasard (33 %)", ha="right", fontsize=9)
    #     ax2.set_ylim(0, 110)
    #     ax2.set_ylabel("Exactitude (%)")
    #     ax2.set_title("Prédiction du diamètre du défaut")
    #     st.pyplot(fig2)
    #     st.success("Avec des fenêtres tirées au hasard, le modèle reconnaît les **enregistrements**, "
    #                "pas la taille du défaut. Sur des roulements nouveaux, il fait à peine mieux que le "
    #                "hasard. C'est pourquoi tous nos modèles ont été validés **par roulement**.")

    # # ---------------------------------------------------------------- 3.4
    # st.header("3.4 Changer de roulement")
    # st.write("Une forêt aléatoire apprend à **localiser le défaut** (sain, IR, B ou OR) à partir des "
    #          "9 indicateurs. On la teste de deux façons :")
    # st.markdown(
    #     "- **Même roulement, charge non vue** : on apprend sur trois charges du roulement DE et on "
    #     "teste sur la quatrième ;\n"
    #     "- **Autre roulement** : on apprend sur tout le roulement DE et on teste sur le roulement FE, "
    #     "mesuré par son propre capteur."
    # )




    # def mesures(vrai, pred):
    #     sain = vrai == "Sain"
    #     return {"Exactitude (%)": 100 * (vrai == pred).mean(),
    #             "Fausses alertes (%)": 100 * (pred[sain] != "Sain").mean(),
    #             "Défauts manqués (%)": 100 * (pred[~sain] == "Sain").mean()}


    # @st.cache_data
    # def transfert(toutes):
    #     de = toutes[toutes["roulement"] == "DE"]
    #     fe = plan_equilibre(toutes[toutes["roulement"] == "FE"])
    #     modele = RandomForestClassifier(n_estimators=300, class_weight="balanced",
    #                                     random_state=0, n_jobs=-1)
    #     pred_de = pd.Series("", index=de.index)
    #     for c in sorted(de["charge"].unique()):                 # une charge laissée de côté à chaque fois
    #         app, test = de["charge"] != c, de["charge"] == c
    #         modele.fit(de.loc[app, INDICATEURS], de.loc[app, "defaut"])
    #         pred_de.loc[test] = modele.predict(de.loc[test, INDICATEURS])
    #     modele.fit(de[INDICATEURS], de["defaut"])               # tout le roulement DE
    #     pred_fe = pd.Series(modele.predict(fe[INDICATEURS]), index=fe.index)
    #     return de["defaut"], pred_de, fe["defaut"], pred_fe


    # if st.button("Lancer la démonstration", key="demo_transfert"):
    #     with st.spinner("Apprentissage en cours…"):
    #         vrai_de, pred_de, vrai_fe, pred_fe = transfert(toutes)
    #     resultats = pd.DataFrame({"Même roulement (DE), charge non vue": mesures(vrai_de, pred_de),
    #                               "Appris sur DE, testé sur FE": mesures(vrai_fe, pred_fe)}).T

    #     fig3, ax3 = plt.subplots(figsize=(9, 3.2))
    #     largeur = 0.35
    #     pos = np.arange(len(resultats))
    #     b1 = ax3.bar(pos - largeur / 2, resultats["Exactitude (%)"], largeur, label="Exactitude", color="tab:gray")
    #     b2 = ax3.bar(pos + largeur / 2, resultats["Fausses alertes (%)"], largeur, label="Fausses alertes",
    #                  color="tab:red")
    #     ax3.bar_label(b1, fmt="%.0f %%")
    #     ax3.bar_label(b2, fmt="%.0f %%")
    #     ax3.set_xticks(pos, ["Même roulement (DE)\ncharge non vue", "Appris sur DE\ntesté sur FE"])
    #     ax3.set_ylim(0, 110)
    #     ax3.set_ylabel("%")
    #     ax3.legend()
    #     ax3.set_title("Localisation du défaut par une forêt aléatoire")
    #     st.pyplot(fig3)
    #     st.dataframe(resultats.style.format("{:.1f}"))

    #     st.write("**Où vont les fenêtres du roulement FE ?** (en % de chaque classe réelle)")
    #     confusion = pd.crosstab(vrai_fe, pred_fe, normalize="index").mul(100)
    #     confusion = confusion.reindex(index=ORDRE, columns=ORDRE, fill_value=0)
    #     confusion.index.name, confusion.columns.name = "Réel", "Prédit"
    #     st.dataframe(confusion.style.format("{:.0f}").background_gradient(cmap="Reds", axis=None))

    #     st.success("Sur le roulement qui a servi à l'apprentissage, le modèle localise presque sans erreur. "
    #                "Sur l'autre roulement, la localisation se dégrade et des fausses alertes apparaissent : "
    #                "le sain FE est plus énergétique et un même défaut n'y a pas la même signature (section 2.3). "
    #                "Le modèle a appris **un roulement**, pas **un type de défaut**.")



if page == pages[5] :          # Random Forest
    st.write(f"## {pages[5]}")






    # DONNEES = Path(__file__).resolve().parents[1] / "donnees"
    INDICATEURS = ["RMS", "Pic", "Crete", "Kurtosis", "RMS_bande",
                "Env_BPFI", "Env_BPFO", "Env_BSF", "Env_FTF"]
    ORDRE = ["Sain", "IR", "B", "OR"]
    COULEURS = {"Sain": "tab:green", "IR": "tab:red", "B": "tab:orange", "OR": "tab:blue"}
    NOMS = {"Sain": "Sain", "IR": "Bague intérieure", "B": "Bille", "OR": "Bague extérieure"}


    @st.cache_data
    def charger_table():
        # Indicateurs calculés par le code de Sources/ (bande 1–4 kHz), comme pour le modèle de la page 7
        return pd.read_csv(RACINE / "app" / "donnees" / "indicateurs_modele_RF.csv", dtype={"position": "string"})


    def plan_equilibre(df):
        """Un enregistrement par (roulement, défaut, diamètre, charge) : OR à 6 h de préférence."""
        priorite = df["position"].map({"6": 0, "3": 1, "12": 2}).fillna(0)
        choisis = (df.assign(_p=priorite).sort_values("_p")
                .drop_duplicates(["roulement", "defaut", "diametre", "charge"])["cle"])
        return df[df["cle"].isin(set(choisis))]


    @st.cache_resource
    def charger_modele_rf():
        """Le modèle de la page 7 : forêt aléatoire apprise sur le roulement DE, charges 0 à 2 HP."""
        bundle = joblib.load(RACINE / "Sources" / "Fitted_models" / "modele_RF_trained_DE_charge_0_1_2.joblib")
        return bundle["modele"], bundle["scaler"], list(bundle["features"])


    toutes = charger_table()
    de = toutes[toutes["roulement"] == "DE"]
    test_de = de[de["charge"] == 3]
    test_fe = plan_equilibre(toutes[toutes["roulement"] == "FE"])
    modele, scaler, features_rf = charger_modele_rf()
    if features_rf != INDICATEURS:
        st.error(f"Les indicateurs du modèle ({features_rf}) ne correspondent pas à ceux de la page.")
        st.stop()
    classes = list(modele.classes_)
    N_ARBRES = len(modele.estimators_)

    reglages = modele.get_params()
    noeud = ("examine les 9 indicateurs" if reglages["max_features"] is None
             else "ne regarde qu'une partie des indicateurs")
    profondeur = "illimitée" if reglages["max_depth"] is None else f"{reglages['max_depth']} niveaux"
    st.markdown(
        f"Une **forêt aléatoire** est un ensemble de **{N_ARBRES} arbres de décision**. Chaque arbre apprend sur "
        f"un tirage aléatoire des fenêtres et, à chaque nœud, {noeud}. "
        "Pour classer une fenêtre, chaque arbre vote, et la forêt retient la classe majoritaire.\n\n"
        "Cette page explore **le modèle de la page 7** : appris sur le roulement **DE aux charges 0 à 2 HP**, "
        "à partir des 9 indicateurs standardisés et avec des classes rééquilibrées. Ses réglages sont ceux "
        f"retenus par l'optimisation (section 6.4) : {N_ARBRES} arbres, profondeur maximale {profondeur}."
    )

    # ---------------------------------------------------------------- 4.1 Importance
    st.header("6.1 Quels indicateurs comptent ?")
    serie = pd.Series(modele.feature_importances_, index=INDICATEURS).sort_values()

    fig, ax = plt.subplots(figsize=(9, 3.6))
    barres = ax.barh(serie.index, serie.values,
                    color=["tab:purple" if i.startswith(("Env", "RMS_bande")) else "tab:gray"
                            for i in serie.index])
    ax.bar_label(barres, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xlabel("Importance (diminution moyenne de l'impureté)")
    ax.set_title("Importance des indicateurs (violet : spectraux, gris : temporels)")
    st.pyplot(fig)
    with st.expander("Comment lire cette mesure ?"):
        st.markdown(
            "À chaque nœud, un arbre choisit l'indicateur et le seuil qui séparent le mieux les classes, "
            "c'est-à-dire qui réduisent le plus le **mélange des classes** (l'impureté). L'**importance "
            "MDI** (*Mean Decrease in Impurity*) additionne, pour chaque indicateur, toutes les réductions "
            "d'impureté qu'il a produites, en moyenne sur les arbres de la forêt. Les importances "
            "s'additionnent à 1.\n\n"
            "Deux précautions de lecture :\n"
            "- elle est calculée sur les **données d'apprentissage** : elle dit ce que le modèle a utilisé, "
            "pas ce qui lui sera utile sur des données nouvelles ;\n"
            "- des indicateurs **très corrélés** (RMS, Pic, RMS_bande) se partagent l'importance : un "
            "indicateur peu important n'est pas forcément inutile, il peut être remplacé par un autre."
        )
    # ---------------------------------------------------------------- 4.2 Chemin
    st.header("6.2 Le chemin d'une prédiction")

    c1, c2, c3, c4 = st.columns(4)
    source = c1.radio("Fenêtre à classer", ["DE, 3 HP (charge non vue)", "FE (roulement jamais vu)"])
    pool = test_de if source.startswith("DE") else test_fe
    vraie_classe = c2.selectbox("Classe réelle", ORDRE, format_func=NOMS.get)
    pool = pool[pool["defaut"] == vraie_classe]
    if vraie_classe != "Sain":
        diam = c3.selectbox("Diamètre", sorted(pool["diametre"].unique()), format_func=lambda d: f'0,{d:03d}"')
        pool = pool[pool["diametre"] == diam]
    else:
        c3.selectbox("Diamètre", ["—"], disabled=True)
    num = c4.number_input("Fenêtre n°", 0, len(pool) - 1, 0)
    fenetre = pool.iloc[[int(num)]]
    st.caption(f"Fenêtre {int(fenetre['fenetre'].iloc[0])} de l'enregistrement {fenetre['fichier'].iloc[0]}")

    num_arbre = st.slider("Arbre de la forêt à afficher", 1, len(modele.estimators_), 1)
    arbre = modele.estimators_[num_arbre - 1]
    X_brut = fenetre[INDICATEURS].to_numpy(dtype=float)       # valeurs réelles, pour l'affichage
    X = scaler.transform(fenetre[INDICATEURS])                 # valeurs standardisées, comme à l'apprentissage
    noeuds = arbre.decision_path(X).indices                     # nœuds traversés, de la racine à la feuille
    structure = arbre.tree_
    PROFONDEUR = 3                                               # niveaux dessinés


    def etapes_texte(jusqua):
        lignes = []
        for k, n in enumerate(noeuds[:jusqua]):
            if structure.children_left[n] == -1:                 # feuille
                classe = classes[int(np.argmax(structure.value[n][0]))]
                lignes.append(f"**{k + 1}. Feuille atteinte → l'arbre vote « {NOMS[classe]} »**")
            else:
                j = structure.feature[n]
                var = INDICATEURS[j]
                seuil = structure.threshold[n] * scaler.scale_[j] + scaler.mean_[j]   # seuil en unités réelles
                valeur = X_brut[0, j]
                sens = "≤" if X[0, j] <= structure.threshold[n] else ">"
                lignes.append(f"{k + 1}. {var} = {valeur:.3g} {sens} {seuil:.3g} "
                            f"→ branche {'gauche' if sens == '≤' else 'droite'}")
        return lignes


    def dessiner(jusqua):
        fig_a, ax_a = plt.subplots(figsize=(14, 5.5))
        annotations = plot_tree(arbre, max_depth=PROFONDEUR, feature_names=INDICATEURS,
                                class_names=classes, filled=False, impurity=False, node_ids=True,
                                proportion=True, rounded=True, fontsize=7, ax=ax_a)
        actifs = set(int(n) for n in noeuds[:jusqua])
        for a in annotations:
            texte = a.get_text()
            if texte.startswith("node #"):
                n = int(texte.split("#")[1].split("\n")[0])
                boite = a.get_bbox_patch()
                if boite is not None:
                    boite.set_facecolor("gold" if n in actifs else "white")
                    boite.set_alpha(1.0 if n in actifs else 0.6)
                lignes = texte.split("\n")                     # seuil standardisé -> unités réelles
                if len(lignes) > 1 and " <= " in lignes[1]:
                    var, s = lignes[1].split(" <= ")
                    j = INDICATEURS.index(var)
                    lignes[1] = f"{var} <= {float(s) * scaler.scale_[j] + scaler.mean_[j]:.3g}"
                    a.set_text("\n".join(lignes))
            elif texte in ("True", "False"):                    # étiquettes des branches en français
                a.set_text("oui" if texte == "True" else "non")
        ax_a.set_title(f"Arbre n° {num_arbre} (3 premiers niveaux) — en jaune : le chemin suivi", fontsize=10)
        return fig_a


    zone_graphe = st.empty()
    zone_texte = st.empty()
    if st.button("▶ Animer le chemin"):
        for k in range(1, len(noeuds) + 1):
            zone_graphe.pyplot(dessiner(min(k, PROFONDEUR + 1)))
            zone_texte.markdown("\n\n".join(etapes_texte(k)))
            plt.close("all")
            time.sleep(0.9)
    else:
        zone_graphe.pyplot(dessiner(len(noeuds)))
        zone_texte.markdown("\n\n".join(etapes_texte(len(noeuds))))
    st.caption(f"Cet arbre traverse {len(noeuds)} nœuds ; seuls les {PROFONDEUR} premiers niveaux sont "
            "dessinés, la suite du chemin est détaillée en texte.")

    # ---------------------------------------------------------------- 4.3 Vote
    st.header(f"6.3 Le vote des {N_ARBRES} arbres")
    votes = pd.Series([classes[int(a.predict(X)[0])] for a in modele.estimators_]).value_counts()
    votes = votes.reindex(ORDRE, fill_value=0)
    fig_v, ax_v = plt.subplots(figsize=(8, 2.8))
    b = ax_v.bar([NOMS[c] for c in ORDRE], votes.values, color=[COULEURS[c] for c in ORDRE])
    ax_v.bar_label(b)
    ax_v.set_ylabel("Nombre d'arbres")
    st.pyplot(fig_v)
    prediction = votes.idxmax()
    if prediction == vraie_classe:
        st.success(f"La forêt prédit **{NOMS[prediction]}** ({votes.max()} arbres sur {N_ARBRES}) : c'est la bonne classe.")
    else:
        st.error(f"La forêt prédit **{NOMS[prediction]}** ({votes.max()} arbres sur {N_ARBRES}) au lieu de "
                f"**{NOMS[vraie_classe]}**.")

    # ---------------------------------------------------------------- 4.4 Optimisation
    st.header("6.4 Optimisation des hyperparamètres")
    st.markdown(
        "Une forêt aléatoire a des **hyperparamètres** : des réglages choisis avant l'apprentissage, "
        "et non appris à partir des données. Six ont été optimisés :\n"
        "- **`n_estimators`** : le nombre d'arbres (200, 400 ou 800) ;\n"
        "- **`max_depth`** : la profondeur maximale d'un arbre (illimitée, 8, 16 ou 32) ;\n"
        "- **`min_samples_leaf`** et **`min_samples_split`** : le nombre minimal de fenêtres dans une "
        "feuille, et pour couper un nœud ;\n"
        "- **`max_features`** : le nombre d'indicateurs examinés à chaque nœud ;\n"
        "- **`class_weight`** : la pondération éventuelle des classes.\n\n"
        "La grille compte 1 080 combinaisons. La **recherche aléatoire** (`RandomizedSearchCV`) en tire "
        "30 au hasard et évalue chacune par **validation croisée à 3 plis groupée par fichier** : les "
        "fenêtres d'un même enregistrement ne sont jamais à la fois en apprentissage et en validation. "
        "Le critère est le **F1 macro**, qui donne le même poids aux quatre classes."
    )

    @st.cache_data
    def charger_optimisation():
        dossier = RACINE / "app" / "donnees"
        # keep_default_na=False : la valeur "None" (profondeur illimitée...) reste un texte
        return (pd.read_csv(dossier / "optimisation_rf_resume.csv", dtype=str, keep_default_na=False),
                pd.read_csv(dossier / "optimisation_rf_essais.csv", keep_default_na=False,
                            dtype={"max_depth": str, "max_features": str, "class_weight": str}))

    resume, essais = charger_optimisation()
    resume["Modèle"] = ["Réglage optimisé (pages 6 et 7)", "Ancien réglage manuel"]
    MESURES = ["F1 macro CV", "Exactitude test", "F1 macro test", "Fausses alertes test",
               "Défauts manqués test"]
    for m in MESURES:
        resume[m] = resume[m].astype(float)

    tableau = resume.set_index("Modèle").T
    lignes_reglages = ["n_estimators", "max_depth", "min_samples_leaf", "min_samples_split",
                       "max_features", "class_weight"]
    affichage = tableau.loc[lignes_reglages].copy()
    for m in MESURES:
        affichage.loc[m] = [f"{100 * float(v):.1f} %" for v in tableau.loc[m]]
    st.dataframe(affichage)
    st.caption("Données : roulement DE, 9 indicateurs standardisés, 4 classes (sain, IR, B, OR). "
               "Apprentissage et validation croisée : charges 0 à 2 HP, classes équilibrées. "
               "Test : charge 3 HP, jamais vue.")

    optimise, ancien = resume.iloc[0], resume.iloc[1]
    ecart = 100 * (optimise["Exactitude test"] - ancien["Exactitude test"])
    st.info(
        f"Le réglage retenu par l'optimisation, utilisé dans les pages 6 et 7, obtient "
        f"**{100 * optimise['F1 macro CV']:.1f} %** de F1 macro en validation croisée et "
        f"**{100 * optimise['Exactitude test']:.1f} %** d'exactitude sur la charge non vue. L'ancien "
        f"réglage manuel obtenait **{100 * ancien['F1 macro CV']:.1f} %** et "
        f"**{100 * ancien['Exactitude test']:.1f} %** (écart sur le test : {ecart:+.1f} points). "
        + ("Le réglage des hyperparamètres change donc peu le résultat : c'est le **découpage des "
           "données** entre apprentissage et test qui détermine la performance mesurée (partie 3)."
           if abs(ecart) < 2 else
           ("Le réglage optimisé apporte un gain mesurable sur ce test." if ecart > 0 else
            "Sur ce test, l'ancien réglage faisait mieux : le score de validation croisée, qui guide "
            "l'optimisation, ne coïncide pas toujours avec le score du test."))
    )

    with st.expander("Pourquoi le score de validation croisée est plus bas que celui du test ?"):
        st.markdown(
            "La validation croisée groupée par fichier peut écarter, dans un même pli, **tous les "
            "enregistrements d'un roulement** : elle mesure alors en partie la performance sur un "
            "roulement jamais vu, d'où un score plus bas et très variable d'un pli à l'autre. Le test, "
            "lui, porte sur la charge de 3 HP de roulements que le modèle a vus aux autres charges : "
            "c'est la situation la plus favorable."
        )

    with st.expander("Les 30 combinaisons évaluées, de la meilleure à la moins bonne"):
        st.dataframe(essais.rename(columns={"mean_test_score": "F1 macro CV (moyenne)",
                                            "std_test_score": "F1 macro CV (écart-type)"})
                     .style.format({"F1 macro CV (moyenne)": "{:.3f}",
                                    "F1 macro CV (écart-type)": "{:.3f}"}),
                     hide_index=True)

if page == pages[4] :          # Choix du modèle Machine Learning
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
        
        

        






    
if page == pages[6] : 
    st.write(f"## {pages[6]}")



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
                            "**jeu d'entraînement** du modèle (DE, charges 0-2).")
            elif canal == "DE" and charge == 3:
                st.info(f"✅ Canal DE à charge 3 HP (L3) : hors domaine d'entraînenement, "
                        "c'est le **vrai test** du modèle (extrapolation en charge).")
            elif canal == "FE":
                st.info(f"ℹ️ Canal FE : roulement **inconnu** "
                        ": on évalue la **généralisation** du modèle à un nouveau roulement.")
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
                detail = table[["fenetre"] + FEATURES + ["prediction"]].rename(columns={"prediction": "pred."})
                for c in proba.columns:                      # une colonne de proba par classe, après "prediction"
                    detail[f"proba {c}"] = [f"{p:.0%}" for p in proba[c]]
                st.dataframe(detail, hide_index=True, use_container_width=True)
    else:
        st.info("Sélectionnez un fichier `.mat` du banc CWRU pour lancer l'analyse "
                "Modèle : Random Forest entraînée sur le canal DE, charges 0-2 HP (testé en charge 3).")
 
    
    







if page == pages[7] :
    st.write(f"## {pages[7]}")

    st.markdown(
        "- **La détection fonctionne** : sains et défauts se séparent nettement, dès l'énergie dans "
        "la bande de résonance (RMS_bande).\n"
        "- **La localisation fonctionne sur un roulement déjà vu** : la forêt aléatoire optimisée "
        "classe presque toutes les fenêtres d'une charge jamais vue, sans fausse alerte ni défaut manqué.\n"
        "- **Elle ne se généralise pas à un roulement nouveau**, ni la taille du défaut : sa prédiction "
        "reste une piste pour l'expert, pas une décision.\n"
        "- **La cause : dix roulements seulement et des pseudo-réplicats**, d'où une validation par "
        "roulement et non par fenêtre.\n"
        "- **Perspective** : plus de roulements (Paderborn) et un autoencodeur appris sur les signaux "
        "sains pour donner l'alarme, la forêt aléatoire orientant ensuite le diagnostic."
    )
