from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis

DONNEES = Path(__file__).resolve().parents[1] / "donnees"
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
    fichiers = pd.read_csv(DONNEES / "fichiers.csv", dtype={"position": "string"})
    extraits = dict(np.load(DONNEES / "extraits_signal.npz"))
    table = pd.read_csv(DONNEES / "indicateurs.csv", dtype={"position": "string"})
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
    st.video(str(DONNEES / "chocs_rythme_vers_son.mp4"))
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