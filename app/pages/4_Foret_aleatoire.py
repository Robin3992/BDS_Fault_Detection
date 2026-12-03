import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree

DONNEES = Path(__file__).resolve().parents[1] / "donnees"
INDICATEURS = ["RMS", "Pic", "Crete", "Kurtosis", "RMS_bande",
               "Env_BPFI", "Env_BPFO", "Env_BSF", "Env_FTF"]
ORDRE = ["Sain", "IR", "B", "OR"]
COULEURS = {"Sain": "tab:green", "IR": "tab:red", "B": "tab:orange", "OR": "tab:blue"}
NOMS = {"Sain": "Sain", "IR": "Bague intérieure", "B": "Bille", "OR": "Bague extérieure"}


@st.cache_data
def charger_table():
    return pd.read_csv(DONNEES / "indicateurs.csv", dtype={"position": "string"})


def plan_equilibre(df):
    """Un enregistrement par (roulement, défaut, diamètre, charge) : OR à 6 h de préférence."""
    priorite = df["position"].map({"6": 0, "3": 1, "12": 2}).fillna(0)
    choisis = (df.assign(_p=priorite).sort_values("_p")
               .drop_duplicates(["roulement", "defaut", "diametre", "charge"])["cle"])
    return df[df["cle"].isin(set(choisis))]


@st.cache_resource
def entrainer(_apprentissage, cle_cache):
    """Forêt aléatoire apprise sur le roulement DE, charges 0 à 2 HP."""
    modele = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    random_state=0, n_jobs=-1)
    modele.fit(_apprentissage[INDICATEURS], _apprentissage["defaut"])
    return modele


toutes = charger_table()
de = toutes[toutes["roulement"] == "DE"]
apprentissage = de[de["charge"] <= 2]
test_de = de[de["charge"] == 3]
test_fe = plan_equilibre(toutes[toutes["roulement"] == "FE"])
modele = entrainer(apprentissage, len(apprentissage))
classes = list(modele.classes_)

st.title("4. La forêt aléatoire")
st.markdown(
    "Une **forêt aléatoire** est un ensemble de **300 arbres de décision**. Chaque arbre apprend sur "
    "un tirage aléatoire des fenêtres et, à chaque nœud, ne regarde qu'une partie des indicateurs. "
    "Pour classer une fenêtre, chaque arbre vote, et la forêt retient la classe majoritaire.\n\n"
    "Ici, la forêt apprend sur le roulement **DE aux charges 0 à 2 HP**, à partir des 9 indicateurs."
)

# ---------------------------------------------------------------- 4.1 Importance
st.header("4.1 Quels indicateurs comptent ?")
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
st.header("4.2 Le chemin d'une prédiction")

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
X = fenetre[INDICATEURS].to_numpy(dtype=float)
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
            var = INDICATEURS[structure.feature[n]]
            seuil = structure.threshold[n]
            valeur = X[0, structure.feature[n]]
            sens = "≤" if valeur <= seuil else ">"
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
st.header("4.3 Le vote des 300 arbres")
votes = pd.Series([classes[int(a.predict(X)[0])] for a in modele.estimators_]).value_counts()
votes = votes.reindex(ORDRE, fill_value=0)
fig_v, ax_v = plt.subplots(figsize=(8, 2.8))
b = ax_v.bar([NOMS[c] for c in ORDRE], votes.values, color=[COULEURS[c] for c in ORDRE])
ax_v.bar_label(b)
ax_v.set_ylabel("Nombre d'arbres")
st.pyplot(fig_v)
prediction = votes.idxmax()
if prediction == vraie_classe:
    st.success(f"La forêt prédit **{NOMS[prediction]}** ({votes.max()} arbres sur 300) : c'est la bonne classe.")
else:
    st.error(f"La forêt prédit **{NOMS[prediction]}** ({votes.max()} arbres sur 300) au lieu de "
             f"**{NOMS[vraie_classe]}**.")

# ---------------------------------------------------------------- 4.4 Optimisation
st.header("4.4 Optimisation des hyperparamètres")
st.markdown(
    "Une forêt aléatoire a des **hyperparamètres** : des réglages choisis avant l'apprentissage, "
    "et non appris à partir des données. Deux sont optimisés ici :\n"
    "- **`n_estimators`** : le nombre d'arbres de la forêt ;\n"
    "- **`max_depth`** : la profondeur maximale de chaque arbre, c'est-à-dire le nombre maximal "
    "de questions successives avant d'atteindre une feuille.\n\n"
    "Trois méthodes de recherche ont été comparées. Chacune évalue les combinaisons par "
    "**validation croisée** (score CV), puis le meilleur réglage est vérifié sur un **jeu de test** "
    "mis de côté."
)

with st.expander("Les trois méthodes de recherche"):
    st.markdown(
        "- **GridSearchCV (recherche sur grille)** : on fixe une liste de valeurs pour chaque "
        "hyperparamètre et on teste **toutes les combinaisons**. Exhaustif, mais le coût explose "
        "avec le nombre de paramètres et de valeurs.\n"
        "- **RandomizedSearchCV (recherche aléatoire)** : on tire **au hasard** un nombre fixé de "
        "combinaisons. Moins coûteux, et souvent aussi efficace, car seuls quelques paramètres "
        "comptent vraiment.\n"
        "- **BayesSearchCV (optimisation bayésienne)** : chaque essai tient compte des résultats "
        "des précédents. Un modèle statistique prédit les zones prometteuses et l'algorithme y "
        "concentre ses essais. Utile quand chaque évaluation coûte cher."
    )

resultats_optim = pd.DataFrame(
    {"Méthode": ["Recherche sur grille", "Recherche aléatoire", "Optimisation bayésienne"],
     "n_estimators": [200, 200, 200],
     "max_depth": [30, 20, 20],
     "Score CV": [0.872000, 0.873333, 0.874667],
     "Exactitude test": [0.88, 0.88, 0.87]})
st.dataframe(resultats_optim.style.format({"Score CV": "{:.3f}", "Exactitude test": "{:.2f}"}),
             hide_index=True)

st.caption("Données : [roulement, classes prédites, indicateurs]. Validation croisée : "
           "[découpage : par fenêtre, par enregistrement, par charge ?]. Jeu de test : [lequel].")

fig_o, ax_o = plt.subplots(figsize=(9, 3))
pos = np.arange(len(resultats_optim))
b1 = ax_o.bar(pos - 0.18, 100 * resultats_optim["Score CV"], 0.36, label="Score CV", color="tab:gray")
b2 = ax_o.bar(pos + 0.18, 100 * resultats_optim["Exactitude test"], 0.36, label="Exactitude test",
              color="tab:purple")
ax_o.bar_label(b1, fmt="%.1f", fontsize=8)
ax_o.bar_label(b2, fmt="%.0f", fontsize=8)
ax_o.set_xticks(pos, resultats_optim["Méthode"])
ax_o.set_ylim(80, 92)
ax_o.set_ylabel("%")
ax_o.legend(loc="upper left")
ax_o.set_title("Les trois méthodes aboutissent au même résultat")
st.pyplot(fig_o)

st.info(
    "Les trois méthodes convergent vers des réglages presque identiques (**200 arbres**, "
    "profondeur **20 à 30**) et des scores qui ne diffèrent que de quelques millièmes, soit moins "
    "que la variabilité d'une validation croisée. L'optimisation confirme qu'au-delà d'environ "
    "200 arbres, ajouter des arbres n'apporte plus rien, et qu'une profondeur de 20 suffit : les "
    "arbres atteignent rarement plus de niveaux. Le choix de la méthode de recherche importe donc "
    "peu ici ; c'est le **découpage des données** entre apprentissage et test qui détermine la "
    "performance mesurée (partie 3)."
)