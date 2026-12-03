from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from matplotlib.lines import Line2D

DONNEES = Path(__file__).resolve().parents[1] / "donnees"
ORDRE = ["Sain", "IR", "B", "OR"]
COULEURS = {"Sain": "tab:green", "IR": "tab:red", "B": "tab:orange", "OR": "tab:blue"}
INDICATEURS = ["RMS", "Pic", "Crete", "Kurtosis", "RMS_bande", "Env_BPFI", "Env_BPFO", "Env_BSF", "Env_FTF"]


@st.cache_data
def charger_table():
    return pd.read_csv(DONNEES / "indicateurs.csv", dtype={"position": "string"})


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