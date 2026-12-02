# ---------------------------------------------------------------------
# Imports standards
# ---------------------------------------------------------------------
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold
import joblib

def trouver_racine(dossier=Path(__file__).resolve()):
    for parent in (dossier, *dossier.parents):
        if "BDS_Fault_Detection" in parent.name:
            return parent
    raise FileNotFoundError("Dossier 'BDS_Fault_Detection' introuvable.")

RACINE = trouver_racine()
sys.path.insert(0, str(RACINE))

from Sources import data, features, indicateurs, models

FEATURES = indicateurs.COLONNES_TEMPORELS + indicateurs.COLONNES_Mourad
CIBLE    = "defaut"


# =====================================================================
# 1. PRÉPARATION DES DONNÉES
# =====================================================================
from sklearn.preprocessing import StandardScaler

def preparer_donnees():
    selection = data.selectionner(
        sources=("12kDE", "Normal"),
        defauts=("IR", "B", "OR"),
        diametres=(7, 14, 21),
        positions_or=("6",),
        charges=(0, 1, 2, 3),
        canaux={"12kDE": ("DE",), "Normal": ("DE",)},
    )

    table = features.construire_table_SpecMourad(selection, data.charger)
    # print(f"Table construite : {len(table)} fenêtres, {table['fichier'].nunique()} fichiers")






    def TrainTestSplit(table, features, canal_train="DE", canal_test="DE", target="classe", charge_test=3):

        est_test  = (table["charge_hp"] == charge_test)
        est_train = (table["charge_hp"] != charge_test)
        # Anti-fuite : aucune ligne des deux côtés (canaux disjoints par construction)
        assert not (est_train & est_test).any(), "Fuite : ligne commune train/test"
        X_tr_raw, X_te_raw = table.loc[est_train, features], table.loc[est_test, features]
        y_train, y_test = table.loc[est_train, target], table.loc[est_test, target]
        g_train, g_test = table.loc[est_train, "fichier"], table.loc[est_test, "fichier"]

        # --- Standardisation commune : fit sur le TRAIN uniquement (aucune fuite) ---
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=features, index=X_tr_raw.index)
        X_test  = pd.DataFrame(scaler.transform(X_te_raw),  columns=features, index=X_te_raw.index)

        return X_train, X_test, y_train, y_test, g_train, g_test

    X_train, X_test, y_train, y_test, g_train, g_test = TrainTestSplit(table, FEATURES, canal_train="DE", canal_test="FE", target=CIBLE, charge_test=3)

    # Équilibrage des classes UNIQUEMENT sur le train (le test reste complet)
    X_train, y_train, X_test, y_test = features.equilibrer(
        X_train, y_train, X_test, y_test, type="train")
    g_train = g_train.loc[X_train.index]     # groupes (fichiers) alignés sur le train équilibré
    g_test = g_test.loc[X_test.index]       # groupes (fichiers) alignés sur le test équilibré

    print(f"Train : {len(X_train)} fenêtres | Test : {len(X_test)} fenêtres")
    return X_train, X_test, y_train, y_test, g_train, g_test


# =====================================================================
# 2. ENTRAÎNEMENT DU RANDOM FOREST
# =====================================================================

# Grille élargie pour l'optimisation (1080 combinaisons possibles)
# Chaque clé = un hyperparamètre du RandomForestClassifier, chaque valeur = les essais.
GRILLE_RF = {
    "n_estimators":      [200, 400, 800],     # nombre d'arbres de la forêt
    "max_depth":         [None, 8, 16, 32],    # profondeur max (None = illimitée)
    "min_samples_leaf":  [1, 2, 5, 10, 20],    # taille minimale d'une feuille
    "min_samples_split": [2, 5, 10],           # échantillons min pour couper un nœud
    "max_features":      ["sqrt", "log2", None],  # features testées à chaque split
    "class_weight":      [None, "balanced"],   # pondération des classes (déséquilibre Sain vs défauts)
}


def optimiser_rf(X_train, y_train, groupes=None, grille=None, cv=3, n_iter=30, scoring="f1_macro"):

    rf = RandomForestClassifier(random_state=42, n_jobs=-1)   # modèle de base (sera cloné par la recherche)

    recherche = RandomizedSearchCV(rf, grille, n_iter=n_iter, scoring=scoring,
                                   cv=cv, n_jobs=-1, refit=True,
                                   random_state=42, verbose=1)
    recherche.fit(X_train, y_train, groups=groupes)

    print(f"\n{n_iter} combinaisons testées sur {cv} plis ({scoring})")
    print("Meilleurs hyperparamètres :", recherche.best_params_)
    print(f"Meilleur score ({scoring}) en validation croisée : {recherche.best_score_:.3f}")
    return recherche.best_estimator_          # modèle entraîné avec les meilleurs hyperparamètres


# =====================================================================
# 3. PRÉDICTION
# =====================================================================
def predire(rf, X):
    return rf.predict(X)


# =====================================================================
# 4. ÉVALUATION (matrice de confusion + métriques)
# =====================================================================
def evaluer(rf, X_test, y_test, titre="Random Forest (train DE -> test FE)"):
    y_pred = predire(rf, X_test)
    cm = models.evaluer_modele(y_test, y_pred, classes=list(rf.classes_), titre=titre)

    # Taux spécifiques au projet (classe "Sain" = référence)
    y_true = np.asarray(y_test); y_p = np.asarray(y_pred)
    sains = y_true == "Sain"        # masque des vraies fenêtres saines
    defauts = ~sains                # masque des vrais défauts
    # FPR = part des sains prédits défectueux (fausses alertes)
    fpr = (y_p[sains] != "Sain").mean() if sains.any() else float("nan")
    # FNR = part des défauts prédits sains (défauts manqués)
    fnr = (y_p[defauts] == "Sain").mean() if defauts.any() else float("nan")
    print(f"Fausses alertes (FPR)   : {fpr:.2%}")
    print(f"Défauts manqués (FNR)   : {fnr:.2%}")
    return cm



# =====================================================================
# Exemple d'utilisation
# =====================================================================
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, g_train, g_test = preparer_donnees()

    # 2. Entrainement avec optimisation des hyperparamètres via RandomizedSearchCV
    rf = optimiser_rf(X_train, y_train, groupes=g_train, grille=GRILLE_RF)

    # Sauvegarde optionnelle du modèle :
    joblib.dump(rf, RACINE / "Sources" / "Fitted_models" / "modele_RF_trained_DE_charge_0_1_2.joblib")

    # Chargement du modèle optimisé et entrainé
    # rf = joblib.load(RACINE / "Sources" / "Fitted_models" / "modele_RF.joblib")

    # 3. prédiction
    y_pred = predire(rf, X_test)
    print("\nPrédictions :", pd.Series(y_pred).value_counts().to_dict())

    evaluer(rf, X_test, y_test)    # matrice de confusion + métriques