# -*- coding: utf-8 -*-
"""
RandomForestDemo.py — Random Forest (détection de défauts de roulements, banc CWRU)
================================================================================

Protocole : entraînement sur le canal DE, charges 0-2 HP,
            test sur la charge 3 HP (extrapolation en charge, fichiers disjoints).

Fonctions :
    1. preparer_donnees()  : construit la table d'indicateurs (canal DE seul)
                             puis découpe train = charges 0-2 / test = charge 3
    2. optimiser_rf()      : optimise les hyperparamètres (RandomizedSearchCV,
                             CV groupée par fichier -> pas de fuite entre plis)
    3. predire()           : prédit les classes d'un jeu de fenêtres
    4. evaluer()           : métriques + matrice de confusion + FPR/FNR

Exécution :  python RandomForestDemo.py
(Le premier run télécharge les données CWRU dans data/cwru_cache/.)
"""

# ---------------------------------------------------------------------
# Imports standards
# ---------------------------------------------------------------------
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import joblib


def trouver_racine(dossier=Path(__file__).resolve()):
    for parent in (dossier, *dossier.parents):
        if "BDS_Fault_Detection" in parent.name:
            return parent
    raise FileNotFoundError("Dossier 'BDS_Fault_Detection' introuvable.")


RACINE = trouver_racine()
sys.path.insert(0, str(RACINE))

from Sources import data, features, indicateurs, models

# Features : 4 temporels (RMS, Pic, Crete, Kurtosis) + 5 "Mourad"
# (RMS_bande + Env_BPFI/BPFO/BSF/FTF) -> colonnes de la table SpecMourad
FEATURES = indicateurs.COLONNES_TEMPORELS + indicateurs.COLONNES_Mourad
CIBLE    = "defaut"          # "defaut" = 4 classes (Sain/IR/B/OR) ; "classe" = 10 classes


# =====================================================================
# 1. PRÉPARATION DES DONNÉES : train = DE charges 0-2, test = charge 3
# =====================================================================
def preparer_donnees():
    # Canal DE uniquement (12kDE + sains) : aucun fichier 12kFE chargé
    selection = data.selectionner(
        sources=("12kDE", "Normal"),
        defauts=("IR", "B", "OR"),
        diametres=(7, 14, 21),
        positions_or=("6",),
        charges=(0, 1, 2, 3),
        canaux={"12kDE": ("DE",), "Normal": ("DE",)},
    )

    table = features.construire_table_SpecMourad(selection, data.charger)
    print(f"Table construite : {len(table)} fenêtres, {table['fichier'].nunique()} fichiers")

    def TrainTestSplit(table, features, target="defaut", charge_test=3):
        """Split par charge : train = charge != charge_test, test = charge_test.
        Fichiers disjoints des deux côtés -> pas de fuite train/test
        (même si l'enveloppe est calculée sur le fichier entier avant fenêtrage)."""
        est_train = table["charge_hp"] != charge_test
        est_test  = table["charge_hp"] == charge_test
        assert est_train.any() and est_test.any(), "Train ou test vide"

        X_tr_raw, X_te_raw = table.loc[est_train, features], table.loc[est_test, features]
        y_train, y_test = table.loc[est_train, target], table.loc[est_test, target]
        g_train, g_test = table.loc[est_train, "fichier"], table.loc[est_test, "fichier"]

        # Standardisation : fit sur le TRAIN uniquement (aucune fuite)
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X_tr_raw),
                               columns=features, index=X_tr_raw.index)
        X_test  = pd.DataFrame(scaler.transform(X_te_raw),
                               columns=features, index=X_te_raw.index)
        return X_train, X_test, y_train, y_test, g_train, g_test, scaler 

    X_train, X_test, y_train, y_test, g_train, g_test, scaler = TrainTestSplit(
        table, FEATURES, target=CIBLE, charge_test=3)

    # Équilibrage des classes UNIQUEMENT sur le train (le test reste complet)
    X_train, y_train, X_test, y_test = features.equilibrer(
        X_train, y_train, X_test, y_test, type="train")
    g_train = g_train.loc[X_train.index]   # groupes (fichiers) alignés sur le train équilibré

    print(f"Train (DE, charges 0-2) : {len(X_train)} fenêtres | "
          f"Test (DE, charge 3) : {len(X_test)} fenêtres")
    return X_train, X_test, y_train, y_test, g_train, g_test, scaler


# =====================================================================
# 2. ENTRAÎNEMENT DU RANDOM FOREST
# =====================================================================

# Grille élargie pour l'optimisation (1080 combinaisons possibles)
GRILLE_RF = {
    "n_estimators":      [200, 400, 800],        # nombre d'arbres
    "max_depth":         [None, 8, 16, 32],       # profondeur max (None = illimitée)
    "min_samples_leaf":  [1, 2, 5, 10, 20],       # taille minimale d'une feuille
    "min_samples_split": [2, 5, 10],              # échantillons min pour couper un nœud
    "max_features":      ["sqrt", "log2", None],  # features testées à chaque split
    "class_weight":      [None, "balanced"],      # pondération (déséquilibre Sain vs défauts)
}


def optimiser_rf(X_train, y_train, groupes=None, grille=None, cv=3,
                 n_iter=30, scoring="f1_macro"):
    """Optimise les hyperparamètres par RandomizedSearchCV.

    CV groupée par fichier (StratifiedGroupKFold) : les fenêtres d'un même
    fichier ne sont jamais des deux côtés d'un pli -> pas de fuite dans le
    réglage. refit=True : le meilleur modèle est réentraîné sur TOUT le train.
    """
    if grille is None:
        grille = GRILLE_RF
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    # CV groupée par fichier (et non cv=int, qui ignorerait `groups` -> fuite)
    cv_split = StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=42)

    recherche = RandomizedSearchCV(rf, grille, n_iter=n_iter, scoring=scoring,
                                   cv=cv_split, n_jobs=-1, refit=True,
                                   random_state=42, verbose=1)
    recherche.fit(X_train, y_train, groups=groupes)

    print(f"\n{n_iter} combinaisons testées sur {cv} plis groupés ({scoring})")
    print("Meilleurs hyperparamètres :", recherche.best_params_)
    print(f"Meilleur score ({scoring}) en validation croisée : {recherche.best_score_:.3f}")
    return recherche.best_estimator_


def entrainer_rf_rapide(X_train, y_train):

    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf

# =====================================================================
# 3. PRÉDICTION
# =====================================================================
def predire(rf, X):
    """Prédit la classe de chaque fenêtre de X (rf.predict_proba(X) pour les proba)."""
    return rf.predict(X)


# =====================================================================
# 4. ÉVALUATION (matrice de confusion + métriques)
# =====================================================================
def evaluer(rf, X_test, y_test,
            titre="Random Forest (train DE charges 0-2 -> test charge 3)"):
    y_pred = predire(rf, X_test)
    cm = models.evaluer_modele(y_test, y_pred, classes=list(rf.classes_), titre=titre)

    # Taux spécifiques au projet (classe "Sain" = référence)
    y_true = np.asarray(y_test); y_p = np.asarray(y_pred)
    sains = y_true == "Sain"
    defauts = ~sains
    fpr = (y_p[sains] != "Sain").mean() if sains.any() else float("nan")   # fausses alertes
    fnr = (y_p[defauts] == "Sain").mean() if defauts.any() else float("nan") # défauts manqués
    print(f"Fausses alertes (FPR)   : {fpr:.2%}")
    print(f"Défauts manqués (FNR)   : {fnr:.2%}")
    return cm


# =====================================================================
# Exemple d'utilisation
# =====================================================================
if __name__ == "__main__":
    # 1. Préparation : train = DE charges 0-2, test = charge 3
    X_train, X_test, y_train, y_test, g_train, g_test, scaler = preparer_donnees()

    # 2. Entraînement avec optimisation des hyperparamètres
    #    (CV groupée par fichier grâce à g_train : pas de fuite entre plis)
    # rf = optimiser_rf(X_train, y_train, groupes=g_train, grille=GRILLE_RF)
    # Modèle retenu : le meilleur réglage de l'optimisation (CV groupée par fichier, F1 macro).
    # Avec random_state=42, la recherche redonne le même réglage : 800 arbres, max_depth=16,
    # min_samples_split=5, max_features=None. entrainer_rf_rapide = ancien réglage manuel.
    rf = optimiser_rf(X_train, y_train, groupes=g_train)

    # Sauvegarde du modèle entraîné
    # joblib.dump(rf, RACINE / "Sources" / "Fitted_models"
    #             / "modele_RF_trained_DE_charge_0_1_2.joblib")
    joblib.dump({"modele": rf, "scaler": scaler, "features": FEATURES},
            RACINE / "Sources" / "Fitted_models" / "modele_RF_trained_DE_charge_0_1_2.joblib")
    # Chargement du modèle sauvegardé (si besoin)
    # rf = joblib.load(RACINE / "Sources" / "Fitted_models"
    #                  / "modele_RF_trained_DE_charge_0_1_2.joblib")

    # 3. Prédiction sur le test (charge 3, jamais vue à l'entraînement)
    y_pred = predire(rf, X_test)
    print("\nPrédictions sur le test (charge 3) :",
          pd.Series(y_pred).value_counts().to_dict())

    evaluer(rf, X_test, y_test)    # matrice de confusion + métriques