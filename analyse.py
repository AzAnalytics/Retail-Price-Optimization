"""
analyse.py — Flagship Élasticité-prix
Étape 3 : nettoyage des données + EDA.

But de l'EDA : prouver deux choses avant de modéliser
  1) les prix VARIENT réellement au sein d'une même catégorie
     (sans variation de prix, pas d'élasticité mesurable) ;
  2) le volume RÉAGIT au prix (relation décroissante attendue).

Sortie : figures/01_eda_prix_volume.png  +  data/retail_clean.csv
Dataset : Kaggle 'suddharshan/retail-price-optimization' -> data/retail_price.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Charte visuelle (cohérente navy/or du Cockpit) -----------------------
NAVY, GOLD, GREY = "#1b2a4a", "#c9a24b", "#8a8f98"
plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DATA = Path("data/retail_price.csv")
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)


# --- 1. Chargement --------------------------------------------------------
def charger(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    # colonnes utiles pour le flagship (le dataset en a ~30, on ne garde que l'essentiel)
    cols = ["product_category_name", "unit_price", "qty", "comp_1", "month", "year"]
    manquantes = [c for c in cols if c not in df.columns]
    if manquantes:
        raise KeyError(f"Colonnes absentes {manquantes}. "
                       f"Colonnes dispo : {list(df.columns)}")
    return df[cols].rename(columns={"product_category_name": "categorie"})


# --- 2. Nettoyage ---------------------------------------------------------
def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.dropna(subset=["categorie", "unit_price", "qty"])
    df = df[(df["unit_price"] > 0) & (df["qty"] > 0)].copy()

    # coupe des valeurs aberrantes (1er / 99e percentile) sur prix et quantité
    for col in ["unit_price", "qty"]:
        lo, hi = df[col].quantile([0.01, 0.99])
        df = df[df[col].between(lo, hi)]

    print(f"Nettoyage : {n0} -> {len(df)} lignes ({n0 - len(df)} retirées)")
    return df


# --- 3. Contrôle-clé : les prix bougent-ils ? -----------------------------
def variation_prix(df: pd.DataFrame) -> pd.DataFrame:
    """Coefficient de variation du prix par catégorie (écart-type / moyenne).
    CV élevé = prix qui bouge = catégorie exploitable pour l'élasticité."""
    stats = (df.groupby("categorie")["unit_price"]
               .agg(prix_moyen="mean", prix_std="std", n="count"))
    stats["cv_prix"] = stats["prix_std"] / stats["prix_moyen"]
    stats = stats[stats["n"] >= 30].sort_values("cv_prix", ascending=False)
    print("\nVariation de prix par catégorie (top 5) :")
    print(stats[["prix_moyen", "cv_prix", "n"]].head().round(3))
    return stats


# --- 4. Planche 1 : EDA ---------------------------------------------------
def planche_eda(df: pd.DataFrame, stats: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # (a) Preuve que les prix varient : CV par catégorie
    top = stats.head(10).sort_values("cv_prix")
    ax1.barh(top.index.str.replace("_", " "), top["cv_prix"], color=NAVY)
    ax1.set_title("Les prix varient bien selon la catégorie", fontweight="bold")
    ax1.set_xlabel("Coefficient de variation du prix (σ / moyenne)")

    # (b) Preuve que le volume réagit : nuage log-prix / log-quantité (pooled)
    lp, lq = np.log(df["unit_price"]), np.log(df["qty"])
    ax2.scatter(lp, lq, s=8, alpha=0.15, color=GREY)
    # droite de tendance (pente ≈ élasticité globale, aperçu seulement)
    b1, b0 = np.polyfit(lp, lq, 1)
    xs = np.linspace(lp.min(), lp.max(), 50)
    ax2.plot(xs, b0 + b1 * xs, color=GOLD, lw=2.5,
             label=f"pente ≈ {b1:.2f} (élasticité globale)")
    ax2.set_title("Le volume décroît quand le prix monte", fontweight="bold")
    ax2.set_xlabel("ln(prix unitaire)"); ax2.set_ylabel("ln(quantité)")
    ax2.legend(frameon=False)

    fig.suptitle("Élasticité-prix — Exploration des données",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "01_eda_prix_volume.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"\nPlanche sauvegardée : {out}")


# --- Pipeline -------------------------------------------------------------
def main() -> None:
    df = charger(DATA)
    df = nettoyer(df)
    stats = variation_prix(df)
    planche_eda(df, stats)

    df.to_csv("data/retail_clean.csv", index=False)
    print("Données propres écrites : data/retail_clean.csv")


if __name__ == "__main__":
    main()