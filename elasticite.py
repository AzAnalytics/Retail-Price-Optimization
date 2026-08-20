"""
elasticite.py — Flagship Élasticité-prix (version effets fixes)
Étape 4-5 : élasticité naïve vs corrigée + reco pricing.

Idée : la régression naïve mélange des produits différents dans une même
catégorie -> biais (élasticités positives, économiquement impossibles).
On corrige avec des effets fixes produit C(product_id) : l'élasticité est
alors mesurée À PRODUIT CONSTANT (variation de prix du même produit).

Sorties :
  figures/02_elasticite_naif_vs_corrige.png   (l'histoire)
  figures/03_reco_pricing.png                 (la matrice de décision)
  reports/elasticites.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

# --- Paramètres -----------------------------------------------------------
HAUSSE = 0.10       # scénario testé : +10 % de prix
SEUIL_P = 0.05
N_MIN = 30          # points minimum par catégorie

NAVY, GOLD, GREY, RED = "#1b2a4a", "#c9a24b", "#8a8f98", "#a63d40"
plt.rcParams.update({
    "figure.dpi": 120, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})

RAW = Path("data/retail_price.csv")
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)
REP_DIR = Path("reports"); REP_DIR.mkdir(exist_ok=True)


# --- 1. Chargement + nettoyage (identique à analyse.py, + product_id) -----
def charger() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    df = df[["product_id", "product_category_name",
             "unit_price", "qty", "comp_1", "month"]].rename(
             columns={"product_category_name": "categorie"})
    cols = ["product_id", "categorie", "unit_price", "qty", "comp_1", "month"]
    df = df.dropna(subset=cols)
    df = df[(df["unit_price"] > 0) & (df["qty"] > 0) & (df["comp_1"] > 0)].copy()
    for c in ["unit_price", "qty"]:
        lo, hi = df[c].quantile([0.01, 0.99])
        df = df[df[c].between(lo, hi)]
    df["ln_qty"] = np.log(df["qty"])
    df["ln_price"] = np.log(df["unit_price"])
    df["ln_comp"] = np.log(df["comp_1"])
    tailles = df["categorie"].value_counts()
    cats_ok = tailles[tailles >= N_MIN].index
    df = df[df["categorie"].isin(cats_ok)].copy()
    print(f"{len(df)} lignes, {df['categorie'].nunique()} catégories, "
          f"{df['product_id'].nunique()} produits")
    return df

# --- 2. Élasticité NAÏVE (une régression par catégorie, sans FE produit) --
def elasticite_naive(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for cat, g in df.groupby("categorie"):
        m = smf.ols("ln_qty ~ ln_price + ln_comp + C(month)", data=g).fit()
        out.append({"categorie": cat,
                    "elast_naif": m.params["ln_price"],
                    "p_naif": m.pvalues["ln_price"]})
    return pd.DataFrame(out)


# --- 3. Élasticité CORRIGÉE (pooled + effets fixes produit + pentes/cat) --
def elasticite_corrigee(df: pd.DataFrame) -> pd.DataFrame:
    m = smf.ols(
        "ln_qty ~ ln_price + ln_price:C(categorie) + ln_comp "
        "+ C(product_id) + C(month)", data=df).fit()

    ref = sorted(df["categorie"].unique())[0]
    out = []
    for cat in sorted(df["categorie"].unique()):
        expr = ("ln_price" if cat == ref
                else f"ln_price + ln_price:C(categorie)[T.{cat}]")
        tt = m.t_test(expr)
        est = float(np.ravel(tt.effect)[0])
        se = float(np.ravel(tt.sd)[0])
        pval = float(np.ravel(tt.pvalue)[0])
        out.append({"categorie": cat, "elast_corr": est,
                    "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
                    "p_corr": pval})
    print(f"R² global (modèle à effets fixes) : {m.rsquared:.3f}")
    return pd.DataFrame(out)


# --- 4. Simulation pricing sur l'élasticité corrigée ----------------------
def simuler(res: pd.DataFrame) -> pd.DataFrame:
    e = res["elast_corr"]
    res["var_volume_%"] = ((1 + HAUSSE) ** e - 1) * 100
    res["var_CA_%"] = ((1 + HAUSSE) ** (1 + e) - 1) * 100
    res["retenue"] = (res["p_corr"] < SEUIL_P) & (res["elast_corr"] < 0)
    res["reco"] = np.where(res["elast_corr"] > -1,
                           "Monter les prix", "Ne pas toucher / baisser")
    return res


# --- 5. Planche 2 : naïf vs corrigé (l'histoire du flagship) --------------
# --- 5. Planche 2 : naïf vs corrigé (l'histoire du flagship) --------------
def planche_comparaison(res: pd.DataFrame) -> None:
    d = res.sort_values("elast_corr")
    y = np.arange(len(d)); h = 0.38
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.7 * len(d))))
    ax.barh(y + h/2, d["elast_naif"], h, color=GREY, label="Naïf (biaisé)")
    ax.barh(y - h/2, d["elast_corr"], h, color=NAVY,
            label="Corrigé (effets fixes produit)")
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(-1, color=RED, ls="--", lw=1.3)
    ax.set_yticks(y); ax.set_yticklabels(d["categorie"].str.replace("_", " "))
    ax.set_xlabel("Élasticité-prix")
    ax.set_title("Le modèle naïf ment : plusieurs élasticités positives.\n"
                 "Les effets fixes produit rétablissent le signe.",
                 fontweight="bold")
    ax.set_xlim(left=min(-1.5, d["elast_corr"].min() - 0.3))
    ax.legend(frameon=False, loc="upper left")           # zone vide = haut-gauche

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.16)                     # place pour la note
    fig.text(0.5, 0.03, "Magnitudes élevées = élasticité promotionnelle "
             "(variations de prix intra-produit ≈ promos)",
             ha="center", fontsize=8, color=GREY, style="italic")

    out = FIG_DIR / "02_elasticite_naif_vs_corrige.png"
    fig.savefig(out, bbox_inches="tight"); print(f"Planche : {out}")

# --- 6. Planche 3 : matrice de décision (élasticité corrigée) -------------
def planche_reco(res: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    xmin = min(res["elast_corr"].min() - 0.2, -1.2)
    ax.axvspan(xmin, -1, color=RED, alpha=0.06)
    ax.axvspan(-1, res["elast_corr"].max() + 0.2, color=GOLD, alpha=0.08)
    ax.axvline(-1, color=RED, ls="--", lw=1.3)
    ax.axhline(0, color=GREY, lw=1)

    for _, r in res.iterrows():
        signif = r["retenue"]
        ax.scatter(r["elast_corr"], r["var_CA_%"], s=95,
                   color=NAVY if signif else GREY, zorder=3)
        ax.annotate(r["categorie"].replace("_", " "),
                    (r["elast_corr"], r["var_CA_%"]),
                    xytext=(6, 4), textcoords="offset points", fontsize=9,
                    color="black" if signif else GREY)
    ax.text(0.98, 0.04, "Pouvoir de prix", transform=ax.transAxes,
            ha="right", color=GOLD, fontweight="bold")
    ax.text(0.02, 0.04, "Zone danger", transform=ax.transAxes,
            ha="left", color=RED, fontweight="bold")
    ax.set_title(f"Où augmenter les prix ? Effet simulé d'une hausse de "
                 f"+{int(HAUSSE*100)} %  (gris = non significatif)",
                 fontweight="bold")
    ax.set_xlabel("Élasticité-prix corrigée")
    ax.set_ylabel(f"Variation de CA estimée pour +{int(HAUSSE*100)} % (%)")
    fig.tight_layout()
    out = FIG_DIR / "03_reco_pricing.png"
    fig.savefig(out, bbox_inches="tight"); print(f"Planche : {out}")


# --- 7. Trophée -----------------------------------------------------------
def trophee(res: pd.DataFrame) -> None:
    flips = ((res["elast_naif"] > 0) & (res["elast_corr"] < 0)).sum()
    naif_hausse = (res["elast_naif"] > -1).sum()      # naïf = "monter les prix"
    sig = res[res["retenue"]]
    elastiques = sig[sig["elast_corr"] < -1]
    pouvoir_prix = sig[sig["elast_corr"] > -1]        # inélastique + significatif

    print("\n" + "=" * 62)
    print("TROPHÉE")
    print(f"Le modèle NAÏF recommande d'augmenter les prix sur "
          f"{naif_hausse}/{len(res)} catégories.")
    print(f"Corrigé (effets fixes produit) : {flips} catégorie(s) passent "
          f"d'une élasticité positive (absurde) à négative.")
    print(f"{len(elastiques)}/{len(sig)} catégories significatives sont "
          f"FORTEMENT élastiques (|e|>1) : +10 % de prix = perte de CA.")
    if pouvoir_prix.empty:
        print("Aucune catégorie ne montre de vrai pouvoir de prix "
              "(inélastique + significatif).")
    else:
        b = pouvoir_prix.loc[pouvoir_prix["elast_corr"].idxmax()]
        print(f"Seul pouvoir de prix : {b['categorie'].replace('_',' ')} "
              f"(e={b['elast_corr']:.2f}) -> +10 % = {b['var_CA_%']:+.1f} % CA.")
    print("=" * 62)


# --- Pipeline -------------------------------------------------------------
def main() -> None:
    df = charger()
    res = (elasticite_naive(df)
           .merge(elasticite_corrigee(df), on="categorie"))
    res = simuler(res)
    res.to_csv(REP_DIR / "elasticites.csv", index=False)
    print("\n" + res[["categorie", "elast_naif", "elast_corr",
                       "p_corr", "var_CA_%", "reco", "retenue"]]
          .round(3).to_string(index=False))
    planche_comparaison(res)
    planche_reco(res)
    trophee(res)


if __name__ == "__main__":
    main()