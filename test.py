import seaborn as sns

import cleanman as bold

# 1. Charger les 53 940 lignes du jeu de données 'diamonds'
df = sns.load_dataset("diamonds")

# 2. Lancer ton audit rapide à grande échelle !
bold.quick(df)

df["cut"] = df["cut"].astype(str)

# 3. Glisser quelques fautes de frappe dans la colonne 'cut' (qualité de taille)
df.loc[0, "cut"] = "ideal "
df.loc[1, "cut"] = "PREMIUM"
df.loc[2, "cut"] = "Very-Good"

# 4. Nettoyer avec doubles()
df = bold.doubles(df, "cut")
