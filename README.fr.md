# Segmentation de clientèle avec RFM et K-means

🇬🇧 [English version](README.md)

**Question :** peut-on répartir les clients d'une boutique britannique de cadeaux en ligne en groupes exploitables par une équipe marketing, à partir de leur seul historique d'achats ?

**Réponse :** oui. Quatre segments se dégagent de trois indicateurs par client (Récence, Fréquence, Montant). Résultat principal : **16 % des clients (les « Champions ») génèrent 65 % du chiffre d'affaires**, alors que 38 % des clients n'ont pas acheté depuis environ six mois.

Projet final de l'unité *Data Science with Python* (SQA, SCQF niveau 8), Diploma in Computing and IT, 2025. Refactorisé en 2026 sous forme de paquet réutilisable.

## Résultats (4 338 clients)

| Segment | Clients | Part | Récence médiane | Commandes (médiane) | Dépense médiane | Part du CA |
|---|---|---|---|---|---|---|
| **Champions** | 699 | 16 % | 8 jours | 10 | 3 750 £ | **65 %** |
| **À risque** | 1 178 | 27 % | 54 jours | 4 | 1 352 £ | 24 % |
| **Prometteurs** | 826 | 19 % | 16 jours | 2 | 480 £ | 5 % |
| **Perdus** | 1 635 | 38 % | 173 jours | 1 | 297 £ | 6 % |

Actions suggérées : fidéliser les Champions (accès anticipé, sans remises) ; reconquérir les clients À risque avant qu'ils ne deviennent Perdus ; encourager les Prometteurs à passer une deuxième et une troisième commande.

![Segments](figures/segments.png)
![Profils des segments](figures/profiles.png)

### Remarque honnête sur la qualité des clusters

Silhouette = **0,34**, Davies-Bouldin = 1,01, stabilité par bootstrap (ARI) = 0,86. Les données RFM réelles forment un continuum et non des groupes bien séparés : une silhouette de 0,3 à 0,4 est donc normale. La première version du projet affichait 0,45, mais en supprimant 15 % des clients (les plus gros) comme « valeurs aberrantes ». La version actuelle conserve tout le monde : le score est plus bas, mais le résultat est plus utile. Voir [reports/methodology.md](reports/methodology.md) (en anglais).

## Ce qui a changé par rapport à la v1, et pourquoi

| v1 | Maintenant | Pourquoi |
|---|---|---|
| Suppression des clients hors de 1,5 × IQR (4 371 → 3 681) | Transformation `log1p`, tous les clients conservés | Les clients supprimés sont les plus précieux |
| k = 3 choisi au coude | k = 4, choisi avec la silhouette, la stabilité bootstrap et l'utilité métier | La silhouette seule donne k = 2 (actifs/inactifs), trop grossier |
| Clusters 0, 1, 2 | Segments nommés d'après leur profil RFM | Conclusion lisible directement |
| Exemple « nouveau client » ré-entraînait le modèle | Un seul `Pipeline` scikit-learn (log → standardisation → K-means) | Pas d'incohérence entre entraînement et prédiction |
| Tout dans un notebook de 7 Mo | Paquet `src/` + script + notebook léger | Reproductible et lisible |

## Données

[UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (Chen, 2015) : 541 909 lignes de transactions, détaillant britannique de cadeaux, du 1er déc. 2010 au 9 déc. 2011. Source et licence : [data/README.md](data/README.md).

Nettoyage : 135 080 lignes sans identifiant client, 5 225 doublons, 8 872 annulations et 40 lignes à quantité ou prix non positif supprimées → 392 692 lignes, 4 338 clients.

## Structure du dépôt

```
├── data/raw/online_retail.xlsx      données d'entrée
├── src/customer_segmentation/       data.py, rfm.py, model.py, plots.py
├── scripts/run_pipeline.py          une commande régénère tout
├── notebooks/customer_segmentation.ipynb   pas à pas
├── reports/                         methodology.md, tableaux CSV, metrics.json
├── figures/                         graphiques générés
└── requirements.txt
```

## Exécution

```powershell
pip install -r requirements.txt
python scripts/run_pipeline.py        # --k 3 ou --k 5 pour d'autres valeurs
```

## Limites et suite

- **Pas de vérité terrain** : validation par métriques internes et stabilité, pas par résultats commerciaux (idéalement un test A/B).
- **Une seule année**, une seule boutique : généralisation incertaine.
- **Les retours sont exclus** et non déduits : le montant est une dépense brute.
- **K-means suppose des clusters à peu près sphériques** ; un modèle de mélange gaussien serait une comparaison naturelle.
