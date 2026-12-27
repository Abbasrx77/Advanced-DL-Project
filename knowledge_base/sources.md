# Sources de la base de connaissances

Toute source ajoutée dans `knowledge_base/raw/` doit être référencée ici **avant** d'être ingérée.
Ne garder que des documents dont la licence autorise la réutilisation.

## Documents versionnés (`knowledge_base/raw/`)

| Fichier | Document | URL | Licence | Classes EuroSAT | Date de consultation |
|---------|----------|-----|---------|-----------------|----------------------|
| `clc_112_discontinuous_urban_fabric.md` | CORINE Land Cover 1.1.2 Discontinuous urban fabric | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-112.html | Copernicus (accès libre, complet et ouvert) | Residential | 27/12/2026 |
| `clc_121_industrial_commercial_units.md` | CORINE Land Cover 1.2.1 Industrial or commercial units and public facilities | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-121.html | Copernicus (accès libre, complet et ouvert) | Industrial | 27/12/2026 |
| `clc_122_road_rail_networks.md` | CORINE Land Cover 1.2.2 Road and rail networks and associated land | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-122.html | Copernicus (accès libre, complet et ouvert) | Highway | 27/12/2026 |
| `clc_211_arable_land.md` | CORINE Land Cover 2.1.1 Non-irrigated arable land | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-211.html | Copernicus (accès libre, complet et ouvert) | AnnualCrop | 27/12/2026 |
| `clc_221_vineyards.md` | CORINE Land Cover 2.2.1 Vineyards | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-221.html | Copernicus (accès libre, complet et ouvert) | PermanentCrop | 27/12/2026 |
| `clc_222_fruit_trees_berries.md` | CORINE Land Cover 2.2.2 Fruit tree and berry plantations | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-222.html | Copernicus (accès libre, complet et ouvert) | PermanentCrop | 27/12/2026 |
| `clc_231_pastures.md` | CORINE Land Cover 2.3.1 Pastures, meadows and other permanent grasslands under agricultural use | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-231.html | Copernicus (accès libre, complet et ouvert) | Pasture | 27/12/2026 |
| `clc_311_broad_leaved_forest.md` | CORINE Land Cover 3.1.1 Broad-leaved forest | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-311.html | Copernicus (accès libre, complet et ouvert) | Forest | 27/12/2026 |
| `clc_312_coniferous_forest.md` | CORINE Land Cover 3.1.2 Coniferous forest | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-312.html | Copernicus (accès libre, complet et ouvert) | Forest | 27/12/2026 |
| `clc_321_natural_grassland.md` | CORINE Land Cover 3.2.1 Natural grassland | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-321.html | Copernicus (accès libre, complet et ouvert) | HerbaceousVegetation | 27/12/2026 |
| `clc_511_water_courses.md` | CORINE Land Cover 5.1.1 Water courses | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-511.html | Copernicus (accès libre, complet et ouvert) | River | 27/12/2026 |
| `clc_512_water_bodies.md` | CORINE Land Cover 5.1.2 Water bodies | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-512.html | Copernicus (accès libre, complet et ouvert) | SeaLake | 27/12/2026 |
| `clc_523_sea_ocean.md` | CORINE Land Cover 5.2.3 Sea and ocean | https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-523.html | Copernicus (accès libre, complet et ouvert) | SeaLake | 27/12/2026 |
| `eurosat_readme.md` | EuroSAT: Land Use and Land Cover Classification with Sentinel-2 (official README) | https://github.com/phelber/EuroSAT | MIT | — | 27/12/2026 |
| `ndvi_wikipedia.md` | Normalized difference vegetation index (Wikipedia) | https://en.wikipedia.org/w/index.php?title=Normalized_difference_vegetation_index&oldid=1370999071 | CC BY-SA 4.0 | — | 27/12/2026 |
| `project_confusions.md` | Confusions entre classes observées dans le projet (en cours de rédaction, pas encore indexé) | — | document du projet | toutes | 27/12/2026 |
| `project_dataset.md` | Le jeu de données EuroSAT utilisé dans le projet | — | document du projet | toutes | 27/12/2026 |
| `sentinel2_wikipedia.md` | Sentinel-2 (Wikipedia) | https://en.wikipedia.org/w/index.php?title=Sentinel-2&oldid=1387286813 | CC BY-SA 4.0 | — | 27/12/2026 |

**Adaptations.** Les pages ont été converties en texte Markdown : menus, images, références et liens
retirés. Dans les fiches CORINE, l'onglet « Generalisation » (règles de dessin des cartes) n'est pas
repris, et le nom de la classe est ajouté après chaque code cité, par exemple « class 313 (Mixed
forest) ». Dans l'article Sentinel-2, le tableau des bandes est réécrit en une phrase par bande. Dans
l'article NDVI, la formule est réécrite en texte.

**Attributions.**

- Fiches CORINE : Copernicus Land Monitoring Service, Agence européenne pour l'environnement.
  Conditions : https://land.copernicus.eu/en/data-policy . L'Union européenne ne cautionne pas ce projet.
- Articles Wikipédia : leurs contributeurs, sous CC BY-SA 4.0
  (https://creativecommons.org/licenses/by-sa/4.0/). Les textes adaptés restent sous cette licence.
  L'URL pointe vers la version exacte consultée.
- README EuroSAT : Patrick Helber et al., licence MIT.

## Document en usage local seulement (`knowledge_base/local/`, ignoré par Git)

| Document | URL | Licence |
|----------|-----|---------|
| Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification* | https://arxiv.org/abs/1709.00029 | arXiv, distribution non exclusive |

Cet article **n'est pas redistribué** : sa licence autorise arXiv à le diffuser, mais ne donne pas ce
droit aux lecteurs, et notre dépôt est public. `python -m src.rag.ingest` le télécharge depuis arXiv.
S'il est absent, l'ingestion continue sans lui.

## Correspondance CORINE ↔ EuroSAT

L'article EuroSAT définit ses classes à partir de l'*European Urban Atlas* et ne mentionne pas CORINE
Land Cover. La correspondance de la colonne « Classes EuroSAT » est donc **un choix de l'équipe**, avec
ses limites :

- **Échelle différente :** CORINE cartographie des zones d'au moins 25 ha et 100 m de large ; une image
  EuroSAT couvre 640 m × 640 m, soit environ 41 ha. Beaucoup de routes et de rivières visibles dans
  EuroSAT sont trop étroites pour CORINE.
- **Highway ↔ 1.2.2 :** la classe CORINE comprend aussi les voies ferrées et les gares.
- **Industrial ↔ 1.2.1 :** elle comprend aussi les commerces et les équipements publics.
- **Residential ↔ 1.1.2 :** le tissu urbain continu (1.1.1) n'est pas couvert.
- **PermanentCrop ↔ 2.2.1 et 2.2.2 :** les oliveraies (2.2.3) ne sont pas couvertes, alors que
  l'article EuroSAT les cite en exemple.
- **AnnualCrop ↔ 2.1.1 :** les terres irriguées (2.1.2) et les rizières (2.1.3) ne sont pas couvertes.
- **Forest ↔ 3.1.1 et 3.1.2 :** la forêt mélangée (3.1.3) n'est pas couverte.
- **HerbaceousVegetation ↔ 3.2.1 :** la limite avec Pasture (2.3.1) dépend de l'usage agricole, peu
  visible sur une image.
- **SeaLake ↔ 5.1.2 et 5.2.3 :** EuroSAT réunit en une classe ce que CORINE sépare.
