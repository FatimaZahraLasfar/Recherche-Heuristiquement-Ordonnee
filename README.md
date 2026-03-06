# Planification Robuste sur Grille : A* + Chaînes de Markov

Ce projet implémente une approche hybride pour la planification de trajectoires sur une grille 2D avec obstacles, combinant la recherche heuristique **A*** (et ses variantes UCS, Greedy, Weighted A*) avec l'analyse probabiliste par **chaînes de Markov** pour modéliser l'incertitude d'exécution.  
Il a été réalisé dans le cadre du mini-projet de la filière SDIA, sous l'encadrement de M. Mestari.

## Fonctionnalités

- **Recherche heuristique** : implémentation générique de Best-First Search supportant UCS, Greedy, A* et Weighted A*.
- **Heuristiques** : Manhattan (admissible et cohérente), Euclidienne, h=0.
- **Grilles de test** : trois grilles prédéfinies (facile 8×8, moyenne 12×12, difficile 15×15).
- **Chaîne de Markov** : construction de la matrice de transition P à partir d’un chemin A* et d’un paramètre d’incertitude ε.
- **Analyse Markovienne** : calcul de π(n) = π(0)·Pⁿ, identification des classes de communication (algorithme de Kosaraju), analyse d’absorption (matrice fondamentale, probabilités et temps moyens).
- **Simulation Monte‑Carlo** : génération de trajectoires, estimation des probabilités d’atteinte du but et distribution des temps de réussite.
- **Génération de figures** : script `experiments.py` produisant les 10 figures du rapport (comparaisons d’algorithmes, impact de ε, analyse des classes, validation MC, etc.).

## Structure du dépôt
```
Recherche Heuristiquement Ordonnee
├── astar.py # Algorithmes de recherche heuristique (A, UCS, Greedy, WA)
├── markov.py # Construction et analyse de la chaîne de Markov
├── experiments.py # Script complet générant toutes les figures (format PNG)
└── figures/ # Dossier de sortie des images 
```

## Prérequis

- Python 3.8 ou supérieur
- Bibliothèques Python :
  - `numpy`
  - `matplotlib`
  - `heapq` (inclus dans la bibliothèque standard)

Installez les dépendances avec :

```bash
pip install numpy matplotlib
```

## Utilisation
- Générer toutes les figures du rapport
- Exécutez simplement :
  
```bash
python experiments.py
```

## Tester les modules individuellement
```bash
python astar.py
```

```bash
python markov.py
```
