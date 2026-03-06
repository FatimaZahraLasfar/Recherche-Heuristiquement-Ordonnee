"""
=============================================================================
astar.py — Module de Planification Heuristique sur Grille 2D
=============================================================================
Mini-projet : Planification Robuste sur Grille — A* + Chaînes de Markov

Ce module implémente :
  - Heuristiques : Manhattan (admissible + cohérente), Euclidienne, h=0
  - Algorithme générique Best-First Search → UCS, Greedy, A*, Weighted A*
  - Structures : OPEN = tas binaire min (heapq), CLOSED = ensemble (hash set)
  - 3 grilles de test : facile (8x8), moyenne (12x12), difficile (15x15)

Garanties théoriques :
  - A* avec h admissible + cohérente : optimal + chaque état développé ≤ 1 fois
  - UCS : optimal pour tous coûts positifs
  - Greedy : rapide mais non-optimal en général
  - Weighted A* (w>1) : ε-optimal, coût ≤ w × coût*

Complexité A* :
  - Temps  : O(b^d) dans le pire cas
  - Espace : O(b^d) — tas OPEN + ensemble CLOSED
=============================================================================
"""

import heapq
import time
from typing import Callable, Dict, List, Optional, Tuple

# ─── Types ────────────────────────────────────────────────────────────────────
State      = Tuple[int, int]   # (ligne, colonne)
Grid       = List[List[int]]   # 0=libre, 1=obstacle
HeuristicFn = Callable[[State, State], float]

# ─── Déplacements 4-voisins ───────────────────────────────────────────────────
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # haut, bas, gauche, droite


# =============================================================================
# HEURISTIQUES
# =============================================================================

def manhattan(p: State, goal: State) -> float:
    """
    Distance de Manhattan — heuristique ADMISSIBLE et COHÉRENTE pour grilles 4-voisins.

    Admissibilité : h(n) ≤ h*(n) car tout chemin nécessite au minimum
                   |dx|+|dy| déplacements unitaires.
    Cohérence    : h(n) ≤ c(n,n') + h(n') — satisfait l'inégalité triangulaire.
    Conséquence  : A* avec Manhattan n'explore jamais deux fois le même état.
    """
    return abs(p[0] - goal[0]) + abs(p[1] - goal[1])


def euclidean(p: State, goal: State) -> float:
    """
    Distance Euclidienne — ADMISSIBLE mais NON cohérente sur grille 4-voisins.

    Admissible car tout chemin sur grille est ≥ distance euclidienne.
    Non cohérente : peut nécessiter de ré-ouvrir des états fermés.
    Moins informative que Manhattan sur grille 4-voisins (sous-estime davantage).
    """
    return ((p[0] - goal[0])**2 + (p[1] - goal[1])**2) ** 0.5


def h_zero(p: State, goal: State) -> float:
    """
    Heuristique nulle — réduit A* à UCS (Uniform Cost Search).
    Admissible (h≡0 ≤ h* toujours).
    Non informative : aucun guidage vers le but.
    """
    return 0.0


# =============================================================================
# RÉSULTAT DE RECHERCHE
# =============================================================================

class SearchResult:
    """Encapsule tous les résultats d'une recherche heuristique."""

    def __init__(self, path, cost, nodes_expanded, open_max_size, elapsed_ms,
                 algorithm="A*", heuristic_name="manhattan"):
        self.path           = path            # Liste d'états ou None
        self.cost           = cost            # Coût total (inf si aucun chemin)
        self.nodes_expanded = nodes_expanded  # Nœuds développés (CLOSED)
        self.open_max_size  = open_max_size   # Taille max de OPEN (mémoire)
        self.elapsed_ms     = elapsed_ms      # Temps en millisecondes
        self.algorithm      = algorithm
        self.heuristic_name = heuristic_name

    @property
    def path_length(self):
        return len(self.path) if self.path else 0

    def __str__(self):
        status = f"coût={self.cost:.1f}, long.={self.path_length}" if self.path else "ÉCHEC"
        return (f"[{self.algorithm}/{self.heuristic_name}] {status} | "
                f"nœuds={self.nodes_expanded} | mémoire={self.open_max_size} | "
                f"temps={self.elapsed_ms:.3f}ms")


# =============================================================================
# VOISINAGE
# =============================================================================

def get_neighbors(state: State, grid: Grid) -> List[Tuple[State, float]]:
    """
    Retourne les voisins valides (4-connectivité) avec coût d'arc.

    Modèle de coût : cellule libre standard → coût = 1.
    Un voisin est invalide si : hors bornes OU obstacle (grid[r][c] == 1).
    """
    rows, cols = len(grid), len(grid[0])
    x, y = state
    result = []
    for dx, dy in MOVES:
        nx, ny = x + dx, y + dy
        if 0 <= nx < rows and 0 <= ny < cols and grid[nx][ny] != 1:
            result.append(((nx, ny), 1.0))
    return result


# =============================================================================
# ALGORITHME BEST-FIRST SEARCH GÉNÉRIQUE
# =============================================================================

def best_first_search(grid: Grid, start: State, goal: State,
                      heuristic: HeuristicFn = manhattan,
                      weight: float = 1.0,
                      mode: str = "astar",
                      algo_name: str = "A*") -> SearchResult:
    """
    Algorithme générique de recherche Best-First sur grille 2D.

    Unifie UCS, Greedy et A* via la fonction d'évaluation f(n) :
      - UCS    (mode="ucs")    : f(n) = g(n)
      - Greedy (mode="greedy") : f(n) = h(n)
      - A*     (mode="astar")  : f(n) = g(n) + h(n)
      - WA*    (weight=w>1)    : f(n) = g(n) + w·h(n)

    Structure OPEN : tas binaire min — O(log n) insertion/extraction.
    Structure CLOSED : ensemble Python (hash set) — O(1) appartenance.

    Paramètres
    ----------
    grid      : grille 2D (0=libre, 1=obstacle)
    start     : état initial
    goal      : état but
    heuristic : fonction h(state, goal) → float
    weight    : pondération de h (1.0=A* standard, >1=Weighted A*)
    mode      : "ucs" | "greedy" | "astar"
    algo_name : label pour l'affichage

    Retourne : SearchResult avec chemin, coût, statistiques
    """
    t_start = time.perf_counter()

    # ── Fonction d'évaluation f(g, h) ─────────────────────────────────────
    if   mode == "ucs":    f_eval = lambda g, h: g
    elif mode == "greedy": f_eval = lambda g, h: h
    else:                  f_eval = lambda g, h: g + weight * h

    # ── Initialisation ─────────────────────────────────────────────────────
    h0 = heuristic(start, goal)
    # Entrée OPEN : (f, g, état, parent) — tri lexicographique (f, g)
    open_heap = [(f_eval(0.0, h0), 0.0, start, None)]
    heapq.heapify(open_heap)

    # came_from[état] = (parent, coût_g) pour reconstruire le chemin
    came_from: Dict[State, Tuple] = {start: (None, 0.0)}

    closed = set()          # États complètement développés
    nodes_expanded = 0
    open_max_size  = 1

    # ── Boucle principale ──────────────────────────────────────────────────
    while open_heap:
        open_max_size = max(open_max_size, len(open_heap))
        f, g, state, _parent = heapq.heappop(open_heap)

        # Entrée obsolète (état déjà développé avec un g plus faible)
        if state in closed:
            continue

        closed.add(state)
        nodes_expanded += 1

        # ── Test du but ────────────────────────────────────────────────────
        if state == goal:
            path = _reconstruct_path(came_from, goal)
            return SearchResult(
                path=path, cost=g, nodes_expanded=nodes_expanded,
                open_max_size=open_max_size,
                elapsed_ms=(time.perf_counter() - t_start) * 1000,
                algorithm=algo_name, heuristic_name=heuristic.__name__,
            )

        # ── Expansion ─────────────────────────────────────────────────────
        for neighbor, arc_cost in get_neighbors(state, grid):
            if neighbor in closed:
                continue
            new_g = g + arc_cost
            if neighbor not in came_from or new_g < came_from[neighbor][1]:
                came_from[neighbor] = (state, new_g)
                h_val = heuristic(neighbor, goal)
                heapq.heappush(open_heap, (f_eval(new_g, h_val), new_g, neighbor, state))

    # Aucun chemin trouvé
    return SearchResult(
        path=None, cost=float("inf"), nodes_expanded=nodes_expanded,
        open_max_size=open_max_size,
        elapsed_ms=(time.perf_counter() - t_start) * 1000,
        algorithm=algo_name, heuristic_name=heuristic.__name__,
    )


def _reconstruct_path(came_from: Dict, goal: State) -> List[State]:
    """Remonte les parents depuis GOAL jusqu'à s0 pour reconstruire le chemin."""
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = came_from[cur][0]
    path.reverse()
    return path


# =============================================================================
# INTERFACES SIMPLIFIÉES
# =============================================================================

def ucs(grid, start, goal):
    """Uniform Cost Search — f(n)=g(n). Optimal, non informé."""
    return best_first_search(grid, start, goal, h_zero, mode="ucs", algo_name="UCS")

def greedy(grid, start, goal, heuristic=manhattan):
    """Greedy Best-First — f(n)=h(n). Rapide, non-optimal en général."""
    return best_first_search(grid, start, goal, heuristic, mode="greedy", algo_name="Greedy")

def astar(grid, start, goal, heuristic=manhattan, weight=1.0):
    """
    A* standard (weight=1) ou Weighted A* (weight>1).
    Optimal si h admissible et weight=1.
    ε-optimal si weight>1 : coût ≤ weight × coût_optimal.
    """
    name = f"A*(w={weight})" if weight != 1.0 else "A*"
    return best_first_search(grid, start, goal, heuristic, weight=weight,
                             mode="astar", algo_name=name)


# =============================================================================
# GRILLES DE TEST PRÉDÉFINIES
# =============================================================================

def make_grid_easy():
    """
    Grille facile 8×8 — obstacle en forme de L.
    Chemin A* court, peu d'obstacles (12.5%).
    Retourne (grid, start=(0,0), goal=(7,7))
    """
    g = [[0]*8 for _ in range(8)]
    for r, c in [(1,2),(2,2),(3,2),(4,2),(4,3),(4,4),(2,5),(3,5)]:
        g[r][c] = 1
    return g, (0, 0), (7, 7)


def make_grid_medium():
    """
    Grille moyenne 12×12 — mur vertical (col 5) avec passage + mur horizontal.
    Deux passages étroits créant un corridor. Obstacles : 10.4%.
    Retourne (grid, start=(0,0), goal=(11,11))
    """
    g = [[0]*12 for _ in range(12)]
    for r in range(0, 9):
        g[r][5] = 1
    g[5][5] = 0          # Passage vertical
    for c in range(3, 12):
        g[8][c] = 1
    g[8][11] = 0         # Passage horizontal
    return g, (0, 0), (11, 11)


def make_grid_hard():
    """
    Grille difficile 15×15 — labyrinthe à 3 murs alternés (zigzag).
    Obstacles : 16.4%. Chemin optimal de coût 50.
    Retourne (grid, start=(0,0), goal=(14,14))
    """
    g = [[0]*15 for _ in range(15)]
    for c in range(0, 13): g[3][c] = 1   # Mur 1 — passage à droite
    for c in range(2, 15): g[7][c] = 1   # Mur 2 — passage à gauche
    g[7][2] = 0
    for c in range(0, 12): g[11][c] = 1  # Mur 3 — passage à droite
    return g, (0, 0), (14, 14)


# =============================================================================
# UTILITAIRES
# =============================================================================

def grid_info(grid):
    """Retourne un résumé statistique de la grille."""
    R, C = len(grid), len(grid[0])
    obs = sum(grid[r][c] == 1 for r in range(R) for c in range(C))
    return {"rows": R, "cols": C, "total": R*C, "obstacles": obs,
            "free": R*C - obs, "obs_ratio": obs/(R*C)}


# =============================================================================
# DÉMONSTRATION (exécution directe)
# =============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("  astar.py — Démonstration")
    print("=" * 65)

    grids = [
        ("Facile  (8×8)",   make_grid_easy()),
        ("Moyenne (12×12)", make_grid_medium()),
        ("Difficile(15×15)",make_grid_hard()),
    ]

    for gname, (grid, start, goal) in grids:
        info = grid_info(grid)
        print(f"\n  {gname} | {info['free']} cellules libres | "
              f"{info['obs_ratio']*100:.0f}% obstacles")
        for name, res in [
            ("UCS",    ucs(grid, start, goal)),
            ("Greedy", greedy(grid, start, goal, manhattan)),
            ("A*",     astar(grid, start, goal, manhattan)),
            ("WA*(2)", astar(grid, start, goal, manhattan, weight=2.0)),
        ]:
            print(f"    {name:8s} → {res}")
