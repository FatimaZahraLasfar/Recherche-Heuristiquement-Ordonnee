"""
=============================================================================
markov.py — Modélisation Stochastique par Chaîne de Markov
=============================================================================
Mini-projet : Planification Robuste sur Grille — A* + Chaînes de Markov

Ce module implémente :
  1. Extraction de la politique depuis un chemin A*
  2. Construction de la matrice P stochastique (avec vérification)
  3. Calcul analytique de π(n) = π(0)·Pⁿ  (Chapman-Kolmogorov)
  4. Analyse d'absorption : N=(I-Q)⁻¹, B=N·R, t=N·1
  5. Identification des classes de communication (Kosaraju)
  6. Simulation Monte-Carlo

Formalisme :
  Chaîne de Markov {X_n}_{n≥0} sur S = cellules_libres ∪ {GOAL, FAIL}
  P = (p_ij) stochastique par lignes : Σ_j p_ij = 1  ∀i
  Modèle incertitude : prob(action voulue) = 1-ε,
                       prob(déviation latérale) = ε/2 chaque côté
=============================================================================
"""

import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

# ─── États spéciaux absorbants ────────────────────────────────────────────────
GOAL_STATE = "GOAL"   # Succès — p_{GOAL,GOAL} = 1
FAIL_STATE = "FAIL"   # Échec  — p_{FAIL,FAIL} = 1

# ─── Déviations latérales par direction principale ────────────────────────────
# Format : direction → [principale, latérale_gauche, latérale_droite]
LATERALS = {
    (-1,  0): [(-1,  0), (0, -1), (0,  1)],  # Haut   → West, East
    ( 1,  0): [( 1,  0), (0,  1), (0, -1)],  # Bas    → East, West
    ( 0, -1): [( 0, -1), (1,  0), (-1, 0)],  # Gauche → South, North
    ( 0,  1): [( 0,  1), (-1, 0), (1,  0)],  # Droite → North, South
}


# =============================================================================
# POLITIQUE DE NAVIGATION
# =============================================================================

def build_policy(path: List) -> Dict:
    """
    Dérive la politique déterministe depuis le chemin A*.

    Pour chaque état s_i du chemin (sauf le dernier) :
        π(s_i) = direction vers s_{i+1} = (Δrow, Δcol)
    Le dernier état du chemin a l'action (0,0) → redirigé vers GOAL.

    Paramètres : path — liste ordonnée d'états de s0 au but
    Retourne   : Dict[état → (Δrow, Δcol)]
    """
    policy = {}
    for i in range(len(path) - 1):
        dr = path[i+1][0] - path[i][0]
        dc = path[i+1][1] - path[i][1]
        policy[path[i]] = (dr, dc)
    policy[path[-1]] = (0, 0)   # État but → GOAL
    return policy


def _apply_action(state: Tuple, action: Tuple, grid: List) -> Tuple:
    """
    Applique une action avec rebond sur obstacle/bord.
    Si la cellule cible est invalide, l'agent reste sur place.
    """
    R, C = len(grid), len(grid[0])
    nr, nc = state[0] + action[0], state[1] + action[1]
    if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != 1:
        return (nr, nc)
    return state  # rebond


# =============================================================================
# CONSTRUCTION DE LA MATRICE DE TRANSITION P
# =============================================================================

def build_transition_matrix(grid: List, policy: Dict, epsilon: float):
    """
    Construit la matrice de transition stochastique P.

    Modèle d'incertitude paramétré par ε ∈ [0,1] :
      - prob(action voulue)          = 1 − ε
      - prob(déviation latérale 1)   = ε/2
      - prob(déviation latérale 2)   = ε/2
      Collision → rebond : probabilité ajoutée à p_{ii}

    États spéciaux :
      - GOAL, FAIL : absorbants (p_{GOAL,GOAL} = p_{FAIL,FAIL} = 1)
      - États hors politique : p_{ii} = 1 (attente)
      - États but dans politique : transition vers GOAL

    Paramètres
    ----------
    grid    : grille 2D
    policy  : politique π(état) → action, issue de build_policy()
    epsilon : taux de déviation ε ∈ [0, 1]

    Retourne
    --------
    P          : np.ndarray (n×n) matrice stochastique
    states     : List d'états (ordre des lignes/colonnes de P)
    state_idx  : Dict[état → indice] dans P

    Raises
    ------
    ValueError si epsilon ∉ [0, 1]
    AssertionError si P n'est pas stochastique (sommes ≠ 1 ± 1e-9)
    """
    if not (0.0 <= epsilon <= 1.0):
        raise ValueError(f"epsilon doit être dans [0,1], reçu : {epsilon}")

    R, C = len(grid), len(grid[0])

    # Liste des états : cellules libres + GOAL + FAIL
    free_cells = [(r, c) for r in range(R) for c in range(C) if grid[r][c] != 1]
    states = free_cells + [GOAL_STATE, FAIL_STATE]
    state_idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    P = np.zeros((n, n))

    # États but : ceux avec action (0,0) dans la politique
    goal_cells = {s for s, a in policy.items() if a == (0, 0) and isinstance(s, tuple)}

    for s in states:
        i = state_idx[s]

        # États absorbants → boucle sur eux-mêmes
        if s in (GOAL_STATE, FAIL_STATE):
            P[i, i] = 1.0
            continue

        # État but de la politique → GOAL
        if s in goal_cells:
            P[i, state_idx[GOAL_STATE]] = 1.0
            continue

        # État hors politique → reste sur place
        if s not in policy:
            P[i, i] = 1.0
            continue

        # ── Transitions probabilistes ──────────────────────────────────────
        action = policy[s]
        devs = LATERALS.get(action, [action])

        # Accumulation des probabilités (avec rebond possible)
        trans_probs = defaultdict(float)

        # Action principale : prob = 1 - ε
        s_main = _apply_action(s, devs[0], grid)
        trans_probs[s_main] += (1.0 - epsilon)

        # Déviations latérales : prob = ε/2 chacune
        if len(devs) >= 3 and epsilon > 0:
            for dev in devs[1:3]:
                s_dev = _apply_action(s, dev, grid)
                trans_probs[s_dev] += epsilon / 2.0

        # Remplissage de la ligne i de P
        for s_next, prob in trans_probs.items():
            if s_next in state_idx:
                P[i, state_idx[s_next]] += prob

    # ── Vérification stochasticité ──────────────────────────────────────────
    row_sums = P.sum(axis=1)
    max_err = np.abs(row_sums - 1.0).max()
    assert max_err < 1e-9, f"P non stochastique ! Erreur max = {max_err:.2e}"

    return P, states, state_idx


# =============================================================================
# CALCULS ANALYTIQUES
# =============================================================================

def compute_pi_n(pi0: np.ndarray, P: np.ndarray, n: int) -> np.ndarray:
    """
    Calcule π(n) = π(0) · Pⁿ par exponentiation matricielle.

    Équation de Chapman-Kolmogorov : P(m) = Pᵐ
    Distribution au pas n : π(n) = π(0) · Pⁿ

    Paramètres : pi0 — distribution initiale (vecteur ligne)
                 P   — matrice de transition
                 n   — nombre de pas
    Retourne   : vecteur π(n)
    """
    Pn = np.linalg.matrix_power(P, n)
    return pi0 @ Pn


def goal_probability_over_time(pi0: np.ndarray, P: np.ndarray,
                                state_idx: Dict, n_steps: int) -> List[float]:
    """
    Calcule P(X_n = GOAL) pour n = 0, 1, ..., n_steps.

    Méthode itérative π_{n+1} = π_n · P (plus efficace que P^n à chaque pas).

    Retourne : Liste de n_steps+1 probabilités d'être en GOAL au pas n.
    """
    idx_goal = state_idx.get(GOAL_STATE, -1)
    pi = pi0.copy()
    probs = []
    for _ in range(n_steps + 1):
        probs.append(float(pi[idx_goal]))
        pi = pi @ P
    return probs


# =============================================================================
# ANALYSE D'ABSORPTION
# =============================================================================

def absorption_analysis(P: np.ndarray, states: List, state_idx: Dict) -> Dict:
    """
    Analyse complète de l'absorption par décomposition canonique.

    Théorie (états absorbants = {GOAL, FAIL}) :
      Décomposition : P = [[I, 0], [R, Q]]
        Q (n_t × n_t) : transitions entre états transitoires
        R (n_t × n_a) : transitions des transitoires vers absorbants

      Matrice fondamentale : N = (I − Q)⁻¹
        N_ij = nombre moyen de visites en j depuis i (avant absorption)

      Probabilités d'absorption :
        B = N · R   →   B_ik = P(absorption en k | départ i)

      Temps moyen avant absorption :
        t = N · 1   →   t_i = E[T_abs | X_0 = i]

    Retourne : Dict avec clés 'prob_goal', 'prob_fail', 'mean_time',
               'N_fundamental', 'Q_matrix', 'R_matrix'
    """
    absorbing = {GOAL_STATE, FAIL_STATE}
    transient = [s for s in states if s not in absorbing]
    abso_list = [s for s in states if s in absorbing]

    if not transient or not abso_list:
        return {"prob_goal": {}, "prob_fail": {}, "mean_time": {}}

    ti = {s: i for i, s in enumerate(transient)}
    ai = {s: i for i, s in enumerate(abso_list)}
    nt, na = len(transient), len(abso_list)

    # Sous-matrices Q et R
    Q = np.zeros((nt, nt))
    R = np.zeros((nt, na))
    for s in transient:
        i = ti[s]; row = state_idx[s]
        for s2 in transient: Q[i, ti[s2]] = P[row, state_idx[s2]]
        for s2 in abso_list: R[i, ai[s2]] = P[row, state_idx[s2]]

    # Matrice fondamentale
    try:
        N = np.linalg.inv(np.eye(nt) - Q)
    except np.linalg.LinAlgError:
        return {"prob_goal": {}, "prob_fail": {}, "mean_time": {}}

    B = N @ R                    # Probabilités d'absorption
    t_mean = N @ np.ones(nt)    # Temps moyen

    prob_goal = {}
    prob_fail = {}
    mean_time = {}

    for i, s in enumerate(transient):
        mean_time[s] = float(t_mean[i])
        if GOAL_STATE in ai:
            prob_goal[s] = float(B[i, ai[GOAL_STATE]])
        if FAIL_STATE in ai:
            prob_fail[s] = float(B[i, ai[FAIL_STATE]])

    return {"prob_goal": prob_goal, "prob_fail": prob_fail,
            "mean_time": mean_time, "N_fundamental": N,
            "Q_matrix": Q, "R_matrix": R}


# =============================================================================
# CLASSES DE COMMUNICATION (Algorithme de Kosaraju)
# =============================================================================

def find_communication_classes(P: np.ndarray, states: List) -> List[Dict]:
    """
    Identifie toutes les classes de communication par l'algorithme de Kosaraju.

    Kosaraju = deux DFS sur graphe direct et transposé → Composantes
    Fortement Connexes (SCC). Complexité O(n + m).

    Classification d'une SCC :
      - Fermée (aucune transition sortante) + taille 1 + p_ii≈1 → "absorbant"
      - Fermée + taille > 1 → "récurrent"
      - Non-fermée (transitions sortantes) → "transitoire"

    Retourne : Liste de Dict avec clés 'states', 'type', 'size'
    """
    n = len(states)
    thr = 1e-12

    # Graphes direct et transposé
    adj  = [[] for _ in range(n)]
    radj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if P[i, j] > thr:
                adj[i].append(j)
                radj[j].append(i)

    # DFS 1 : ordre de fin sur graphe direct
    visited = [False] * n
    order   = []

    def dfs1(v):
        stack = [(v, iter(adj[v]))]
        visited[v] = True
        while stack:
            node, it = stack[-1]
            try:
                nxt = next(it)
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append((nxt, iter(adj[nxt])))
            except StopIteration:
                order.append(node)
                stack.pop()

    for v in range(n):
        if not visited[v]:
            dfs1(v)

    # DFS 2 : SCC sur graphe transposé
    visited2 = [False] * n
    sccs = []

    def dfs2(v, comp):
        stack = [v]
        visited2[v] = True
        while stack:
            nd = stack.pop()
            comp.append(nd)
            for p_ in radj[nd]:
                if not visited2[p_]:
                    visited2[p_] = True
                    stack.append(p_)

    for v in reversed(order):
        if not visited2[v]:
            comp = []
            dfs2(v, comp)
            sccs.append(comp)

    # Classification
    node2scc = {nd: i for i, scc in enumerate(sccs) for nd in scc}
    result = []

    for scc in sccs:
        closed = all(node2scc[j] == node2scc[scc[0]]
                     for i in scc for j in adj[i])
        state_names = frozenset(states[i] for i in scc)

        if closed:
            if len(scc) == 1 and P[scc[0], scc[0]] > 0.999:
                ctype = "absorbant"
            else:
                ctype = "récurrent"
        else:
            ctype = "transitoire"

        result.append({"states": state_names, "type": ctype, "size": len(scc)})

    return result


# =============================================================================
# SIMULATION MONTE-CARLO
# =============================================================================

def monte_carlo_simulation(P: np.ndarray, states: List, state_idx: Dict,
                            start, n_sim: int = 3000,
                            max_steps: int = 500,
                            epsilon: float = 0.0,
                            seed: int = 42) -> Dict:
    """
    Simule N trajectoires de la chaîne de Markov depuis l'état de départ.

    À chaque pas, l'état suivant est tiré selon P[état_courant, :].
    La trajectoire s'arrête à GOAL, FAIL, ou après max_steps (timeout).

    Paramètres
    ----------
    P         : matrice de transition
    states    : liste des états
    state_idx : correspondance état → indice
    start     : état de départ
    n_sim     : nombre de trajectoires
    max_steps : timeout par trajectoire
    epsilon   : taux d'incertitude (pour documentation)
    seed      : graine aléatoire (reproductibilité)

    Retourne : Dict avec clés prob_goal, prob_fail, prob_timeout,
               mean_time, std_time, times (liste des temps de succès)
    """
    rng = np.random.default_rng(seed)
    n   = len(states)
    i_goal  = state_idx.get(GOAL_STATE, -1)
    i_fail  = state_idx.get(FAIL_STATE, -2)
    i_start = state_idx[start]

    n_goal = 0; n_fail = 0; times = []

    for _ in range(n_sim):
        cur = i_start
        for step in range(1, max_steps + 1):
            cur = int(rng.choice(n, p=P[cur]))
            if cur == i_goal:
                n_goal += 1; times.append(step); break
            elif cur == i_fail:
                n_fail += 1; break

    n_timeout = n_sim - n_goal - n_fail

    return {
        "prob_goal"   : n_goal / n_sim,
        "prob_fail"   : n_fail / n_sim,
        "prob_timeout": n_timeout / n_sim,
        "mean_time"   : float(np.mean(times)) if times else float("inf"),
        "std_time"    : float(np.std(times))  if len(times) > 1 else 0.0,
        "times"       : times,
        "n_sim"       : n_sim,
        "epsilon"     : epsilon,
    }


# =============================================================================
# DÉMONSTRATION (exécution directe)
# =============================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from astar import astar, manhattan, make_grid_medium

    print("=" * 65)
    print("  markov.py — Démonstration")
    print("=" * 65)

    grid, start, goal = make_grid_medium()
    res = astar(grid, start, goal, manhattan)
    policy = build_policy(res.path)

    for eps in [0.0, 0.1, 0.2, 0.3]:
        P, states, idx = build_transition_matrix(grid, policy, eps)

        pi0 = np.zeros(len(states))
        pi0[idx[start]] = 1.0
        traj = goal_probability_over_time(pi0, P, idx, 60)

        sim = monte_carlo_simulation(P, states, idx, start, n_sim=2000, epsilon=eps)

        classes = find_communication_classes(P, states)
        n_abs = sum(1 for c in classes if c["type"] == "absorbant")
        n_tr  = sum(1 for c in classes if c["type"] == "transitoire")

        print(f"\n  ε = {eps:.1f}")
        print(f"    P^60(GOAL)   matriciel  = {traj[-1]:.4f} ({traj[-1]*100:.1f}%)")
        print(f"    P(GOAL)     Monte-Carlo = {sim['prob_goal']:.4f} ({sim['prob_goal']*100:.1f}%)")
        print(f"    Temps moyen d'atteinte  = {sim['mean_time']:.1f} ± {sim['std_time']:.1f} pas")
        print(f"    Classes : {len(classes)} total | {n_abs} absorbantes | {n_tr} transitoires")
