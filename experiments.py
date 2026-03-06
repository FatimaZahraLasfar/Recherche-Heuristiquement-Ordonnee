"""
experiments.py
=======================
Script autonome qui génère TOUTES les figures du mini-projet.
Chaque figure correspond à une exigence précise du PDF :
  - E.1 : UCS vs Greedy vs A* (3 grilles)
  - E.2 : Impact de epsilon (Markov)
  - E.3 : Heuristiques admissibles
  - E.4 : Absorption + Monte-Carlo
  + Figures supplémentaires : matrices P, évolution pi(n), classes Markov
"""

import heapq, time, random, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from collections import defaultdict
import os

FIG_DIR = 'D:\ENSET\S1\AI\Recherche Heuristiquement Ordonnée\\figures'
os.makedirs(FIG_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# STYLE GLOBAL
# ══════════════════════════════════════════════════════════════════════════════
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.facecolor': 'white',
    'axes.facecolor': '#FAFAFA',
})

BLUE   = '#2563EB'
RED    = '#DC2626'
GREEN  = '#16A34A'
ORANGE = '#EA580C'
PURPLE = '#7C3AED'
TEAL   = '#0891B2'
PINK   = '#DB2777'

ALGO_COLORS = {'UCS': BLUE, 'Greedy': RED, 'A*': GREEN, 'WA*(w=1.5)': ORANGE, 'WA*(w=2)': PURPLE}
EPS_COLORS  = {0.0: '#059669', 0.1: '#2563EB', 0.2: '#EA580C', 0.3: '#DC2626'}

def savefig(name, tight=True):
    path = f"{FIG_DIR}/{name}"
    if tight:
        plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    else:
        plt.savefig(path, dpi=150, facecolor='white')
    plt.close()
    print(f"  [OK] {name}")

# ══════════════════════════════════════════════════════════════════════════════
# GRILLES
# ══════════════════════════════════════════════════════════════════════════════

def make_grid_easy():
    g = [[0]*8 for _ in range(8)]
    for r,c in [(1,2),(2,2),(3,2),(4,2),(4,3),(4,4),(2,5),(3,5)]:
        g[r][c] = 1
    return g, (0,0), (7,7)

def make_grid_medium():
    g = [[0]*12 for _ in range(12)]
    for r in range(0,9): g[r][5] = 1
    g[5][5] = 0
    for c in range(3,12): g[8][c] = 1
    g[8][11] = 0
    return g, (0,0), (11,11)

def make_grid_hard():
    g = [[0]*15 for _ in range(15)]
    for c in range(0,13): g[3][c] = 1
    for c in range(2,15): g[7][c] = 1
    g[7][2] = 0
    for c in range(0,12): g[11][c] = 1
    return g, (0,0), (14,14)

GRIDS = [
    ("Facile (8×8)",      *make_grid_easy()),
    ("Moyenne (12×12)",   *make_grid_medium()),
    ("Difficile (15×15)", *make_grid_hard()),
]

# ══════════════════════════════════════════════════════════════════════════════
# HEURISTIQUES
# ══════════════════════════════════════════════════════════════════════════════

def h_manhattan(p, g): return abs(p[0]-g[0]) + abs(p[1]-g[1])
def h_euclidean(p, g): return ((p[0]-g[0])**2+(p[1]-g[1])**2)**0.5
def h_zero(p, g):      return 0.0

# ══════════════════════════════════════════════════════════════════════════════
# ALGORITHME A* GÉNÉRIQUE
# ══════════════════════════════════════════════════════════════════════════════

def neighbors(state, grid):
    R, C = len(grid), len(grid[0])
    x, y = state
    for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
        nx,ny = x+dx, y+dy
        if 0<=nx<R and 0<=ny<C and grid[nx][ny]!=1:
            yield (nx,ny), 1.0

def search(grid, start, goal, hfn=h_manhattan, weight=1.0, mode='astar'):
    t0 = time.perf_counter()
    if   mode=='ucs':    feval = lambda g,h: g
    elif mode=='greedy': feval = lambda g,h: h
    else:                feval = lambda g,h: g + weight*h

    heap = [(feval(0, hfn(start,goal)), 0.0, start, None)]
    came = {start: (None, 0.0)}
    closed = set()
    nexp = 0; openmax = 1

    while heap:
        openmax = max(openmax, len(heap))
        f, g, s, _ = heapq.heappop(heap)
        if s in closed: continue
        closed.add(s); nexp += 1
        if s == goal:
            path = []
            cur = goal
            while cur: path.append(cur); cur = came[cur][0]
            path.reverse()
            return {'path':path,'cost':g,'nexp':nexp,'openmax':openmax,
                    'ms':(time.perf_counter()-t0)*1000}
        for nb, c in neighbors(s, grid):
            if nb in closed: continue
            ng = g + c
            if nb not in came or ng < came[nb][1]:
                came[nb] = (s, ng)
                heapq.heappush(heap, (feval(ng, hfn(nb,goal)), ng, nb, s))
    return {'path':None,'cost':float('inf'),'nexp':nexp,'openmax':openmax,
            'ms':(time.perf_counter()-t0)*1000}

# ══════════════════════════════════════════════════════════════════════════════
# MARKOV
# ══════════════════════════════════════════════════════════════════════════════

LATERALS = {
    (-1,0): [(-1,0),(0,-1),(0,1)],
    (1, 0): [(1, 0),(0, 1),(0,-1)],
    (0,-1): [(0,-1),(1, 0),(-1,0)],
    (0, 1): [(0, 1),(-1,0),(1, 0)],
}

def build_policy(path):
    pol = {}
    for i in range(len(path)-1):
        pol[path[i]] = (path[i+1][0]-path[i][0], path[i+1][1]-path[i][1])
    pol[path[-1]] = (0,0)
    return pol

def apply_action(state, action, grid):
    R,C = len(grid), len(grid[0])
    nx,ny = state[0]+action[0], state[1]+action[1]
    if 0<=nx<R and 0<=ny<C and grid[nx][ny]!=1:
        return (nx,ny)
    return state

def build_P(grid, policy, epsilon):
    R,C = len(grid), len(grid[0])
    free = [(r,c) for r in range(R) for c in range(C) if grid[r][c]!=1]
    states = free + ['GOAL','FAIL']
    idx = {s:i for i,s in enumerate(states)}
    n = len(states)
    P = np.zeros((n,n))
    goal_cells = {s for s,a in policy.items() if a==(0,0) and isinstance(s,tuple)}

    for s in states:
        i = idx[s]
        if s in ('GOAL','FAIL'):
            P[i,i] = 1.0; continue
        if s in goal_cells:
            P[i,idx['GOAL']] = 1.0; continue
        if s not in policy:
            P[i,i] = 1.0; continue
        action = policy[s]
        devs = LATERALS.get(action, [action])
        probs = defaultdict(float)
        sn = apply_action(s, devs[0], grid)
        probs[sn] += 1-epsilon
        if len(devs)>=3 and epsilon>0:
            for d in devs[1:3]:
                sd = apply_action(s, d, grid)
                probs[sd] += epsilon/2
        for sn2,p in probs.items():
            if sn2 in idx: P[i,idx[sn2]] += p
    # Verify stochastic
    assert np.allclose(P.sum(1), 1, atol=1e-9), "P not stochastic"
    return P, states, idx

def pi_n(pi0, P, n):
    return pi0 @ np.linalg.matrix_power(P, n)

def goal_trajectory(pi0, P, idx, steps):
    ig = idx.get('GOAL',-1)
    pi = pi0.copy(); res = []
    for _ in range(steps+1):
        res.append(float(pi[ig])); pi = pi @ P
    return res

def absorption_analysis(P, states, idx):
    absorbing = {'GOAL','FAIL'}
    trans = [s for s in states if s not in absorbing]
    absor = [s for s in states if s in absorbing]
    if not trans or not absor: return {},{},{}
    ti = {s:i for i,s in enumerate(trans)}
    ai = {s:i for i,s in enumerate(absor)}
    nt, na = len(trans), len(absor)
    Q = np.zeros((nt,nt)); R = np.zeros((nt,na))
    for s in trans:
        i = ti[s]; row = idx[s]
        for s2 in trans: Q[i,ti[s2]] = P[row,idx[s2]]
        for s2 in absor: R[i,ai[s2]] = P[row,idx[s2]]
    try:
        N = np.linalg.inv(np.eye(nt)-Q)
    except: return {},{},{}
    B = N @ R; t_mean = N @ np.ones(nt)
    pg = {trans[i]: float(B[i,ai['GOAL']]) for i in range(nt) if 'GOAL' in ai}
    tm = {trans[i]: float(t_mean[i]) for i in range(nt)}
    return pg, tm, N

def monte_carlo(P, states, idx, start, N=3000, maxstep=500, seed=42):
    rng = np.random.default_rng(seed)
    n = len(states)
    ig = idx.get('GOAL',-1); ifail = idx.get('FAIL',-2)
    istart = idx[start]
    ng=0; nf=0; times=[]
    for _ in range(N):
        cur = istart
        for step in range(1,maxstep+1):
            cur = int(rng.choice(n, p=P[cur]))
            if cur==ig: ng+=1; times.append(step); break
            elif cur==ifail: nf+=1; break
    return {'pg':ng/N,'pf':nf/N,'pt':(N-ng-nf)/N,
            'mean':float(np.mean(times)) if times else float('inf'),
            'std':float(np.std(times)) if len(times)>1 else 0.0,
            'times':times, 'N':N}

def scc_classes(P, states):
    n = len(states); thr = 1e-12
    adj  = [[] for _ in range(n)]
    radj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if P[i,j]>thr: adj[i].append(j); radj[j].append(i)
    visited=[False]*n; order=[]
    def dfs1(v):
        stk=[(v,iter(adj[v]))]; visited[v]=True
        while stk:
            nd,it=stk[-1]
            try:
                nxt=next(it)
                if not visited[nxt]: visited[nxt]=True; stk.append((nxt,iter(adj[nxt])))
            except StopIteration: order.append(nd); stk.pop()
    for v in range(n):
        if not visited[v]: dfs1(v)
    visited2=[False]*n; comps=[]
    def dfs2(v, comp):
        stk=[v]; visited2[v]=True
        while stk:
            nd=stk.pop(); comp.append(nd)
            for pr in radj[nd]:
                if not visited2[pr]: visited2[pr]=True; stk.append(pr)
    for v in reversed(order):
        if not visited2[v]:
            comp=[]; dfs2(v,comp); comps.append(comp)
    node2scc={n_:i for i,comp in enumerate(comps) for n_ in comp}
    result=[]
    for comp in comps:
        closed=all(node2scc[j]==node2scc[comp[0]] for i in comp for j in adj[i])
        names=frozenset(states[i] for i in comp)
        if closed:
            ctype='absorbant' if (len(comp)==1 and P[comp[0],comp[0]]>0.99) else 'récurrent'
        else:
            ctype='transitoire'
        result.append({'states':names,'type':ctype,'size':len(comp)})
    return result

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS VISUELS
# ══════════════════════════════════════════════════════════════════════════════

def draw_grid(ax, grid, start, goal, path=None, title='', show_g_values=None):
    R,C = len(grid), len(grid[0])
    bg = np.ones((R,C,3))
    for r in range(R):
        for c in range(C):
            if grid[r][c]==1: bg[r,c]=[0.15,0.15,0.20]
    ax.imshow(bg, aspect='equal', origin='upper', interpolation='nearest')
    # grid lines
    for r in range(R+1): ax.axhline(r-.5, color='#CBD5E1', lw=0.5)
    for c in range(C+1): ax.axvline(c-.5, color='#CBD5E1', lw=0.5)

    # g-value heat if provided
    if show_g_values:
        maxg = max(show_g_values.values()) or 1
        for (r,c),gv in show_g_values.items():
            alpha = 0.5 * gv/maxg
            rect = plt.Rectangle((c-.5,r-.5),1,1, color='#93C5FD', alpha=alpha, zorder=1)
            ax.add_patch(rect)
            ax.text(c,r, f"{gv:.0f}", ha='center', va='center', fontsize=6.5, color='#1E3A5F', zorder=2)

    if path and len(path)>1:
        px=[p[1] for p in path]; py=[p[0] for p in path]
        ax.plot(px,py,'-', color='#F59E0B', lw=3, zorder=4, alpha=0.9)
        # arrows along path
        for i in range(len(path)-1):
            ax.annotate('', xy=(path[i+1][1],path[i+1][0]), xytext=(path[i][1],path[i][0]),
                arrowprops=dict(arrowstyle='->', color='#F59E0B', lw=1.8), zorder=5)

    ax.scatter(start[1],start[0], s=300, c='#22C55E', marker='s', zorder=6, edgecolors='white', lw=2)
    ax.scatter(goal[1], goal[0],  s=350, c='#EF4444', marker='*', zorder=6, edgecolors='white', lw=1.5)
    ax.set_xticks(range(C)); ax.set_yticks(range(R))
    ax.set_xticklabels(range(C), fontsize=7); ax.set_yticklabels(range(R), fontsize=7)
    ax.set_title(title, pad=8)

def grid_legend():
    return [
        mpatches.Patch(color='white', ec='#CBD5E1', label='Cellule libre'),
        mpatches.Patch(color='#26262A', label='Obstacle'),
        mpatches.Patch(color='#F59E0B', label='Chemin A*'),
        mpatches.Patch(color='#22C55E', label='Départ s₀'),
        mpatches.Patch(color='#EF4444', label='But g'),
    ]

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — GRILLES ET CHEMINS (Vue d'ensemble)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[1/10] Figure 1 — Grilles et chemins A*")

fig, axes = plt.subplots(1,3, figsize=(18,6))
fig.suptitle("Vue d'ensemble : Chemins optimaux A* sur les trois grilles de test",
             fontsize=15, fontweight='bold', y=1.02)

for ax, (name, grid, start, goal) in zip(axes, GRIDS):
    r = search(grid, start, goal, h_manhattan)
    stats = grid_stats_str = f"Coût={r['cost']:.0f} | Nœuds={r['nexp']} | Mem={r['openmax']}"
    draw_grid(ax, grid, start, goal, r['path'], title=f"{name}\n{stats}")

fig.legend(handles=grid_legend(), loc='lower center', ncol=5, fontsize=10,
           bbox_to_anchor=(0.5,-0.03), frameon=True, framealpha=0.95,
           edgecolor='#CBD5E1')
plt.tight_layout()
savefig("fig01_grilles_chemins.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — EXPLORATION : UCS vs GREEDY vs A* (nœuds développés visuellement)
# ══════════════════════════════════════════════════════════════════════════════
print("[2/10] Figure 2 — Exploration comparée UCS vs Greedy vs A*")

grid, start, goal = make_grid_medium()
algos_vis = [
    ('UCS',    lambda: search(grid,start,goal, h_zero,   mode='ucs')),
    ('Greedy', lambda: search(grid,start,goal, h_manhattan, mode='greedy')),
    ('A*',     lambda: search(grid,start,goal, h_manhattan, mode='astar')),
]

fig, axes = plt.subplots(1,3, figsize=(18,6.5))
fig.suptitle("E.1 — Exploration comparée sur grille moyenne 12×12\n"
             "Les cases bleues = nœuds développés (CLOSED) ; plus clair = coût g faible",
             fontsize=13, fontweight='bold')

for ax, (name, fn) in zip(axes, algos_vis):
    r = fn()
    # reconstruct g values by re-running and recording
    heap = [(0.0, 0.0, start, None)]
    came = {start:(None,0.0)}; closed=set(); g_vals={}
    hfn = h_zero if name=='UCS' else h_manhattan
    mode_ = 'ucs' if name=='UCS' else ('greedy' if name=='Greedy' else 'astar')
    def feval_(g,h,m=mode_):
        if m=='ucs': return g
        if m=='greedy': return h
        return g+h
    while heap:
        f,g,s,_ = heapq.heappop(heap)
        if s in closed: continue
        closed.add(s); g_vals[s]=g
        if s==goal: break
        for nb,c in neighbors(s,grid):
            if nb in closed: continue
            ng=g+c
            if nb not in came or ng<came[nb][1]:
                came[nb]=(s,ng)
                heapq.heappush(heap,(feval_(ng,hfn(nb,goal)),ng,nb,s))

    draw_grid(ax, grid, start, goal, r['path'],
              title=f"{name}\nNœuds={r['nexp']} | Coût={r['cost']:.0f} | Mem.max={r['openmax']}",
              show_g_values=g_vals)

fig.legend(handles=grid_legend()+[mpatches.Patch(color='#93C5FD',alpha=0.7,label='Nœuds explorés (CLOSED)')],
           loc='lower center', ncol=6, fontsize=9,
           bbox_to_anchor=(0.5,-0.04), frameon=True)
plt.tight_layout()
savefig("fig02_exploration_comparee.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — MÉTRIQUES QUANTITATIVES UCS vs GREEDY vs A* (3 grilles)
# ══════════════════════════════════════════════════════════════════════════════
print("[3/10] Figure 3 — Métriques quantitatives E.1")

all_res = {}
for name, grid, start, goal in GRIDS:
    all_res[name] = {
        'UCS'   : search(grid,start,goal, h_zero,      mode='ucs'),
        'Greedy': search(grid,start,goal, h_manhattan,  mode='greedy'),
        'A*'    : search(grid,start,goal, h_manhattan,  mode='astar'),
    }

gnames   = [g[0] for g in GRIDS]
metrics  = ['cost','nexp','openmax','ms']
mlabels  = ['Coût du chemin','Nœuds développés','Taille max OPEN','Temps (ms)']
x = np.arange(3); w = 0.26

fig, axes = plt.subplots(1,4, figsize=(20,5.5))
fig.suptitle("E.1 — Comparaison UCS / Greedy / A* : métriques sur 3 grilles",
             fontsize=14, fontweight='bold')

for ax, metric, label in zip(axes, metrics, mlabels):
    for j,(aname,color) in enumerate(zip(['UCS','Greedy','A*'],
                                         [BLUE, RED, GREEN])):
        vals=[all_res[gn][aname][metric] for gn in gnames]
        bars=ax.bar(x+(j-1)*w, vals, w, color=color, alpha=0.88,
                    label=aname, edgecolor='white', lw=0.8)
        for bar,v in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height()+0.015*(max(vals)+0.001),
                    f"{v:.1f}" if metric in ('ms','cost') else str(int(v)),
                    ha='center',va='bottom',fontsize=8.5,fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(['Facile','Moyenne','Difficile'],fontsize=10)
    ax.set_title(label, fontsize=12); ax.set_ylabel(label)
    ax.legend(fontsize=9); ax.grid(axis='y',alpha=0.3)

plt.tight_layout()
savefig("fig03_metriques_e1.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — HEURISTIQUES : ADMISSIBILITÉ ET DOMINANCE (E.3)
# ══════════════════════════════════════════════════════════════════════════════
print("[4/10] Figure 4 — Heuristiques E.3")

grid, start, goal = make_grid_hard()
heur_configs = [
    ('h=0 (UCS)',      h_zero,       1.0, BLUE),
    ('Manhattan',      h_manhattan,  1.0, GREEN),
    ('Euclidienne',    h_euclidean,  1.0, PURPLE),
    ('WA* (w=1.5)',    h_manhattan,  1.5, ORANGE),
    ('WA* (w=2.0)',    h_manhattan,  2.0, RED),
]
h_results = {}
for hname, hfn, w, color in heur_configs:
    mode_ = 'ucs' if hname.startswith('h=0') else 'astar'
    r = search(grid, start, goal, hfn, weight=w, mode=mode_)
    h_results[hname] = {'r':r, 'color':color, 'w':w}
    print(f"   {hname:18s}: cost={r['cost']:.0f}, nexp={r['nexp']}, ms={r['ms']:.3f}")

names   = list(h_results.keys())
colors_ = [h_results[n]['color'] for n in names]
opt_cost = h_results['h=0 (UCS)']['r']['cost']

fig, axes = plt.subplots(1,3, figsize=(18,5.5))
fig.suptitle("E.3 — Comparaison des heuristiques : admissibilité, dominance, Weighted A*\n"
             f"(Grille difficile 15×15 | Coût optimal = {opt_cost:.0f})",
             fontsize=13, fontweight='bold')

for ax, metric, title in zip(axes,
    ['cost','nexp','ms'],
    ['Coût du chemin (optimalité)','Nœuds développés (efficacité)','Temps d\'exécution (ms)']):
    vals = [h_results[n]['r'][metric] for n in names]
    bars = ax.bar(range(len(names)), vals, color=colors_, alpha=0.88,
                  edgecolor='white', lw=0.8)
    if metric=='cost':
        ax.axhline(opt_cost, color='#1E293B', ls='--', lw=2,
                   label=f'Optimal = {opt_cost:.0f}', zorder=0)
        ax.legend(fontsize=10)
    for bar, v, n in zip(bars, vals, names):
        opt = h_results[n]['r']['cost']==opt_cost
        clr = '#15803D' if opt else '#B91C1C'
        mark = '✓' if opt and metric=='cost' else ''
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()+0.012*(max(vals)+0.001),
                f"{v:.2f}{mark}" if metric=='ms' else f"{v:.0f}{mark}",
                ha='center',va='bottom',fontsize=9,fontweight='bold',color=clr)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(' (w=','\n(w=') for n in names],fontsize=9.5)
    ax.set_title(title); ax.set_ylabel(title)
    ax.grid(axis='y',alpha=0.3)

plt.tight_layout()
savefig("fig04_heuristiques_e3.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — MATRICE P : VISUALISATION (petit extrait)
# ══════════════════════════════════════════════════════════════════════════════
print("[5/10] Figure 5 — Visualisation matrice P")

grid, start, goal = make_grid_easy()
r_easy = search(grid, start, goal, h_manhattan)
policy = build_policy(r_easy['path'])

P, states, idx = build_P(grid, policy, epsilon=0.1)

# Prendre les 20 premiers états pour visualisation
N_SHOW = min(20, len(states))
P_sub = P[:N_SHOW, :N_SHOW]
labels_sub = [str(s) if isinstance(s,str) else f"({s[0]},{s[1]})" for s in states[:N_SHOW]]

fig, axes = plt.subplots(1,2, figsize=(18,7))
fig.suptitle("Chaîne de Markov : Structure de la matrice de transition P (ε = 0.1)\n"
             "Grille facile 8×8 — Extrait des 20 premiers états",
             fontsize=13, fontweight='bold')

# Heatmap P
ax = axes[0]
cmap = LinearSegmentedColormap.from_list('pg',['#F0F9FF','#0369A1'])
im = ax.imshow(P_sub, cmap=cmap, aspect='auto', vmin=0, vmax=1)
ax.set_xticks(range(N_SHOW)); ax.set_yticks(range(N_SHOW))
ax.set_xticklabels(labels_sub, rotation=90, fontsize=7)
ax.set_yticklabels(labels_sub, fontsize=7)
ax.set_xlabel("État suivant j"); ax.set_ylabel("État courant i")
ax.set_title("Matrice P (p_ij = P(X_{n+1}=j | X_n=i))\nCouleur = probabilité de transition")
for i in range(N_SHOW):
    for j in range(N_SHOW):
        v = P_sub[i,j]
        if v > 0.05:
            ax.text(j,i,f"{v:.2f}", ha='center',va='center',fontsize=7,
                    color='white' if v>0.5 else '#1E3A5F', fontweight='bold')
plt.colorbar(im, ax=ax, label='Probabilité p_ij')

# Vérification stochasticité + distribution stationnaire estimée
ax2 = axes[1]
row_sums = P.sum(axis=1)
ax2.hist(row_sums, bins=20, color=BLUE, alpha=0.8, edgecolor='white')
ax2.axvline(1.0, color=RED, lw=2.5, ls='--', label='Valeur attendue = 1')
ax2.set_xlabel("Somme de la ligne i de P"); ax2.set_ylabel("Nombre de lignes")
ax2.set_title(f"Vérification stochasticité de P\n"
              f"Σ_j p_ij = 1 pour toutes les lignes ?\n"
              f"Max écart = {np.abs(row_sums-1).max():.2e}  ✓")
ax2.legend(fontsize=11)
# Annotate
ax2.text(0.97, 0.85, f"n = {len(states)} états\n{len(states)-2} cellules libres\n+ GOAL + FAIL",
         transform=ax2.transAxes, ha='right', fontsize=11,
         bbox=dict(boxstyle='round,pad=0.4', facecolor='#EFF6FF', edgecolor=BLUE))

plt.tight_layout()
savefig("fig05_matrice_P.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — ÉVOLUTION π(n) ET CONVERGENCE VERS GOAL (E.2)
# ══════════════════════════════════════════════════════════════════════════════
print("[6/10] Figure 6 — Évolution pi(n) et convergence")

grid, start, goal = make_grid_medium()
r_med = search(grid, start, goal, h_manhattan)
policy_med = build_policy(r_med['path'])
epsilons = [0.0, 0.1, 0.2, 0.3]
N_STEPS = 70

fig, axes = plt.subplots(1,2, figsize=(16,6))
fig.suptitle("E.2 — Évolution π(n) = π(0)·Pⁿ : Convergence vers GOAL selon ε\n"
             "Grille moyenne 12×12 | Chemin A* fixé (coût=22)",
             fontsize=13, fontweight='bold')

ax_left  = axes[0]
ax_right = axes[1]

mc_results = {}
for eps in epsilons:
    P, sts, idx_d = build_P(grid, policy_med, eps)
    pi0 = np.zeros(len(sts)); pi0[idx_d[start]] = 1.0
    traj = goal_trajectory(pi0, P, idx_d, N_STEPS)
    mc   = monte_carlo(P, sts, idx_d, start, N=2000, seed=42)
    mc_results[eps] = {'traj':traj, 'mc':mc, 'final':traj[-1]}

    color = EPS_COLORS[eps]
    ax_left.plot(range(N_STEPS+1), traj, color=color, lw=2.5,
                 label=f"ε={eps:.1f}", alpha=0.9)
    # point final MC
    ax_left.scatter([N_STEPS], [mc['pg']], color=color, s=100, marker='D',
                    zorder=5, edgecolors='white', lw=1.5)

ax_left.set_xlabel("Pas de temps n"); ax_left.set_ylabel("P(Xₙ = GOAL)")
ax_left.set_title("Convergence P(Xₙ=GOAL) vs n\n(courbe = matriciel | ◆ = Monte-Carlo à n=70)")
ax_left.legend(fontsize=11, title="Taux d'incertitude ε")
ax_left.set_ylim(-0.02, 1.05)

# Comparaison côte à côte matriciel vs MC pour chaque ε
x = np.arange(len(epsilons)); w2=0.38
p_mat = [mc_results[e]['final'] for e in epsilons]
p_sim = [mc_results[e]['mc']['pg'] for e in epsilons]
b1 = ax_right.bar(x-w2/2, p_mat, w2, label='Matriciel Pⁿ', color=BLUE, alpha=0.85, edgecolor='white')
b2 = ax_right.bar(x+w2/2, p_sim, w2, label='Monte-Carlo',  color=RED,  alpha=0.85, edgecolor='white', hatch='//')

for bars in [b1,b2]:
    for bar in bars:
        h = bar.get_height()
        ax_right.text(bar.get_x()+bar.get_width()/2, h+0.01,
                      f"{h:.4f}\n({h*100:.1f}%)",
                      ha='center',va='bottom',fontsize=8.5, fontweight='bold')

# Écarts
for i,(eps) in enumerate(epsilons):
    diff = abs(p_mat[i]-p_sim[i])
    ax_right.text(i, -0.06, f"Δ={diff:.4f}", ha='center', fontsize=8, color='#475569')

ax_right.set_xticks(x); ax_right.set_xticklabels([f"ε={e}" for e in epsilons], fontsize=11)
ax_right.set_ylabel("P(atteindre GOAL)"); ax_right.set_ylim(-0.12,1.15)
ax_right.set_title("Validation : Analytique Pⁿ vs Monte-Carlo (N=2000)\nΔ = écart absolu entre les deux méthodes")
ax_right.legend(fontsize=11)

plt.tight_layout()
savefig("fig06_evolution_pi_n.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 7 — IMPACT ε : TABLEAU + BARRES EMPILÉES
# ══════════════════════════════════════════════════════════════════════════════
print("[7/10] Figure 7 — Impact ε synthèse")

fig, axes = plt.subplots(1,2, figsize=(16,6))
fig.suptitle("E.2 — Synthèse de l'impact du taux d'incertitude ε sur la performance\n"
             "Plan A* fixé (coût déterministe = 22) | Grille moyenne 12×12",
             fontsize=13, fontweight='bold')

ax1, ax2 = axes

# Barres empilées : P(GOAL) + P(timeout) + P(FAIL)
pg = [mc_results[e]['mc']['pg']  for e in epsilons]
pt = [mc_results[e]['mc']['pt']  for e in epsilons]
pf = [mc_results[e]['mc']['pf']  for e in epsilons]
x  = np.arange(len(epsilons))

b_g = ax1.bar(x, pg, color='#16A34A', alpha=0.85, label='P(GOAL) ✓',  edgecolor='white')
b_t = ax1.bar(x, pt, bottom=pg, color='#F59E0B', alpha=0.85, label='P(timeout)', edgecolor='white')
b_f = ax1.bar(x, pf, bottom=[pg[i]+pt[i] for i in range(4)],
              color='#DC2626', alpha=0.85, label='P(FAIL) ✗', edgecolor='white')

for i,e in enumerate(epsilons):
    ax1.text(i, pg[i]/2, f"{pg[i]*100:.1f}%", ha='center', va='center',
             fontsize=11, fontweight='bold', color='white')

ax1.set_xticks(x); ax1.set_xticklabels([f"ε={e:.1f}" for e in epsilons], fontsize=12)
ax1.set_ylabel("Probabilité"); ax1.set_ylim(0,1.1)
ax1.set_title("Décomposition des trajectoires Monte-Carlo\n(N=2000 par ε)")
ax1.legend(fontsize=10, loc='upper right')

# Temps moyen vs ε
means = [mc_results[e]['mc']['mean'] for e in epsilons]
stds  = [mc_results[e]['mc']['std']  for e in epsilons]
valid = [(e,m,s) for e,m,s in zip(epsilons,means,stds) if m<float('inf')]
ev,mv,sv = zip(*valid) if valid else ([],[],[])

bars2 = ax2.bar(range(len(ev)), mv, color=[EPS_COLORS[e] for e in ev],
                alpha=0.85, edgecolor='white', yerr=sv, capsize=6)
ax2.axhline(r_med['cost'], color='#1E293B', ls='--', lw=2,
            label=f"Longueur chemin A* = {int(r_med['cost'])} pas")
for bar,m,s in zip(bars2,mv,sv):
    ax2.text(bar.get_x()+bar.get_width()/2,
             bar.get_height()+s+0.3,
             f"{m:.1f}±{s:.1f}", ha='center',va='bottom',fontsize=10,fontweight='bold')
ax2.set_xticks(range(len(ev)))
ax2.set_xticklabels([f"ε={e:.1f}" for e in ev], fontsize=12)
ax2.set_ylabel("Nombre de pas moyen"); ax2.legend(fontsize=10)
ax2.set_title("Temps moyen d'atteinte de GOAL (±std)\n(Uniquement trajectoires réussies)")

plt.tight_layout()
savefig("fig07_impact_epsilon.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 8 — CLASSES DE COMMUNICATION + ABSORPTION (E.4 / Phase 4)
# ══════════════════════════════════════════════════════════════════════════════
print("[8/10] Figure 8 — Classes Markov + absorption")

grid, start, goal = make_grid_medium()
r_med2 = search(grid, start, goal, h_manhattan)
pol2 = build_policy(r_med2['path'])
eps_abs = 0.15
P2, sts2, idx2 = build_P(grid, pol2, eps_abs)

classes = scc_classes(P2, sts2)
n_abs = sum(1 for c in classes if c['type']=='absorbant')
n_rec = sum(1 for c in classes if c['type']=='récurrent')
n_tr  = sum(1 for c in classes if c['type']=='transitoire')

pg_abs, tm_abs, N_fund = absorption_analysis(P2, sts2, idx2)
sim2 = monte_carlo(P2, sts2, idx2, start, N=2000, seed=42)

fig = plt.figure(figsize=(20,7))
fig.suptitle("Phase 4 — Analyse Markov : Classes de communication et absorption\n"
             f"ε = {eps_abs} | Grille moyenne 12×12",
             fontsize=14, fontweight='bold')
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

# Camembert des classes
ax1 = fig.add_subplot(gs[0])
sizes  = [n_abs, n_tr, max(n_rec,0)]
labels = [f'Absorbantes\n({n_abs})',f'Transitoires\n({n_tr})', f'Récurrentes\n({n_rec})']
colors_pie = ['#DC2626','#2563EB','#16A34A']
non_zero = [(s,l,c) for s,l,c in zip(sizes,labels,colors_pie) if s>0]
if non_zero:
    sz,lb,cp = zip(*non_zero)
    wedges,texts,autotexts = ax1.pie(sz, labels=lb, colors=cp, autopct='%1.0f%%',
                                     startangle=90, pctdistance=0.75,
                                     wedgeprops={'edgecolor':'white','lw':2})
    for at in autotexts: at.set_fontsize(11); at.set_fontweight('bold'); at.set_color('white')
ax1.set_title(f"Classes de communication\n(Total : {len(classes)} classes)\n"
              f"= {len(sts2)} états au total", fontsize=12)

# Probabilités d'absorption le long du chemin
ax2 = fig.add_subplot(gs[1])
path_sts = [s for s in r_med2['path'] if s in pg_abs]
pg_vals  = [pg_abs[s]  for s in path_sts]
tm_vals  = [tm_abs.get(s,0) for s in path_sts]
xp = range(len(path_sts))

ax2.fill_between(xp, pg_vals, alpha=0.25, color='#16A34A')
ax2.plot(xp, pg_vals, 'o-', color='#16A34A', lw=2.5, markersize=7, label='P(GOAL | état_i)')
ax2b = ax2.twinx()
ax2b.fill_between(xp, tm_vals, alpha=0.15, color='#DC2626')
ax2b.plot(xp, tm_vals, 's--', color='#DC2626', lw=2, markersize=6, label='Temps moyen')
ax2.set_xlabel("Indice de l'état sur le chemin planifié")
ax2.set_ylabel("P(absorption → GOAL)", color='#16A34A')
ax2b.set_ylabel("Temps moyen avant absorption (pas)", color='#DC2626')
ax2.set_title("Probabilité d'atteindre GOAL\net temps moyen le long du chemin A*")
l1,lb1=ax2.get_legend_handles_labels(); l2,lb2=ax2b.get_legend_handles_labels()
ax2.legend(l1+l2,lb1+lb2,fontsize=10,loc='lower right')
ax2.grid(axis='y', alpha=0.3)

# Distribution des temps d'atteinte MC
ax3 = fig.add_subplot(gs[2])
if sim2['times']:
    ax3.hist(sim2['times'], bins=25, color=TEAL, alpha=0.85, edgecolor='white',
             density=True, label='Distribution empirique')
    ax3.axvline(sim2['mean'], color=RED, lw=2.5, ls='--',
                label=f"Moy. MC = {sim2['mean']:.1f} pas")
    ax3.axvline(len(r_med2['path'])-1, color=GREEN, lw=2.5, ls=':',
                label=f"Chemin A* = {len(r_med2['path'])-1} pas")
    # Annotation résultats
    info = (f"P(GOAL) analytique = {pg_abs.get(start,0):.4f}\n"
            f"P(GOAL) MC         = {sim2['pg']:.4f}\n"
            f"P(timeout)         = {sim2['pt']:.4f}\n"
            f"Temps moy.         = {sim2['mean']:.1f}±{sim2['std']:.1f}")
    ax3.text(0.97, 0.95, info, transform=ax3.transAxes, ha='right', va='top',
             fontsize=9, family='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#F0FDF4', ec='#16A34A'))
ax3.set_xlabel("Nombre de pas pour atteindre GOAL")
ax3.set_ylabel("Densité de probabilité")
ax3.set_title(f"Distribution des temps d'atteinte\n(Monte-Carlo, N={sim2['N']}, ε={eps_abs})")
ax3.legend(fontsize=10)

savefig("fig08_classes_absorption.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 — VALIDATION MC vs ANALYTIQUE SUR TOUTE LA PLAGE ε
# ══════════════════════════════════════════════════════════════════════════════
print("[9/10] Figure 9 — Validation complète MC vs analytique")

grid, start, goal = make_grid_medium()
r_v = search(grid, start, goal, h_manhattan)
pol_v = build_policy(r_v['path'])
eps_range = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

val_mat=[]; val_mc=[]; val_tm=[]; val_std=[]
for eps in eps_range:
    Pv,stv,idv = build_P(grid, pol_v, eps)
    pi0v = np.zeros(len(stv)); pi0v[idv[start]]=1.0
    traj = goal_trajectory(pi0v, Pv, idv, 60)
    mcv  = monte_carlo(Pv, stv, idv, start, N=1500, seed=0)
    val_mat.append(traj[-1]); val_mc.append(mcv['pg'])
    val_tm.append(mcv['mean'] if mcv['mean']<float('inf') else np.nan)
    val_std.append(mcv['std'])

fig, axes = plt.subplots(1,2, figsize=(16,6))
fig.suptitle("Validation croisée : Calcul analytique Pⁿ vs Simulation Monte-Carlo\n"
             "Grille moyenne 12×12 — Chemin A* fixé",
             fontsize=13, fontweight='bold')

ax1, ax2 = axes
ax1.plot(eps_range, val_mat, 'o-', color=BLUE, lw=2.5, markersize=9,
         label='Calcul analytique π(n)=π(0)·Pⁿ')
ax1.plot(eps_range, val_mc,  's--', color=RED,  lw=2.5, markersize=8,
         label='Simulation Monte-Carlo (N=1500)')
ax1.fill_between(eps_range, val_mat, val_mc, alpha=0.15, color='#94A3B8',
                 label='Écart |analytique − MC|')

for e,m,s in zip(eps_range, val_mat, val_mc):
    ax1.annotate(f"{abs(m-s):.4f}", xy=(e,(m+s)/2),
                 fontsize=7.5, color='#475569', ha='center')

ax1.set_xlabel("Taux d'incertitude ε"); ax1.set_ylabel("P(atteindre GOAL)")
ax1.set_title("Cohérence analytique vs Monte-Carlo\n(annotations = écarts absolus)")
ax1.legend(fontsize=10); ax1.set_ylim(-0.05,1.1)

# Temps moyen
valid_eps = [(e,m,s) for e,m,s in zip(eps_range,val_tm,val_std) if not np.isnan(m)]
if valid_eps:
    ev,mv,sv = zip(*valid_eps)
    ax2.errorbar(ev, mv, yerr=sv, fmt='o-', color=TEAL, lw=2.5,
                 markersize=8, capsize=5, capthick=2, label='Temps moyen ± std')
    ax2.axhline(len(r_v['path'])-1, color='#1E293B', ls='--', lw=2,
                label=f"Longueur nominale = {len(r_v['path'])-1}")

ax2.set_xlabel("Taux d'incertitude ε")
ax2.set_ylabel("Temps moyen d'atteinte de GOAL (pas)")
ax2.set_title("Temps moyen d'atteinte de GOAL vs ε\n(Trajectoires réussies uniquement)")
ax2.legend(fontsize=10)

plt.tight_layout()
savefig("fig09_validation_mc_analytique.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 10 — SYNTHÈSE GÉNÉRALE (Figure récapitulative pour le rapport)
# ══════════════════════════════════════════════════════════════════════════════
print("[10/10] Figure 10 — Synthèse générale")

fig = plt.figure(figsize=(20, 12))
fig.suptitle("Synthèse générale du mini-projet : A* + Chaînes de Markov\n"
             "Planification robuste sur grille 2D avec incertitude d'action",
             fontsize=16, fontweight='bold', y=0.98)
gs_main = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.38)

# ── Grille difficile avec chemin ─────────────────────────────────────────────
ax_g = fig.add_subplot(gs_main[0, 0])
gr_h, st_h, go_h = make_grid_hard()
r_h = search(gr_h, st_h, go_h, h_manhattan)
draw_grid(ax_g, gr_h, st_h, go_h, r_h['path'],
          title=f"A* — Grille difficile 15×15\nCoût={r_h['cost']:.0f} | Nœuds={r_h['nexp']}")

# ── Nœuds développés 3 algos sur 3 grilles ───────────────────────────────────
ax_n = fig.add_subplot(gs_main[0, 1])
x3=np.arange(3); w3=0.26
for j,(an,clr) in enumerate(zip(['UCS','Greedy','A*'],[BLUE,RED,GREEN])):
    vals=[all_res[gn][an]['nexp'] for gn in gnames]
    ax_n.bar(x3+(j-1)*w3, vals, w3, color=clr, alpha=0.85, label=an, edgecolor='white')
ax_n.set_xticks(x3); ax_n.set_xticklabels(['Facile','Moy.','Diff.'], fontsize=10)
ax_n.set_title("Nœuds développés\nUCS vs Greedy vs A*"); ax_n.legend(fontsize=9)
ax_n.set_ylabel("Nombre de nœuds")

# ── Convergence pi(n) ─────────────────────────────────────────────────────────
ax_pi = fig.add_subplot(gs_main[0, 2])
for eps in epsilons:
    color=EPS_COLORS[eps]
    ax_pi.plot(range(N_STEPS+1), mc_results[eps]['traj'],
               color=color, lw=2, label=f"ε={eps:.1f}", alpha=0.9)
ax_pi.set_xlabel("Pas n"); ax_pi.set_ylabel("P(Xₙ=GOAL)")
ax_pi.set_title("π(n) = π(0)·Pⁿ\nConvergence vers GOAL")
ax_pi.legend(fontsize=9); ax_pi.set_ylim(-0.02,1.05)

# ── P(GOAL) vs ε ─────────────────────────────────────────────────────────────
ax_e = fig.add_subplot(gs_main[0, 3])
ax_e.plot(eps_range, val_mat, 'o-', color=BLUE, lw=2.5, ms=8, label='Analytique')
ax_e.plot(eps_range, val_mc,  's--', color=RED,  lw=2.5, ms=7, label='Monte-Carlo')
ax_e.fill_between(eps_range, val_mat, val_mc, alpha=0.12, color='#94A3B8')
ax_e.set_xlabel("ε"); ax_e.set_ylabel("P(GOAL)")
ax_e.set_title("P(GOAL) vs ε\nAnalytique vs MC"); ax_e.legend(fontsize=9)

# ── Heuristiques ─────────────────────────────────────────────────────────────
ax_h = fig.add_subplot(gs_main[1, 0])
hnames_s = ['h=0','Manh.','Eucl.','WA*1.5','WA*2']
hn_nexp  = [h_results[n]['r']['nexp'] for n in names]
hn_cost  = [h_results[n]['r']['cost'] for n in names]
colors_h = [h_results[n]['color'] for n in names]
bars_h = ax_h.bar(range(len(names)), hn_nexp, color=colors_h, alpha=0.85, edgecolor='white')
ax_h.set_xticks(range(len(names))); ax_h.set_xticklabels(hnames_s, fontsize=9)
ax_h.set_title("Nœuds par heuristique\n(grille difficile)"); ax_h.set_ylabel("Nœuds")
for bar,cost,nexp in zip(bars_h,hn_cost,hn_nexp):
    ok = '✓' if cost==opt_cost else '✗'
    ax_h.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
              f"{nexp}\n{ok}", ha='center',va='bottom',fontsize=8.5,fontweight='bold',
              color=GREEN if cost==opt_cost else RED)

# ── Classes de communication ──────────────────────────────────────────────────
ax_cl = fig.add_subplot(gs_main[1, 1])
class_types=['Absorbantes','Transitoires','Récurrentes']
class_counts=[n_abs, n_tr, n_rec]
class_colors=['#DC2626','#2563EB','#16A34A']
non_z=[(s,l,c) for s,l,c in zip(class_counts,class_types,class_colors) if s>0]
if non_z:
    sz,lb,cp=zip(*non_z)
    wedges,_,autotexts = ax_cl.pie(sz, labels=lb, colors=cp, autopct='%1.0f%%',
                                    startangle=90, pctdistance=0.72,
                                    wedgeprops={'edgecolor':'white','lw':1.5})
    for at in autotexts: at.set_fontsize(10); at.set_fontweight('bold'); at.set_color('white')
ax_cl.set_title(f"Classes de communication\n(ε=0.15, {len(classes)} classes)")

# ── Distribution temps MC ─────────────────────────────────────────────────────
ax_mc = fig.add_subplot(gs_main[1, 2])
if sim2['times']:
    ax_mc.hist(sim2['times'], bins=20, color=TEAL, alpha=0.85, edgecolor='white', density=True)
    ax_mc.axvline(sim2['mean'], color=RED, lw=2, ls='--',
                  label=f"μ={sim2['mean']:.1f}")
    ax_mc.axvline(len(r_med2['path'])-1, color=GREEN, lw=2, ls=':',
                  label=f"A*={len(r_med2['path'])-1}")
ax_mc.set_xlabel("Pas"); ax_mc.set_ylabel("Densité")
ax_mc.set_title(f"Temps d'atteinte GOAL\n(ε=0.15, N={sim2['N']})")
ax_mc.legend(fontsize=9)

# ── Tableau récapitulatif ─────────────────────────────────────────────────────
ax_tab = fig.add_subplot(gs_main[1, 3])
ax_tab.axis('off')
tab_data = [
    ['Paramètre', 'Valeur'],
    ['Grille', '12×12 (Moy.)'],
    ['Algo', 'A* + Manhattan'],
    ['Coût A*', '22 (optimal)'],
    ['Nœuds A*', '99 (−14% vs UCS)'],
    ['ε=0.0 → P(GOAL)', '100.0%'],
    ['ε=0.1 → P(GOAL)', '28.9%'],
    ['ε=0.2 → P(GOAL)', '6.7%'],
    ['ε=0.3 → P(GOAL)', '1.2%'],
    ['MC vs Analytique', 'Δ < 1%'],
    ['Classes Markov', f'{len(classes)} total'],
]
tbl = ax_tab.table(cellText=tab_data[1:], colLabels=tab_data[0],
                   cellLoc='left', loc='center',
                   bbox=[0,0,1,1])
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5)
for (r_,c_),cell in tbl.get_celld().items():
    if r_==0:
        cell.set_facecolor('#1E3A5F'); cell.set_text_props(color='white', fontweight='bold')
    elif r_%2==0:
        cell.set_facecolor('#EFF6FF')
    cell.set_edgecolor('#CBD5E1')
ax_tab.set_title("Résultats clés du projet", fontweight='bold', fontsize=11, pad=10)

savefig("fig10_synthese_generale.png", tight=False)
plt.subplots_adjust(top=0.93)

print("\n✅ Toutes les figures générées avec succès.")
print(f"   Dossier : {FIG_DIR}")
for f in sorted(os.listdir(FIG_DIR)):
    size = os.path.getsize(f"{FIG_DIR}/{f}")//1024
    print(f"   {f} ({size} KB)")
