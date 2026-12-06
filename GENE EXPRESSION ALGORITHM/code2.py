"""Gene Expression Programming (GEP) for solar panel output fitting.

Goal : discover a formula  P = f(G, T)  from measured data, where
         G = irradiance (kW/m^2),  T = panel temperature (deg C),  P = power (W).
GEP  : fixed-length linear chromosomes (head + tail) decoded into expression
       trees (Karva notation), evolved with mutation, IS/RIS transposition and
       recombination. Constants live in a Dc-style array (a..e).
Fitness uses linear scaling (P ~ A*expr + B) so evolution only has to find the
*shape* of the formula, which is the standard trick in GEP regression.
"""
import copy
import random
import numpy as np

random.seed(3)
np.random.seed(3)

# ------------------------------------------------------------------ data
def true_power(G, T):
    """Ground truth: linear in irradiance, ~0.4 %/degC loss above 25 C."""
    return 300.0 * G * (1 - 0.004 * (T - 25))


def make_data(n):
    G = np.random.uniform(0.1, 1.0, n)
    T = np.random.uniform(15, 65, n)
    P = true_power(G, T) + np.random.normal(0, 2.0, n)      # sensor noise
    return G, (T - 25) / 10.0, P, T                          # t = scaled temp


G_tr, t_tr, P_tr, _ = make_data(200)
G_te, t_te, P_te, T_te = make_data(100)

# ------------------------------------------------------------------ GEP setup
FUNCS = {"+": 2, "-": 2, "*": 2, "/": 2}
VARS = ["G", "t"]
CONST_SYMS = ["a", "b", "c", "d", "e"]
TERMS = VARS + CONST_SYMS
HEAD = 8
TAIL = HEAD * (2 - 1) + 1            # t = h(n-1)+1, n = max arity = 2
GENE_LEN = HEAD + TAIL
N_GENES = 2                          # genes linked by '+'
CONST_RANGE = (-5, 5)

POP, GENS, ELITE = 120, 250, 3
P_MUT, P_IS, P_RIS, P_1PT, P_2PT, P_CONST = 0.06, 0.1, 0.1, 0.3, 0.3, 0.2


def rand_gene():
    head = [random.choice(list(FUNCS) + TERMS) for _ in range(HEAD)]
    tail = [random.choice(TERMS) for _ in range(TAIL)]
    return head + tail


def rand_chrom():
    return {"genes": [rand_gene() for _ in range(N_GENES)],
            "consts": np.random.uniform(*CONST_RANGE, len(CONST_SYMS))}


# ------------------------------------------------------------------ decode / eval
def build_tree(gene):
    """Karva: read the gene level by level to build the expression tree."""
    nodes = [[gene[0], []]]
    i, nxt = 0, 1
    while i < len(nodes):
        sym = nodes[i][0]
        for _ in range(FUNCS.get(sym, 0)):
            nodes.append([gene[nxt], []])
            nodes[i][1].append(len(nodes) - 1)
            nxt += 1
        i += 1
    return nodes


def eval_tree(nodes, idx, env):
    sym, kids = nodes[idx]
    if not kids:
        return env[sym]
    a, b = (eval_tree(nodes, k, env) for k in kids)
    if sym == "+": return a + b
    if sym == "-": return a - b
    if sym == "*": return a * b
    return np.where(np.abs(b) < 1e-6, 1.0, a / np.where(np.abs(b) < 1e-6, 1.0, b))


def to_infix(nodes, idx, env):
    sym, kids = nodes[idx]
    if not kids:
        return f"{env[sym]:.3f}" if sym in CONST_SYMS else sym
    return f"({to_infix(nodes, kids[0], env)} {sym} {to_infix(nodes, kids[1], env)})"


def evaluate(ch, G, t):
    env = {"G": G, "t": t, **dict(zip(CONST_SYMS, ch["consts"]))}
    out = np.zeros_like(G)
    for g in ch["genes"]:
        out = out + eval_tree(build_tree(g), 0, env)
    return out


def fitness(ch):
    """RMSE after optimal linear scaling A*expr + B (lower = better)."""
    with np.errstate(all="ignore"):
        y = evaluate(ch, G_tr, t_tr)
    if not np.all(np.isfinite(y)) or np.std(y) < 1e-9:
        return 1e9, 0.0, 0.0
    A, B = np.polyfit(y, P_tr, 1)
    rmse = float(np.sqrt(np.mean((A * y + B - P_tr) ** 2)))
    # parsimony: penalise big trees and genes that never use G or t
    size, dead = 0, 0
    for g in ch["genes"]:
        nodes = build_tree(g)
        size += len(nodes)
        dead += not any(n[0] in VARS for n in nodes)
    return rmse * (1 + 0.004 * size) * (1 + 0.5 * dead), A, B


# ------------------------------------------------------------------ genetic operators
def mutate(ch):
    for g in ch["genes"]:
        for i in range(GENE_LEN):
            if random.random() < P_MUT:
                g[i] = random.choice(list(FUNCS) + TERMS) if i < HEAD else random.choice(TERMS)
    if random.random() < P_CONST:
        j = random.randrange(len(CONST_SYMS))
        ch["consts"][j] = np.clip(ch["consts"][j] + np.random.normal(0, 0.5), *CONST_RANGE)
    return ch


def is_transpose(ch):
    """IS: copy a short fragment into the head (not at the root)."""
    if random.random() < P_IS:
        g = random.choice(ch["genes"])
        L = random.randint(1, 3)
        s = random.randrange(GENE_LEN - L)
        frag = g[s:s + L]
        pos = random.randint(1, HEAD - L) if HEAD - L >= 1 else 1
        g[pos:pos + L] = frag
        g[HEAD:] = g[HEAD:]          # tail untouched; head length preserved
    return ch


def ris_transpose(ch):
    """RIS: take a fragment starting with a function and move it to the root."""
    if random.random() < P_RIS:
        g = random.choice(ch["genes"])
        starts = [i for i in range(HEAD) if g[i] in FUNCS]
        if starts:
            s = random.choice(starts)
            L = random.randint(1, 3)
            g[:HEAD] = (g[s:s + L] + g[:HEAD])[:HEAD]
    return ch


def recombine(a, b):
    c = copy.deepcopy(a)
    r = random.random()
    if r < P_1PT:                                   # one-point (gene-wise)
        k = random.randrange(1, N_GENES * GENE_LEN)
        flat_a = sum(a["genes"], []); flat_b = sum(b["genes"], [])
        flat = flat_a[:k] + flat_b[k:]
        c["genes"] = [flat[i * GENE_LEN:(i + 1) * GENE_LEN] for i in range(N_GENES)]
    elif r < P_1PT + P_2PT:                         # two-point
        flat_a = sum(a["genes"], []); flat_b = sum(b["genes"], [])
        i, j = sorted(random.sample(range(1, N_GENES * GENE_LEN), 2))
        flat = flat_a[:i] + flat_b[i:j] + flat_a[j:]
        c["genes"] = [flat[k * GENE_LEN:(k + 1) * GENE_LEN] for k in range(N_GENES)]
    c["consts"] = np.where(np.random.rand(len(CONST_SYMS)) < 0.5, a["consts"], b["consts"])
    return c


def tournament(pop, fit, k=4):
    idx = random.sample(range(len(pop)), k)
    return pop[min(idx, key=lambda i: fit[i][0])]


# ------------------------------------------------------------------ evolution
def run():
    pop = [rand_chrom() for _ in range(POP)]
    for gen in range(GENS + 1):
        fit = [fitness(p) for p in pop]
        order = sorted(range(POP), key=lambda i: fit[i][0])
        pop, fit = [pop[i] for i in order], [fit[i] for i in order]
        if gen % 25 == 0:
            print(f"gen {gen:4d} | best RMSE {fit[0][0]:8.3f} W | mean RMSE "
                  f"{np.mean([f[0] for f in fit if f[0] < 1e8]):8.2f} W")
        if gen == GENS:
            break
        new = [copy.deepcopy(p) for p in pop[:ELITE]]
        while len(new) < POP:
            child = recombine(tournament(pop, fit), tournament(pop, fit))
            new.append(ris_transpose(is_transpose(mutate(child))))
        pop = new
    return pop[0], fit[0]


if __name__ == "__main__":
    best, (rmse, A, B) = run()

    env = {"G": "G", "t": "t", **dict(zip(CONST_SYMS, best["consts"]))}
    terms = [to_infix(build_tree(g), 0, env) for g in best["genes"]]
    print("\nRaw evolved expression (t = (T-25)/10):")
    print(f"  P = {A:.3f} * [ {' + '.join(terms)} ] + {B:.3f}")
    print("True formula : P = 300*G*(1 - 0.004*(T-25))  ->  300*G*(1 - 0.04*t)")

    pred = A * evaluate(best, G_te, t_te) + B
    rmse_te = np.sqrt(np.mean((pred - P_te) ** 2))
    r2 = 1 - np.sum((pred - P_te) ** 2) / np.sum((P_te - P_te.mean()) ** 2)
    print(f"\nTrain RMSE: {rmse:.3f} W | Test RMSE: {rmse_te:.3f} W | Test R^2: {r2:.4f}")
    print("(sensor noise std = 2.0 W, so ~2 W RMSE is the best possible)")

    print("\n  G(kW/m2)  T(C)   actual(W)  predicted(W)  error")
    for i in range(6):
        print(f"  {G_te[i]:7.3f}  {T_te[i]:5.1f}  {P_te[i]:9.2f}  {pred[i]:12.2f}  {pred[i]-P_te[i]:6.2f}")