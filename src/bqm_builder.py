import json
from collections import defaultdict
import dimod


def var_name(i: int, h: int) -> str:
    """Convenzione condivisa con il team per le variabili decisionali x_{i,h}."""
    return f"x_{i}_{h}"


def compute_instance_stats(instance: dict) -> dict:
    """Statistiche sui pesi w_ij utili per tarare i moltiplicatori di penalità."""
    deg = defaultdict(int)
    max_w = 0
    total_w = 0
    for i, j, w_ij in instance["w"]:
        deg[i] += w_ij
        deg[j] += w_ij
        max_w = max(max_w, w_ij)
        total_w += w_ij

    max_deg = max(deg.values()) if deg else 0
    return {
        "max_deg": max_deg,
        "max_w": max_w,
        "total_w": total_w,
    }

# Penalità aggiornate e testate tramite SA e tuning, vedere file classical solver
def suggest_penalties(
    instance: dict,
    scale_ass: float = 1.0,     # prima 0.8
    scale_util: float = 0.5,    # prima 0.4
    scale_rep: float = 1.2,     # prima 0.8
) -> tuple[float, float, float]:
    """
    Stima iniziale di (lam_ass, lam_util, lam_rep) proporzionale al grado pesato massimo.
    I valori definitivi verranno tarati empiricamente in locale con Simulated Annealing.
    """
    stats = compute_instance_stats(instance)
    base = max(stats["max_deg"], 1)
    lam_ass = max(round(base * scale_ass, 2), float(stats["max_w"] + 1))
    lam_util = max(round(base * scale_util, 2), 2.0)
    lam_rep = max(round(base * scale_rep, 2), float(stats["max_w"] + 1))
    return lam_ass, lam_util, lam_rep

def suggest_penalties_qpu(
    instance: dict,
    scale_util: float = 0.30,
) -> tuple[float, float, float]:
    """Moltiplicatori bilanciati per QPU (pareggia scala assignment/utilization)."""
    stats = compute_instance_stats(instance)
    base = max(stats["max_deg"], 1)
    lam_util = round(max(scale_util * base, stats["max_w"] + 0.5), 2)
    lam_ass = round(instance["U_max"] * lam_util, 2)
    lam_rep = round(0.6 * lam_ass, 2)
    return lam_ass, lam_util, lam_rep


def build_bqm(
    instance: dict,
    lam_ass: float,
    lam_util: float,
    lam_rep: float,
    direct_replica_penalty: bool = False,
) -> tuple[dimod.BinaryQuadraticModel, dict]:
    """
    Costruisce il Binary Quadratic Model per il Progetto 20:
    Scheduling real-time su multicore.
    """
    n = instance["n"]
    m = instance["m"]
    u = instance["u"]
    u_max = instance["U_max"]
    replicas = instance["F"]
    comm_weights = instance["w"]

    bqm = dimod.BinaryQuadraticModel("BINARY")

    # Registra tutte le n*m variabili decisionali
    for i in range(n):
        for h in range(m):
            bqm.add_variable(var_name(i, h), 0.0)

    # 1. Funzione obiettivo: min - sum_{i<j} w_ij * sum_h x_{i,h} * x_{j,h}
    for i, j, w_ij in comm_weights:
        for h in range(m):
            bqm.add_quadratic(var_name(i, h), var_name(j, h), -float(w_ij))

    # 2. Vincoli di assegnazione: sum_h x_{i,h} = 1  =>  sum_h x_{i,h} - 1 = 0
    for i in range(n):
        terms = [(var_name(i, h), 1) for h in range(m)]
        bqm.add_linear_equality_constraint(
            terms,
            lagrange_multiplier=lam_ass,
            constant=-1,
        )

    # 3. Vincoli di utilizzo: 0 <= sum_i u_i * x_{i,h} <= U_max
    vars_before_util = len(bqm.variables)
    for h in range(m):
        terms = [(var_name(i, h), int(u[i])) for i in range(n)]
        bqm.add_linear_inequality_constraint(
            terms,
            lagrange_multiplier=lam_util,
            label=f"util_c{h}",
            lb=0,
            ub=int(u_max),
        )
    n_slack_util = len(bqm.variables) - vars_before_util

    # 4. Vincoli repliche: x_{i,h} + x_{j,h} <= 1 per ogni {i, j} in F, h in C
    vars_before_rep = len(bqm.variables)
    for i, j in replicas:
        for h in range(m):
            if direct_replica_penalty:
                bqm.add_quadratic(var_name(i, h), var_name(j, h), float(lam_rep))
            else:
                terms = [(var_name(i, h), 1), (var_name(j, h), 1)]
                bqm.add_linear_inequality_constraint(
                    terms,
                    lagrange_multiplier=lam_rep,
                    label=f"rep_{i}_{j}_c{h}",
                    lb=0,
                    ub=1,
                )
    n_slack_rep = len(bqm.variables) - vars_before_rep

    meta = {
        "instance_id": instance["id"],
        "blocco": instance["blocco"],
        "n": n,
        "m": m,
        "n_decision_vars": n * m,
        "n_slack_util": n_slack_util,
        "n_slack_rep": n_slack_rep,
        "n_total_vars": len(bqm.variables),
        "n_interactions": len(bqm.quadratic),
        "lam_ass": lam_ass,
        "lam_util": lam_util,
        "lam_rep": lam_rep,
        "direct_replica_penalty": direct_replica_penalty,
    }
    return bqm, meta


if __name__ == "__main__":
    with open("data/P20_scheduling_real_time_su_multicore.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"{'ID':<7} {'Blk':>3} {'Dec':>4} {'SlkU':>4} {'SlkR':>4} {'Tot(std)':>8} {'Edge(std)':>9} | {'Tot(dir)':>8} {'Edge(dir)':>9} | {'max_deg':>7}")
    print("-" * 82)
    for inst in data["istanze"]:
        stats = compute_instance_stats(inst)
        la, lu, lr = suggest_penalties(inst)
        _, m_std = build_bqm(inst, la, lu, lr, direct_replica_penalty=False)
        _, m_dir = build_bqm(inst, la, lu, lr, direct_replica_penalty=True)
        print(
            f"{inst['id']:<7} {inst['blocco']:>3} {m_std['n_decision_vars']:>4} "
            f"{m_std['n_slack_util']:>4} {m_std['n_slack_rep']:>4} "
            f"{m_std['n_total_vars']:>8} {m_std['n_interactions']:>9} | "
            f"{m_dir['n_total_vars']:>8} {m_dir['n_interactions']:>9} | {stats['max_deg']:>7}"
        )
