import ortools.sat.python.cp_model as cp
from dwave.samplers import SimulatedAnnealingSampler
import json
from pathlib import Path
from itertools import product

from validator import evaluate_sample
from bqm_builder import suggest_penalties, build_bqm

def solve_exact(instance: dict, time_limit: float = 30.0) -> dict:
    """
    Esegue un solver classico (OR-Tools) per la risuluzione delle instanze
    """

    n = instance["n"]                  
    m = instance["m"]                   
    u = instance["u"]                   
    U_max = instance["U_max"]           
    replicas = instance["F"]            
    comm_intensity = instance["w"]
    
    model = cp.CpModel()

    # Creazione delle var decisionali del modello
    x = {}
    for i in range(n):
        for h in range(m):
            x[(i,h)] = model.new_bool_var(f"x_{i}_{h}")

    # Assegnazione
    for i in range(n):
        model.add(sum(x[(i,h)] for h in range(m)) == 1)

    # Utilizzo
    for h in range(m):
        model.add(sum(u[i] * x[(i,h)] for i in range(n)) <= U_max)

    # Replica
    for i,j in replicas:
        for h in range(m):
            model.add(x[(i,h)] + x[(j,h)] <= 1)

    obj_terms = []
    for i,j,w in comm_intensity:
        for h in range(m):
            y = model.new_bool_var(f"y_{i}_{j}_{h}")

            # Non posso lasciare prodotto perche quadratico, metto in una variabile y il prodotto
            model.add_multiplication_equality(y, [x[(i,h)], x[(j,h)]])
            obj_terms.append(w*y)
    
    model.minimize(-sum(obj_terms))     # Funzione obiettivo

    # Creazione del solver di OR-Tools
    solver = cp.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    
    status = solver.solve(model)    # avvio solver
    
    status_name = solver.status_name(status)
    solve_time_s = solver.wall_time

    if status in (cp.OPTIMAL, cp.FEASIBLE):     # Solo con questi stati il risultato è valido
        ass = {}
        for i in range(n):
            for h in range(m):
                ass[f"x_{i}_{h}"] = solver.value(x[(i,h)])
        
        objective = solver.objective_value
        bus_cost = objective + sum(w for _,_,w in comm_intensity)
    
    else:
        ass = {}
        objective = None
        bus_cost = None
    
    return {
        "id": instance["id"],
        "blocco": instance["blocco"],
        "status": status_name,
        "objective": objective,
        "bus_cost": bus_cost,
        "solve_time_s": solve_time_s,
        "assignment": ass,
    }

def test_bqm_sa(
    instance: dict,
    exact_objective: float,
    num_reads: int = 1000,
    seed: int = 42,
    scale_ass: float = 1.0,
    scale_util: float = 0.5,
    scale_rep: float = 1.2,
    direct_replica_penalty: bool = True,
) -> dict:
    """
    Esegue il Simulated Annealing per simulare in locale l'esecuzione sulla QPU di D-Wave
    """
    # Calcolo penalità e costruzione modello BQM
    # lam_ass, lam_util, lam_rep = suggest_penalties(instance)        # prende valori di default dal file bqm_builder
    # bqm, meta = build_bqm(instance, lam_ass, lam_util, lam_rep)

    lam_ass, lam_util, lam_rep = suggest_penalties(instance, scale_ass, scale_util, scale_rep)
    bqm, meta = build_bqm(instance, lam_ass, lam_util, lam_rep, direct_replica_penalty)

    # Esecuzione Simulated Annealing
    sampler = SimulatedAnnealingSampler()
    sampleset = sampler.sample(bqm, num_reads=num_reads, num_sweeps=3000, seed=seed)
    
    n_feasible = 0
    n_optimal = 0
    best_obj = None

    n_viol_ass = 0
    n_viol_util = 0
    n_viol_rep = 0
    min_energy = None
    min_energy_feasible = False

    # Valutazione delle soluzioni
    for sample, energy, occ in sampleset.data(["sample", "energy", "num_occurrences"]):
        check = evaluate_sample(instance, sample)

        # Verifica se la soluzione con energia BQM più bassa rispetta tutti i vincoli
        if min_energy is None or energy < min_energy:
            min_energy = energy
            min_energy_feasible = check["feasible"]

        # Conta quante letture (occ) violano ciascun tipo di vincolo
        viols = check["violations"]
        if viols["assignment"] > 0:
            n_viol_ass += occ
        if viols["utilization"] > 0:
            n_viol_util += occ
        if viols["replica"] > 0:
            n_viol_rep += occ

        if check["feasible"]: 
            n_feasible += occ
            obj = check["objective"]

            if best_obj is None or obj < best_obj:      # aggiorno valore obiettivo migliore
                best_obj = obj

            if abs(obj - exact_objective) < 1e-6:       # occorrenze di quante volte la soluzione coincide con quella di OR-Tools
                n_optimal += occ

    # Distanza dall'ottimo f*: 0.0 = ottimo trovato, > 0 = peggiore dell'ottimo, None = nessuna ammissibile
    gap = None if best_obj is None else best_obj - exact_objective

    return {
        "id": instance["id"],
        "blocco": instance["blocco"],
        "lam_ass": lam_ass,
        "lam_util": lam_util,
        "lam_rep": lam_rep,
        "n_total_vars": meta["n_total_vars"],
        "pct_feasible": 100.0 * n_feasible / num_reads,
        "pct_optimal": 100.0 * n_optimal / num_reads,
        "best_obj": best_obj,
        "exact_objective": exact_objective,
        "gap": gap,
        "pct_viol_ass": 100.0 * n_viol_ass / num_reads,
        "pct_viol_util": 100.0 * n_viol_util / num_reads,
        "pct_viol_rep": 100.0 * n_viol_rep / num_reads,
        "min_energy_feasible": min_energy_feasible,
    }

def tuning_sa(num_reads: int = 200, seeds=None):

    if seeds is None:
        seeds = [1, 7, 42, 99, 123]

    # Percorsi costruiti rispetto alla radice della repo
    root_dir = Path(__file__).resolve().parent.parent
    data_path = root_dir / "data" / "P20_scheduling_real_time_su_multicore.json"
    ortools_path = root_dir / "results" / "classical" / "ortools_results.json"

    # Caricamento delle 20 istanze
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    instances = dataset["istanze"]

    with open(ortools_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    candidates = [
        (1.0, 0.5, 1.2, True),      # Migliore combinazione trovata
        (1.6, 0.6, 1.2, True),
        (0.8, 0.3, 0.8, True),
    ]

    tuning_results = []
    n = len(results)

    for s_ass, s_util, s_rep, direct_rep in candidates:
        runs = []
        for seed in seeds:
            for i in range(n):
                sa = test_bqm_sa(instances[i], 
                                    exact_objective=results[i]["objective"],
                                    num_reads=num_reads,
                                    seed=seed,
                                    scale_ass=s_ass,
                                    scale_util=s_util,
                                    scale_rep=s_rep,
                                    direct_replica_penalty=direct_rep)
                runs.append(sa)   

        gaps = [r["gap"] for r in runs if r["gap"] is not None]
        avg_gap = sum(gaps) / len(gaps) if gaps else None

        row = {
            "scale_ass": s_ass,
            "scale_util": s_util,
            "scale_rep": s_rep,
            "direct_replica_penalty": direct_rep,
            "avg_feas": sum(r["pct_feasible"] for r in runs) / len(runs),
            "avg_opt": sum(r["pct_optimal"] for r in runs) / len(runs),
            "avg_gap": avg_gap,
            "min_e_ok": sum(r["min_energy_feasible"] for r in runs),
        }
        tuning_results.append(row)

        gap_str = "-" if avg_gap is None else f"{avg_gap:.2f}"
        print(
            f"ass={s_ass} util={s_util} rep={s_rep} dir={direct_rep} -> "
            f"Feas={row['avg_feas']:.1f}% Opt={row['avg_opt']:.1f}% "
            f"Gap={gap_str} MinE={row['min_e_ok']}/{len(runs)}"
        )

    out_path = root_dir / "results" / "classical" / "sa_finalists_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tuning_results, f, indent=2)

    return tuning_results

# if __name__ == "__main__":
#     tuning_sa()

if __name__ == "__main__":
    # Percorsi costruiti rispetto alla radice della repo
    root_dir = Path(__file__).resolve().parent.parent
    data_path = root_dir / "data" / "P20_scheduling_real_time_su_multicore.json"
    output_path = root_dir / "results" / "classical" / "ortools_results.json"

    # Caricamento delle 20 istanze
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    instances = dataset["istanze"]

    results = []
    print(f"{'ID':<8} {'Blk':>3} {'Status':<10} {'Obj':>8} {'Bus':>8} {'Time(s)':>9}  Valid?")
    print("-" * 62)

    for inst in instances:
        res = solve_exact(inst, time_limit=30.0)

        # Controllo incrociato con validator.py solo se esiste una soluzione
        if res["status"] in ("OPTIMAL", "FEASIBLE"):
            check = evaluate_sample(inst, res["assignment"])
            valid_ok = (
                check["feasible"]
                and abs(check["objective"] - res["objective"]) < 1e-6
                and abs(check["bus_cost"] - res["bus_cost"]) < 1e-6
            )
            if not valid_ok:
                print(
                    f"  [ATTENZIONE] Discrepanza su {res['id']}: "
                    f"validator={check}, solver_obj={res['objective']}, solver_bus={res['bus_cost']}"
                )
            valid_label = "OK" if valid_ok else "ERRORE"
            obj_str = f"{res['objective']:.1f}"
            bus_str = f"{res['bus_cost']:.1f}"
        else:
            valid_label = "N/A"
            obj_str = "-"
            bus_str = "-"

        print(
            f"{res['id']:<8} {res['blocco']:>3} {res['status']:<10} "
            f"{obj_str:>8} {bus_str:>8} {res['solve_time_s']:>9.4f}  {valid_label}"
        )
        results.append(res)

    # Crea results/classical/ se non esiste ancora e salva il JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nRisultati salvati in: {output_path}")

    # --- Priorità 2: pre-test locale del BQM con Simulated Annealing ---
    print("\nPre-test BQM (Simulated Annealing, 200 reads)")
    print(f"{'ID':<8} {'Blk':>3} {'Feas%':>7} {'Opt%':>7} {'Gap':>6} | {'V_a%':>6} {'V_u%':>6} {'V_r%':>6} {'MinE_OK':>7}")
    print("-" * 68)

    sa_results = []
    for inst, res in zip(instances, results):
        if res["objective"] is None:
            continue

        sa_res = test_bqm_sa(inst, exact_objective=res["objective"], num_reads=1000, seed=42)
        sa_results.append(sa_res)

        best_str = "-" if sa_res["best_obj"] is None else f"{sa_res['best_obj']:.1f}"
        gap_str = "-" if sa_res["gap"] is None else f"{sa_res['gap']:.1f}"
        lams = f"({sa_res['lam_ass']}, {sa_res['lam_util']}, {sa_res['lam_rep']})"

        print(
            f"{sa_res['id']:<8} {sa_res['blocco']:>3} "
            f"{sa_res['pct_feasible']:>6.1f}% {sa_res['pct_optimal']:>6.1f}% "
            f"{gap_str:>6} | {sa_res['pct_viol_ass']:>5.1f}% "
            f"{sa_res['pct_viol_util']:>5.1f}% {sa_res['pct_viol_rep']:>5.1f}% "
            f"{str(sa_res['min_energy_feasible']):>7}"
        )

    sa_output_path = root_dir / "results" / "classical" / "sa_results.json"
    with open(sa_output_path, "w", encoding="utf-8") as f:
        json.dump(sa_results, f, indent=2)

    print(f"\nRisultati SA salvati in: {sa_output_path}")
        