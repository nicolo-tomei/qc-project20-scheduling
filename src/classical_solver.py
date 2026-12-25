import ortools.sat.python.cp_model as cp
import json
from pathlib import Path

from validator import evaluate_sample

def solve_exact(instance: dict, time_limit: float = 30.0) -> dict:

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
        