import json

def evaluate_sample(instance: dict, sample: dict) -> dict:
    """
    Valuta una soluzione {nome_var: 0 o 1} rispetto a un'istanza P20.
    Ignora eventuali variabili slack leggendo solo le chiavi 'x_{i}_{h}'.
    """

    istanza_es = {
        "id": "P20-00",
        "blocco": 1,
        "n": 8,
        "m": 3,
        "u": [4,3,3,4,2,2,1,4],
        "U_max": 10,
        "F": [[3,7],[1,2]],
        "w": [[0,3,4],[1,3,2],[2,6,3],[4,7,4],[5,7,4]]
    },

    n = instance["n"]                   # numero di task (int)
    m = instance["m"]                   # numero di core (int)
    u = instance["u"]                   # utilizzo del task (lista)
    U_max = instance["U_max"]           # utilizzo max (int)
    replicas = instance["F"]            # lista coppie di task
    comm_intensity = instance["w"]      # [i,j,w_ij] -> i comunica con j con costo/intensità w_ij

    # Recupero valori di tutte le variabili decisionali e le metto in un dizionario
    x = {}
    for i in range(n):
        for h in range(m):
            value = sample.get(f"x_{i}_{h}", 0)
            x[(i,h)] = int(value)

    # Conto quante volte un task è assegnato a ciascun core, ogni task deve essere assegnato ad uno e un solo core
    viol_ass = 0
    for i in range(n):
        somma = 0

        for h in range(m): somma += x[(i, h)]

        if somma != 1: viol_ass += 1

    # Conto utilizzo di ciascun core e vedo chi supera l'utilizzo massimo
    viol_util = 0
    for h in range(m):
        somma = 0

        for i in range(n): 
            if x[(i, h)] == 1:  somma += u[i]

        if somma > U_max: viol_util += 1

    # Conto quante coppie di task duplicati stanno su stesso core
    viol_rep = 0
    for a,b in replicas:
        for h in range(m):
            if x[(a,h)] + x[(b,h)] > 1:
                viol_rep += 1
                break

    # Verifica che tutti vincoli sono rispettati
    feasible = (viol_ass==0) and (viol_rep==0) and (viol_util==0)

    # Calcolo funzione obiettivo: costi task su stesso core
    objective = float(-sum(
        w * sum(x[(i,h)]*x[(j,h)] for h in range(m)) 
        for i,j,w in comm_intensity
    ))

    # Costi comunicazioni su bus
    bus_cost = objective + sum(w for _,_,w in comm_intensity)
    
    return {
        "feasible": feasible,
        "objective": objective,
        "bus_cost": bus_cost,
        "violations": {
            "assignment": viol_ass,
            "utilization": viol_util,
            "replica": viol_rep
        }
    }