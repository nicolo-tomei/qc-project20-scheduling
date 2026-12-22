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

    return