import argparse
import json
import os
import time
import numpy as np
from dwave.cloud import Client
from minorminer import find_embedding

from bqm_builder import build_bqm


def compute_embedding_for_instance(
    instance: dict,
    target_edges: list,
    direct_replica: bool = False,
    seed: int = 42,
    tries: int = 10,
) -> dict:
    """
    Costruisce il BQM dell'istanza, calcola il minor embedding sulla topologia
    fisica della QPU (offline, 0s di quota) e restituisce metriche + mappa.
    """
    # Uso moltiplicatori (10, 10, 10) solo per estrarre il grafo logico completo:
    # con lam_util=10, ogni coppia nella cricca di utilizzo ha peso >= 2*10*1*1 - 5 = 15 > 0,
    # evitando che un arco si cancelli per coincidenza numerica.
    bqm, meta = build_bqm(
        instance,
        lam_ass=10.0,
        lam_util=10.0,
        lam_rep=10.0,
        direct_replica_penalty=direct_replica,
    )
    source_edges = list(bqm.quadratic.keys())

    # Misuro separatamente il tempo di calcolo dell'embedding su CPU
    t0 = time.perf_counter()
    embedding = find_embedding(
        source_edges,
        target_edges,
        random_seed=seed,
        tries=tries,
    )
    emb_time = time.perf_counter() - t0

    # find_embedding non lancia eccezioni se fallisce: va controllato a mano
    if not embedding or len(embedding) < len(bqm.variables):
        raise RuntimeError(
            f"Embedding fallito per {instance['id']} "
            f"({len(embedding)}/{len(bqm.variables)} variabili mappate)"
        )

    # Conversione a tipi Python nativi (str e int) per serializzazione JSON sicura
    clean_embedding = {
        str(var): [int(qubit) for qubit in chain]
        for var, chain in embedding.items()
    }
    chain_lengths = [len(chain) for chain in clean_embedding.values()]

    return {
        "instance_id": instance["id"],
        "blocco": instance["blocco"],
        "direct_replica_penalty": direct_replica,
        "embedding_time_s": round(emb_time, 4),
        "n_decision_vars": meta["n_decision_vars"],
        "n_slack_util": meta["n_slack_util"],
        "n_slack_rep": meta["n_slack_rep"],
        "n_logical_vars": meta["n_total_vars"],
        "n_interactions": meta["n_interactions"],
        "n_physical_qubits": int(sum(chain_lengths)),
        "chain_len_min": int(min(chain_lengths)),
        "chain_len_mean": round(float(np.mean(chain_lengths)), 2),
        "chain_len_max": int(max(chain_lengths)),
        "embedding": clean_embedding,
    }


def run_topology_comparison(istanze: list, direct_replica: bool, seed: int) -> None:
    """Confronta Pegasus (Advantage_system6) vs Zephyr (Advantage2_system1) su 1 istanza per blocco."""
    sample_instances = [istanze[0], istanze[4], istanze[8], istanze[12], istanze[16]]
    solvers = ["Advantage_system6", "Advantage2_system1"]

    print(
        f"{'Solver':<20} {'ID':<7} {'Blk':>3} {'LogV':>5} "
        f"{'PhysQ':>6} {'ChAvg':>6} {'ChMax':>5} {'Time(s)':>8}"
    )
    print("-" * 68)

    with Client.from_config() as client:
        for solver_name in solvers:
            solver = client.get_solver(name=solver_name)
            target_edges = list(solver.edges)

            for inst in sample_instances:
                res = compute_embedding_for_instance(
                    inst,
                    target_edges,
                    direct_replica=direct_replica,
                    seed=seed,
                )
                print(
                    f"{solver_name:<20} {res['instance_id']:<7} {res['blocco']:>3} "
                    f"{res['n_logical_vars']:>5} {res['n_physical_qubits']:>6} "
                    f"{res['chain_len_mean']:>6.2f} {res['chain_len_max']:>5} "
                    f"{res['embedding_time_s']:>8.3f}"
                )
            print("-" * 68)


def run_save_all_embeddings(
    istanze: list,
    solver_name: str,
    direct_replica: bool,
    seed: int,
) -> None:
    """Calcola e salva su disco i 20 embedding per il solver scelto."""
    mode_tag = "direct" if direct_replica else "std"
    out_dir = os.path.join("results", "embeddings", f"{solver_name}_{mode_tag}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Calcolo dei 20 embedding su {solver_name} (modalità: {mode_tag})...\n")
    print(f"{'ID':<7} {'Blk':>3} {'LogV':>5} {'PhysQ':>6} {'ChAvg':>6} {'ChMax':>5} {'Time(s)':>8}")
    print("-" * 47)

    summary = []
    with Client.from_config() as client:
        solver = client.get_solver(name=solver_name)
        target_edges = list(solver.edges)

        for inst in istanze:
            res = compute_embedding_for_instance(
                inst,
                target_edges,
                direct_replica=direct_replica,
                seed=seed,
            )

            # Salva il file completo (con la mappa qubit) per riusarlo in FixedEmbeddingComposite
            out_path = os.path.join(out_dir, f"{inst['id']}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)

            print(
                f"{res['instance_id']:<7} {res['blocco']:>3} "
                f"{res['n_logical_vars']:>5} {res['n_physical_qubits']:>6} "
                f"{res['chain_len_mean']:>6.2f} {res['chain_len_max']:>5} "
                f"{res['embedding_time_s']:>8.3f}"
            )

        
            summary.append({k: v for k, v in res.items() if k != "embedding"})

    summary_path = os.path.join(out_dir, "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nCompletato! Salvati 20 embedding e riepilogo in: {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Calcolo e salvataggio offline degli embedding D-Wave."
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Confronta Advantage_system6 (Pegasus) vs Advantage2_system1 (Zephyr) su 5 istanze.",
    )
    parser.add_argument(
        "--solver",
        type=str,
        default="Advantage2_system1",
        help="QPU target per il salvataggio dei 20 embedding.",
    )
    parser.add_argument(
        "--direct-replica",
        action="store_true",
        help="Usa penalità diretta senza slack per il vincolo repliche.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open("data/P20_scheduling_real_time_su_multicore.json", "r", encoding="utf-8") as f:
        istanze = json.load(f)["istanze"]

    if args.compare:
        run_topology_comparison(istanze, args.direct_replica, args.seed)
    else:
        run_save_all_embeddings(istanze, args.solver, args.direct_replica, args.seed)


if __name__ == "__main__":
    main()