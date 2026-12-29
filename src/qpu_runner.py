import argparse
import json
import logging
import os
from datetime import datetime, timezone
import numpy as np
from bqm_builder import build_bqm, suggest_penalties, suggest_penalties_qpu
 
try:
    import dwave.inspector
    HAS_INSPECTOR = True
except ImportError:
    HAS_INSPECTOR = False

from dwave.system import DWaveSampler, FixedEmbeddingComposite
from dwave.embedding.chain_strength import uniform_torque_compensation


try:
    from validator import evaluate_sample
    HAS_VALIDATOR = True
except ImportError:
    evaluate_sample = None
    HAS_VALIDATOR = False


def load_instances(path: str = "data/P20_scheduling_real_time_su_multicore.json") -> dict:
    """Carica le 20 istanze indicizzate per ID."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {inst["id"]: inst for inst in data["istanze"]}


def load_ortools_optima(path: str = "results/classical/ortools_results.json") -> dict:
    """Carica gli ottimi esatti OR-Tools (se presenti) per calcolare optimal_pct."""
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return {r["id"]: float(r["objective"]) for r in json.load(f)}


def load_embedding(instance_id: str, solver_name: str, direct_replica: bool = False) -> dict:
    """Carica l'embedding offline salvato in results/embeddings/."""
    mode_tag = "direct" if direct_replica else "std"
    emb_path = os.path.join("results", "embeddings", f"{solver_name}_{mode_tag}", f"{instance_id}.json")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(
            f"Embedding non trovato in {emb_path}. Esegui prima embed_manager.py."
        )
    with open(emb_path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_num(x: float) -> str:
    """Formatta numeri per le label."""
    return f"{x:g}"


def build_run_label(
    inst_id: str,
    tag: str,
    solver_name: str,
    cs_prefactor: float,
    annealing_time: float,
    num_reads: int,
    lam_override: tuple[float, float, float] | None,
    direct_replica: bool,
    penalty_mode: str = "sa"
) -> str:
    """Genera una label univoca e leggibile sia per Leap sia per il nome file JSON."""
    parts = [inst_id, tag]
    if solver_name != "Advantage2_system1":
        parts.append(solver_name)
    if direct_replica:
        parts.append("direct")
    if lam_override is not None:
        la, lu, lr = lam_override
        parts.append(f"l{format_num(la)}-{format_num(lu)}-{format_num(lr)}")
    elif penalty_mode != "sa":
        parts.append(penalty_mode)
    parts.append(f"cs{format_num(cs_prefactor)}")
    parts.append(f"at{int(annealing_time)}")
    parts.append(f"r{num_reads}")
    return "_".join(parts)


def summarize_sampleset(
    instance: dict,
    sampleset,
    exact_obj: float | None = None,
) -> dict:
    """Calcola metriche QPU pesate su num_occurrences (+ validazione se disponibile)."""
    records = sampleset.record
    total_reads = int(np.sum(records.num_occurrences))

    weighted_cbf = float(
        np.sum(records.chain_break_fraction * records.num_occurrences) / total_reads
    )
    zero_break_reads = int(
        np.sum(records.num_occurrences[records.chain_break_fraction == 0.0])
    )

    timing = sampleset.info.get("timing", {})
    summary = {
        "problem_id": sampleset.info.get("problem_id"),
        "problem_label": sampleset.info.get("problem_label"),
        "total_reads": total_reads,
        "unique_samples": len(records),
        "best_bqm_energy": float(sampleset.first.energy),
        "best_sample_chain_break_frac": float(sampleset.first.chain_break_fraction),
        "mean_chain_break_frac": round(weighted_cbf, 5),
        "zero_chain_break_pct": round(100.0 * zero_break_reads / total_reads, 2),
        "qpu_access_time_us": timing.get("qpu_access_time"),
        "qpu_sampling_time_us": timing.get("qpu_sampling_time"),
        "qpu_programming_time_us": timing.get("qpu_programming_time"),
    }

    if HAS_VALIDATOR:
        feasible_reads = 0
        optimal_reads = 0
        viol_ass_reads = 0
        viol_util_reads = 0
        viol_rep_reads = 0
        best_feas_obj = None
        best_feas_bus = None
        best_feas_energy = None

        for sample, energy, num_occ in sampleset.data(["sample", "energy", "num_occurrences"]):
            res = evaluate_sample(instance, {k: int(v) for k, v in sample.items()})
            viols = res["violations"]
            occ = int(num_occ)

            if viols["assignment"] > 0:
                viol_ass_reads += occ
            if viols["utilization"] > 0:
                viol_util_reads += occ
            if viols["replica"] > 0:
                viol_rep_reads += occ

            if res["feasible"]:
                feasible_reads += occ
                obj = float(res["objective"])
                if exact_obj is not None and abs(obj - exact_obj) <= 1e-6:
                    optimal_reads += occ
                if best_feas_obj is None or obj < best_feas_obj:
                    best_feas_obj = obj
                    best_feas_bus = float(res["bus_cost"])
                    best_feas_energy = float(energy)

        summary.update({
            "feasible_reads": feasible_reads,
            "feasible_pct": round(100.0 * feasible_reads / total_reads, 2),
            "optimal_reads": optimal_reads if exact_obj is not None else None,
            "optimal_pct": round(100.0 * optimal_reads / total_reads, 2) if exact_obj is not None else None,
            "best_feasible_objective": best_feas_obj,
            "best_feasible_bus_cost": best_feas_bus,
            "best_feasible_bqm_energy": best_feas_energy,
            "pct_viol_ass": round(100.0 * viol_ass_reads / total_reads, 2),
            "pct_viol_util": round(100.0 * viol_util_reads / total_reads, 2),
            "pct_viol_rep": round(100.0 * viol_rep_reads / total_reads, 2),
        })

    return summary


def run_instance_on_qpu(
    instance: dict,
    qpu_sampler: DWaveSampler,
    solver_name: str,
    num_reads: int,
    annealing_time: float,
    cs_prefactor: float,
    lam_override: tuple[float, float, float] | None,
    direct_replica: bool,
    tag: str,
    out_dir: str,
    exact_obj: float | None = None,
    penalty_mode: str = "sa"
):
    """Costruisce il BQM, fissa l'embedding salvato, lancia la QPU e salva tutto su JSON."""
    inst_id = instance["id"]
    emb_data = load_embedding(inst_id, solver_name, direct_replica=direct_replica)
    embedding = emb_data["embedding"]

    if lam_override is not None:
        la, lu, lr = lam_override
        eff_penalty_mode = "override"
    elif penalty_mode == "qpu":
        la, lu, lr = suggest_penalties_qpu(instance)
        eff_penalty_mode = "qpu"
    else:
        la, lu, lr = suggest_penalties(instance)
        eff_penalty_mode = "sa"

    bqm, bqm_meta = build_bqm(
        instance,
        lam_ass=la,
        lam_util=lu,
        lam_rep=lr,
        direct_replica_penalty=direct_replica,
    )

    chain_strength = round(
        float(uniform_torque_compensation(bqm, embedding=embedding, prefactor=cs_prefactor)),
        4,
    )

    label = build_run_label(
        inst_id=inst_id,
        tag=tag,
        solver_name=solver_name,
        cs_prefactor=cs_prefactor,
        annealing_time=annealing_time,
        num_reads=num_reads,
        lam_override=lam_override,
        direct_replica=direct_replica,
        penalty_mode=penalty_mode,
    )

    composite = FixedEmbeddingComposite(qpu_sampler, embedding)
    sampleset = composite.sample(
        bqm,
        num_reads=num_reads,
        annealing_time=annealing_time,
        chain_strength=chain_strength,
        label=label,
        return_embedding=True,
    )
    sampleset.resolve()

    summary = summarize_sampleset(instance, sampleset, exact_obj=exact_obj)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "solver": solver_name,
        "instance_id": inst_id,
        "blocco": instance["blocco"],
        "params": {
            "tag": tag,
            "num_reads": num_reads,
            "annealing_time_us": annealing_time,
            "cs_prefactor": cs_prefactor,
            "chain_strength": chain_strength,
            "lam_ass": la,
            "lam_util": lu,
            "lam_rep": lr,
            "direct_replica_penalty": direct_replica,
            "penalty_mode": eff_penalty_mode
        },
        "bqm_meta": bqm_meta,
        "embedding_meta": {k: v for k, v in emb_data.items() if k != "embedding"},
        "summary": summary,
        "sampleset": sampleset.to_serializable(),
    }

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{label}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    return sampleset, payload, out_path


def print_run_report(payload: dict, out_path: str) -> None:
    s = payload["summary"]
    p = payload["params"]
    qpu_ms = (s["qpu_access_time_us"] or 0) / 1000.0
    print(f"\n=== Risultato QPU: {payload['instance_id']} (Blocco {payload['blocco']}) ===")
    print(f"  Label Leap      : {s['problem_label']}")
    print(f"  Moltiplicatori  : lam_ass={p['lam_ass']}, lam_util={p['lam_util']}, lam_rep={p['lam_rep']}")
    print(f"  Parametri QPU   : reads={p['num_reads']}, anneal={p['annealing_time_us']} us, "
          f"chain_strength={p['chain_strength']} (prefactor={p['cs_prefactor']})")
    print(f"  QPU access time : {qpu_ms:.2f} ms ({qpu_ms / 1000.0:.4f} s)")
    print(f"  Best BQM energy : {s['best_bqm_energy']:.3f} (chain_break={s['best_sample_chain_break_frac']*100:.2f}%)")
    print(f"  Chain breaks avg: {s['mean_chain_break_frac']*100:.2f}% | "
          f"Letture senza rotture: {s['zero_chain_break_pct']:.1f}%")
    if HAS_VALIDATOR:
        opt_str = f"{s['optimal_pct']:.1f}% ({s['optimal_reads']}/{s['total_reads']})" if s["optimal_pct"] is not None else "N/A"
        print(f"  Ammissibili     : {s['feasible_pct']:.1f}% ({s['feasible_reads']}/{s['total_reads']}) | "
              f"Best obj: {s['best_feasible_objective']} (bus: {s['best_feasible_bus_cost']})")
        print(f"  Ottime / Viol%  : opt={opt_str} | "
              f"viol A={s['pct_viol_ass']:.1f}% U={s['pct_viol_util']:.1f}% R={s['pct_viol_rep']:.1f}%")
    else:
        print("  [Nota] validator.py non ancora presente.")
    print(f"  Salvato in      : {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Esecuzione su QPU D-Wave con FixedEmbeddingComposite.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--instance", type=str, help="Singola istanza da eseguire")
    group.add_argument("--all", action="store_true", help="Esegue tutte le 20 istanze (batch finale)")

    parser.add_argument("--solver", type=str, default="Advantage2_system1")
    parser.add_argument("--reads", type=int, default=1000)
    parser.add_argument("--anneal", type=float, default=20.0, help="Annealing time in microsecondi")
    parser.add_argument("--cs-prefactor", type=float, default=1.414, help="Prefactor per uniform_torque_compensation")
    parser.add_argument("--lambdas", type=float, nargs=3, metavar=("ASS", "UTIL", "REP"), default=None,
                        help="Override manuale dei 3 moltiplicatori")
    parser.add_argument("--direct-replica", action="store_true")
    parser.add_argument("--tag", type=str, default="tuning", help="Etichetta esperimento (es. pilot, tuning, final)")
    parser.add_argument("--out-dir", type=str, default=None, help="Cartella di output (default: qpu_tuning o qpu_final)")
    parser.add_argument("--inspect", action="store_true", help="Apre il D-Wave Problem Inspector (solo con --instance)")
    parser.add_argument("--penalty-mode", choices=["sa", "qpu"], default="sa", help="Regola moltiplicatori: 'sa' (default bqm_builder) o 'qpu' (bilanciata QPU)",)
    args = parser.parse_args()


    instances_map = load_instances()
    ortools_optima = load_ortools_optima()

    if args.out_dir:
        out_dir = args.out_dir
    else:
        out_dir = os.path.join("results", "qpu_final" if args.all else "qpu_tuning")

    lam_override = tuple(args.lambdas) if args.lambdas else None
    target_ids = list(instances_map.keys()) if args.all else [args.instance]

    if args.instance and args.instance not in instances_map:
        raise ValueError(f"Istanza '{args.instance}' non trovata nel JSON.")

    qpu_sampler = DWaveSampler(solver=args.solver)
    total_qpu_us = 0
    batch_summary = []

    try:
        for inst_id in target_ids:
            sampleset, payload, out_path = run_instance_on_qpu(
                instance=instances_map[inst_id],
                qpu_sampler=qpu_sampler,
                solver_name=args.solver,
                num_reads=args.reads,
                annealing_time=args.anneal,
                cs_prefactor=args.cs_prefactor,
                lam_override=lam_override,
                direct_replica=args.direct_replica,
                tag=args.tag,
                out_dir=out_dir,
                exact_obj=ortools_optima.get(inst_id),
                penalty_mode=args.penalty_mode,
            )
            total_qpu_us += payload["summary"]["qpu_access_time_us"] or 0
            print_run_report(payload, out_path)

            batch_summary.append({
                k: v for k, v in payload.items() if k != "sampleset"
            })

            if args.inspect and not args.all:
                if not HAS_INSPECTOR:
                    print("\n[Avviso Inspector] Pacchetto dwave.inspector non installato.")
                else:
                    # Forza la stampa dell'URL locale in terminale
                    insp_logger = logging.getLogger("dwave.inspector")
                    insp_logger.setLevel(logging.INFO)
                    if not insp_logger.handlers:
                        insp_logger.addHandler(logging.StreamHandler())

                    print("\nAvvio D-Wave Problem Inspector...")
                    try:
                        dwave.inspector.show(sampleset)
                    except Exception as e:
                        print(f"[Avviso Inspector] Impossibile aprire l'inspector: {e}")

        if args.all:
            summary_path = os.path.join(out_dir, "_summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(batch_summary, f, indent=2, default=str)
            print(f"\nRiepilogo batch salvato in: {summary_path}")

    finally:
        qpu_sampler.client.close()

    print(f"\nTempo QPU totale consumato in questa sessione: {total_qpu_us / 1000.0:.2f} ms ({total_qpu_us / 1e6:.4f} s)")


if __name__ == "__main__":
    main()