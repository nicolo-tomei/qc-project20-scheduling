import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def analyze_sa(root_dir: Path) -> pd.DataFrame:
    """Carica sa_results.json e stampa le statistiche dell'esecuzione di SA per blocco."""
    sa_path = root_dir / "results" / "classical" / "sa_results.json"

    # Carica il JSON direttamente in una tabella (una riga per istanza)
    with open(sa_path, "r", encoding="utf-8") as f:
        df_sa = pd.DataFrame(json.load(f))

    # Calcola media e deviazione standard per ogni blocco (1..5)
    colonne_sa = [
        "pct_feasible",
        "pct_optimal",
        "best_obj",
        "gap",
        "pct_viol_ass",
        "pct_viol_util",
        "pct_viol_rep",
    ]
    riepilogo = df_sa.groupby("blocco")[colonne_sa].agg(["mean", "std"]).round(2)

    print("=== Risultati SA per blocco ===")
    print(riepilogo.to_string())

    return riepilogo

def plot_sa(root_dir: Path, riepilogo: pd.DataFrame):
    """Realizza grafici sulla base del riepilogo fornito"""
    # Plot 2x2: media e deviazione standard per blocco
    blocchi = riepilogo.index
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    # 1. % soluzioni ammissibili
    axes[0, 0].bar(
        blocchi, riepilogo["pct_feasible"]["mean"],
        yerr=riepilogo["pct_feasible"]["std"], capsize=4, color="steelblue",
    )
    axes[0, 0].set_title("Letture ammissibili (%)")
    axes[0, 0].set_ylim(0, 100)

    # 2. % soluzioni ottime (scala dedicata per non schiacciarla)
    axes[0, 1].bar(
        blocchi, riepilogo["pct_optimal"]["mean"],
        yerr=riepilogo["pct_optimal"]["std"], capsize=4, color="seagreen",
    )
    axes[0, 1].set_title("Letture ottime (%)")
    axes[0, 1].set_ylim(bottom=0)

    # 3. Gap medio dall'ottimo (best_obj - f*)
    axes[1, 0].bar(
        blocchi, riepilogo["gap"]["mean"],
        yerr=riepilogo["gap"]["std"], capsize=4, color="darkorange",
    )
    axes[1, 0].set_title("Distanza dall'ottimo (gap)")
    axes[1, 0].set_ylim(bottom=0)

    # 4. Violazioni per vincolo (barre affiancate perché possono sovrapporsi)
    w = 0.25
    axes[1, 1].bar(blocchi - w, riepilogo["pct_viol_ass"]["mean"], width=w, label="Assegnazione")
    axes[1, 1].bar(blocchi,     riepilogo["pct_viol_util"]["mean"], width=w, label="Utilizzo")
    axes[1, 1].bar(blocchi + w, riepilogo["pct_viol_rep"]["mean"], width=w, label="Repliche")
    axes[1, 1].set_title("Violazioni vincoli (%)")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.set_xlabel("Blocco")
        ax.set_xticks(blocchi)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(root_dir / "results" / "classical" / "sa_plot.png", dpi=150)
    # plt.show()

def analyze_embeddings(root_dir: Path) -> pd.DataFrame:
    """Carica _summary.json e stampa le statistiche di embedding per blocco."""
    embed_path = root_dir / "results" / "embeddings" / "Advantage2_system1_direct" / "_summary.json"

    with open(embed_path, "r", encoding="utf-8") as f:
        df_embed = pd.DataFrame(json.load(f))

    # Allinea il nome della colonna id agli altri JSON del progetto
    df_embed = df_embed.rename(columns={"instance_id": "id"})

    # 'first' per i valori fissi nel blocco, mean/std per quelli che cambiano
    riepilogo = (
        df_embed.groupby("blocco")
        .agg(
            {
                "n_decision_vars": "first",
                "n_logical_vars": "first",
                "n_interactions": "first",
                "n_physical_qubits": ["mean", "std"],
                "chain_len_mean": ["mean", "std"],
                "chain_len_max": ["mean", "std"],
                "embedding_time_s": ["mean", "std"],
            }
        )
        .round(3)
    )

    print("\n=== Risultati Embedding per blocco ===")
    print(riepilogo.to_string())

    return riepilogo

def plot_embeddings(root_dir: Path, riepilogo: pd.DataFrame):
    """Genera e salva il grafico 2x2 delle statistiche di embedding per blocco."""
    blocchi = riepilogo.index
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    # 1. Variabili decisionali, variabili logiche (con slack) e qubit fisici
    w = 0.25
    axes[0, 0].bar(
        blocchi - w, riepilogo["n_decision_vars"]["first"],
        width=w, label="Decisionali", color="gray",
    )
    axes[0, 0].bar(
        blocchi, riepilogo["n_logical_vars"]["first"],
        width=w, label="Logiche (con slack)", color="steelblue",
    )
    axes[0, 0].bar(
        blocchi + w, riepilogo["n_physical_qubits"]["mean"],
        yerr=riepilogo["n_physical_qubits"]["std"], capsize=3,
        width=w, label="Qubit fisici", color="mediumpurple",
    )
    axes[0, 0].set_title("Variabili e qubit fisici")
    axes[0, 0].legend()

    # 2. Numero di interazioni nel BQM (valore fisso nel blocco)
    axes[0, 1].bar(
        blocchi, riepilogo["n_interactions"]["first"],
        color="slateblue",
    )
    axes[0, 1].set_title("Interazioni BQM")

    # 3. Lunghezza delle catene (media vs massima)
    wc = 0.35
    axes[1, 0].bar(
        blocchi - wc / 2, riepilogo["chain_len_mean"]["mean"],
        yerr=riepilogo["chain_len_mean"]["std"], capsize=4,
        width=wc, label="Media", color="seagreen",
    )
    axes[1, 0].bar(
        blocchi + wc / 2, riepilogo["chain_len_max"]["mean"],
        yerr=riepilogo["chain_len_max"]["std"], capsize=4,
        width=wc, label="Massima", color="teal",
    )
    axes[1, 0].set_title("Lunghezza catene (qubit per variabile)")
    axes[1, 0].legend()

    # 4. Tempo di embedding (s)
    axes[1, 1].bar(
        blocchi, riepilogo["embedding_time_s"]["mean"],
        yerr=riepilogo["embedding_time_s"]["std"], capsize=4,
        color="darkorange",
    )
    axes[1, 1].set_title("Tempo di embedding (s)")

    for ax in axes.flat:
        ax.set_xlabel("Blocco")
        ax.set_xticks(blocchi)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = root_dir / "results" / "embeddings" / "Advantage2_system1_direct" / "embeddings_plot.png"
    plt.savefig(out_path, dpi=150)
    # plt.show()

def analyze_ortools(root_dir: Path) -> pd.DataFrame:
    """Carica ortools_results.json e stampa le statistiche baseline per blocco."""
    or_path = root_dir / "results" / "classical" / "ortools_results.json"

    with open(or_path, "r", encoding="utf-8") as f:
        df_or = pd.DataFrame(json.load(f))

    # Controlla che tutte le istanze siano state risolte all'ottimo certificato
    non_ottime = df_or[df_or["status"] != "OPTIMAL"]["id"].tolist()
    if non_ottime:
        print(f"Attenzione, istanze non OPTIMAL: {non_ottime}")

    colonne_or = ["objective", "bus_cost", "solve_time_s"]
    riepilogo = df_or.groupby("blocco")[colonne_or].agg(["mean", "std"]).round(4)

    print("\n=== Risultati OR-Tools (baseline esatta) per blocco ===")
    print(riepilogo.to_string())

    return riepilogo

def plot_times(
    root_dir: Path,
    riepilogo_ortools: pd.DataFrame,
    riepilogo_embeddings: pd.DataFrame,
    riepilogo_qpu: pd.DataFrame = None,
):
    """Confronta i tempi medi (e std) per blocco: OR-Tools vs Embedding (vs QPU)."""
    blocchi = riepilogo_ortools.index
    fig, ax = plt.subplots(figsize=(8, 5))

    if (
        riepilogo_qpu is None
        or "qpu_access_time_s" not in riepilogo_qpu.columns.get_level_values(0)
    ):
        # 2 barre affiancate: OR-Tools e Embedding
        w = 0.35
        ax.bar(
            blocchi - w / 2, riepilogo_ortools["solve_time_s"]["mean"],
            yerr=riepilogo_ortools["solve_time_s"]["std"], capsize=4,
            width=w, label="OR-Tools (classico esatto)", color="seagreen",
        )
        ax.bar(
            blocchi + w / 2, riepilogo_embeddings["embedding_time_s"]["mean"],
            yerr=riepilogo_embeddings["embedding_time_s"]["std"], capsize=4,
            width=w, label="Embedding (CPU)", color="mediumpurple",
        )
    else:
        # 3 barre affiancate appena sarà pronto riepilogo_qpu
        w = 0.25
        ax.bar(
            blocchi - w, riepilogo_ortools["solve_time_s"]["mean"],
            yerr=riepilogo_ortools["solve_time_s"]["std"], capsize=4,
            width=w, label="OR-Tools (classico esatto)", color="seagreen",
        )
        ax.bar(
            blocchi, riepilogo_embeddings["embedding_time_s"]["mean"],
            yerr=riepilogo_embeddings["embedding_time_s"]["std"], capsize=4,
            width=w, label="Embedding (CPU)", color="mediumpurple",
        )
        ax.bar(
            blocchi + w, riepilogo_qpu["qpu_access_time_s"]["mean"],
            yerr=riepilogo_qpu["qpu_access_time_s"]["std"].fillna(0), capsize=4,
            width=w, label="QPU (access time)", color="darkorange",
        )

    ax.set_yscale("log")
    ax.set_title("Confronto tempi per blocco (scala logaritmica)")
    ax.set_xlabel("Blocco")
    ax.set_ylabel("Tempo (s)")
    ax.set_xticks(blocchi)
    ax.grid(axis="y", which="both", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(root_dir / "results" / "times_comparison.png", dpi=150)
    # plt.show()

def analyze_qpu(root_dir: Path) -> pd.DataFrame | None:
    """Carica results/qpu_final/_summary.json e stampa le statistiche QPU per blocco."""
    qpu_path = root_dir / "results" / "qpu_final" / "_summary.json"
    if not qpu_path.exists():
        print("\n[INFO] File QPU non ancora presente: results/qpu_final/_summary.json")
        return None

    # Ottimi esatti per istanza, usati per calcolare il gap (best_obj - f*)
    or_path = root_dir / "results" / "classical" / "ortools_results.json"
    with open(or_path, "r", encoding="utf-8") as f:
        ottimi = {r["id"]: float(r["objective"]) for r in json.load(f)}

    with open(qpu_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Estrae i campi utili dalla struttura annidata prodotta da qpu_runner.py
    righe = []
    for rec in records:
        s = rec["summary"]
        inst_id = rec["instance_id"]
        best_obj = s.get("best_feasible_objective")
        f_star = ottimi.get(inst_id)

        righe.append({
            "id": inst_id,
            "blocco": rec["blocco"],
            "pct_feasible": s.get("feasible_pct"),
            "pct_optimal": s.get("optimal_pct"),        # opzionale: vedi nota sotto
            "best_obj": best_obj,
            "gap": (best_obj - f_star) if (best_obj is not None and f_star is not None) else None,
            "chain_break_pct": (s["mean_chain_break_frac"] * 100) if s.get("mean_chain_break_frac") is not None else None,
            "zero_break_pct": s.get("zero_chain_break_pct"),
            "qpu_access_time_s": (s["qpu_access_time_us"] / 1e6) if s.get("qpu_access_time_us") is not None else None,
            "qpu_sampling_time_s": (s["qpu_sampling_time_us"] / 1e6) if s.get("qpu_sampling_time_us") is not None else None,
            "pct_viol_ass": s.get("pct_viol_ass"),      # opzionali: vedi nota sotto
            "pct_viol_util": s.get("pct_viol_util"),
            "pct_viol_rep": s.get("pct_viol_rep"),
        })

    df_qpu = pd.DataFrame(righe)

    # Mantiene solo le colonne che hanno almeno un valore valido
    colonne_base = [
        "pct_feasible",
        "pct_optimal",
        "best_obj",
        "gap",
        "chain_break_pct",
        "zero_break_pct",
        "qpu_access_time_s",
        "qpu_sampling_time_s",
        "pct_viol_ass",
        "pct_viol_util",
        "pct_viol_rep",
    ]
    colonne_valide = [c for c in colonne_base if df_qpu[c].notna().any()]

    riepilogo = df_qpu.groupby("blocco")[colonne_valide].agg(["mean", "std"]).round(4)

    print("\n=== Risultati QPU per blocco ===")
    print(riepilogo.to_string())

    # Segnala eventuali istanze senza soluzioni ammissibili (escluse automaticamente dalle medie di best_obj e gap)
    nessuna_feas = df_qpu[df_qpu["best_obj"].isna()]["id"].tolist()
    if nessuna_feas:
        print(f"Attenzione, nessuna lettura ammissibile per: {nessuna_feas}")

    return riepilogo

def plot_qpu(root_dir: Path, riepilogo: pd.DataFrame | None):
    """Genera e salva il grafico 2x3 delle statistiche QPU per blocco."""
    if riepilogo is None:
        return

    blocchi = riepilogo.index
    colonne = riepilogo.columns.get_level_values(0)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))

    # 1. % soluzioni ammissibili
    axes[0, 0].bar(
        blocchi, riepilogo["pct_feasible"]["mean"],
        yerr=riepilogo["pct_feasible"]["std"].fillna(0), capsize=4, color="steelblue",
    )
    axes[0, 0].set_title("Letture ammissibili (%)")
    axes[0, 0].set_ylim(0, 100)

    # 2. % soluzioni ottime (opzionale: dipende dalla modifica a qpu_runner.py)
    axes[0, 1].set_title("Letture ottime (%)")
    if "pct_optimal" in colonne:
        axes[0, 1].bar(
            blocchi, riepilogo["pct_optimal"]["mean"],
            yerr=riepilogo["pct_optimal"]["std"].fillna(0), capsize=4, color="seagreen",
        )
    else:
        axes[0, 1].text(
            0.5, 0.5, "Non presente in _summary.json",
            ha="center", va="center", transform=axes[0, 1].transAxes, color="gray",
        )

    # 3. Gap medio dall'ottimo (best_obj - f*)
    axes[0, 2].set_title("Distanza dall'ottimo (gap)")
    if "gap" in colonne:
        axes[0, 2].bar(
            blocchi, riepilogo["gap"]["mean"],
            yerr=riepilogo["gap"]["std"].fillna(0), capsize=4, color="darkorange",
        )
    else:
        axes[0, 2].text(
            0.5, 0.5, "Nessuna soluzione ammissibile",
            ha="center", va="center", transform=axes[0, 2].transAxes, color="gray",
        )

    # 4. Frazione media di catene rotte per lettura (%)
    axes[1, 0].bar(
        blocchi, riepilogo["chain_break_pct"]["mean"],
        yerr=riepilogo["chain_break_pct"]["std"].fillna(0), capsize=4, color="indianred",
    )
    axes[1, 0].set_title("Catene rotte medie (%)")

    # 5. Letture senza alcuna rottura di catena (%)
    axes[1, 1].bar(
        blocchi, riepilogo["zero_break_pct"]["mean"],
        yerr=riepilogo["zero_break_pct"]["std"].fillna(0), capsize=4, color="teal",
    )
    axes[1, 1].set_title("Letture senza rotture (%)")
    axes[1, 1].set_ylim(0, 100)

    # 6. Violazioni per vincolo (opzionali: dipendono dalla modifica a qpu_runner.py)
    axes[1, 2].set_title("Violazioni vincoli (%)")
    viol_cols = ["pct_viol_ass", "pct_viol_util", "pct_viol_rep"]
    if all(c in colonne for c in viol_cols):
        w = 0.25
        axes[1, 2].bar(blocchi - w, riepilogo["pct_viol_ass"]["mean"], width=w, label="Assegnazione")
        axes[1, 2].bar(blocchi,     riepilogo["pct_viol_util"]["mean"], width=w, label="Utilizzo")
        axes[1, 2].bar(blocchi + w, riepilogo["pct_viol_rep"]["mean"], width=w, label="Repliche")
        axes[1, 2].legend()
    else:
        axes[1, 2].text(
            0.5, 0.5, "Non presenti in _summary.json",
            ha="center", va="center", transform=axes[1, 2].transAxes, color="gray",
        )

    for ax in axes.flat:
        ax.set_xlabel("Blocco")
        ax.set_xticks(blocchi)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(root_dir / "results" / "qpu_final" / "qpu_plot.png", dpi=150)
    # plt.show()

def results_analysis():
    root_dir = Path(__file__).resolve().parent.parent

    riepilogo_sa = analyze_sa(root_dir)
    riepilogo_embeddings = analyze_embeddings(root_dir)
    riepilogo_ortools = analyze_ortools(root_dir)
    riepilogo_qpu = analyze_qpu(root_dir)
    
    plot_sa(root_dir, riepilogo_sa)
    plot_embeddings(root_dir, riepilogo_embeddings)
    plot_qpu(root_dir, riepilogo_qpu)
    plot_times(root_dir, riepilogo_ortools, riepilogo_embeddings, riepilogo_qpu)

if __name__ == "__main__":
    results_analysis()