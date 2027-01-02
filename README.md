# Progetto 20 — Scheduling Real-Time su Multicore tramite Quantum Annealing

**Autori:** Nicolò Tomei, Federico Minelli  
**Corso:** Quantum Computing  

Risoluzione diretta su QPU D-Wave (`Advantage2_system1`, topologia `[12,4] Zephyr`) del problema di **scheduling real-time partizionato (EDF) su multicore** con vincoli di capacità, repliche fault-tolerant e costi di comunicazione sul bus, confrontata con un solutore esatto (**OR-Tools CP-SAT**) e **Simulated Annealing (SA)** sulle 20 istanze del dataset (`P20-00`–`P20-19`, 5 blocchi da 4 istanze di dimensione crescente).

---

## Formulazione del problema

Dati $n$ task periodici con utilizzo $u_i$ (in decimi di core), $m$ core con capacità $U_{\max}=10$, coppie di repliche $\mathcal{F}$ e pesi di comunicazione $w_{ij} \ge 0$, si definiscono $n \cdot m$ variabili binarie $x_{ih} \in \{0,1\}$:

$$\min \; f(x) = -\sum_{1 \le i < j \le n} w_{ij} \sum_{h=1}^{m} x_{ih} x_{jh}$$

soggetto a:
- **Assegnazione:** $\sum_{h=1}^{m} x_{ih} = 1 \quad \forall t_i \in \mathcal{T}$
- **Utilizzo (EDF):** $\sum_{i=1}^{n} u_i x_{ih} \le U_{\max} \quad \forall c_h \in \mathcal{C}$
- **Repliche:** $x_{ih} + x_{jh} \le 1 \quad \forall \{t_i, t_j\} \in \mathcal{F},\; \forall c_h \in \mathcal{C}$

Il costo effettivo di comunicazione sul bus è $\sum_{i<j} w_{ij} + f(x)$.  
Nella codifica BQM (`src/bqm_builder.py`), il vincolo sulle repliche è espresso con penalità quadratica diretta $\lambda_{\text{rep}} x_{ih} x_{jh}$ (`--direct-replica`), evitando l'introduzione di $2m$ variabili slack superflue.

---

## Struttura della repository

```text
qc-project20-scheduling/
├── data/
│   └── P20_scheduling_real_time_su_multicore.json   # Dataset (20 istanze, 5 blocchi)
├── src/
│   ├── bqm_builder.py       # Costruzione BQM (dimod) + suggest_penalties / suggest_penalties_qpu
│   ├── validator.py         # Validazione indipendente dei campioni sui vincoli originali
│   ├── embed_manager.py     # Calcolo e salvataggio offline degli embedding (minorminer)
│   ├── qpu_runner.py        # Esecuzione su QPU (DWaveSampler + FixedEmbeddingComposite) e Inspector
│   └── analysis.py          # Aggregazione statistiche per blocco (media ± std) e grafici
├── results/
│   ├── classical/           # Risultati OR-Tools CP-SAT e Simulated Annealing
│   ├── embeddings/          # Embedding offline su Advantage2_system1 (_direct)
│   ├── qpu_tuning/          # Sweep parametri (moltiplicatori, chain_strength, annealing_time)
│   └── qpu_final/           # Batch finale QPU sulle 20 istanze + _summary.json
└── README.md
```

---

## Requisiti e installazione

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install dwave-ocean-sdk ortools numpy pandas matplotlib
```

Per le esecuzioni su QPU è necessario configurare il token D-Wave Leap (`dwave config create` oppure variabile d'ambiente `DWAVE_API_TOKEN`).

---

## Riproduzione degli esperimenti

### 1. Embedding offline su Zephyr (`Advantage2_system1`)
Gli embedding precalcolati con seed fisso sono già salvati in `results/embeddings/Advantage2_system1_direct/` e riutilizzati tramite `FixedEmbeddingComposite`.

### 2. Batch finale su QPU (configurazione ottimizzata)
Configurazione selezionata dopo il tuning su `P20-00`, `P20-08` e `P20-16`:
- **Codifica:** `--direct-replica`
- **Moltiplicatori (`--penalty-mode qpu`):** $\lambda_{\text{util}} = \max(0.30\,d_{\max},\,w_{\max}+0.5)$, $\lambda_{\text{ass}} = U_{\max}\lambda_{\text{util}}$, $\lambda_{\text{rep}} = 0.6\,\lambda_{\text{ass}}$
- **Parametri QPU:** `cs_prefactor = 0.45`, `annealing_time = 100 µs`, `num_reads = 2000`

```bash
python3 src/qpu_runner.py \
  --all \
  --direct-replica \
  --penalty-mode qpu \
  --cs-prefactor 0.45 \
  --anneal 100 \
  --reads 2000 \
  --tag final
```

Per ispezionare una singola istanza con il **D-Wave Problem Inspector** (es. `P20-08`):

```bash
python3 src/qpu_runner.py \
  --instance P20-08 \
  --direct-replica \
  --penalty-mode qpu \
  --cs-prefactor 0.45 \
  --anneal 100 \
  --reads 1000 \
  --tag inspect \
  --inspect
```

### 3. Analisi statistica e grafici

```bash
python3 src/analysis.py
```

---

## Sintesi dei risultati (20 istanze, media ± std per blocco)

| Blocco ($n\times m$) | Var (`Dec+Slk=Log`) | Qubit fisici ($\bar{L}/L_{\max}$) | $f^*$ (OR-Tools) | OR-Tools (ms) | Emb. CPU (ms) | QPU acc. (ms) | SA Feas% / Gap | QPU Feas% / Gap (Ott.) | Chain break % |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** (`8×3`) | `24+12=36` | `78` (`2.17/3`) | `-14.5 ± 2.4` | `13.8 ± 1.7` | `364 ± 2` | `474.8` | `76.6%` / `0.00` | `76.4%` / `0.00` (`4/4`) | `0.15%` |
| **2** (`10×3`) | `30+12=42` | `103` (`2.45/4`) | `-27.0 ± 7.7` | `67.7 ± 36.5` | `370 ± 2` | `472.6` | `54.7%` / `0.00` | `41.2%` / `0.50` (`2/4`) | `0.18%` |
| **3** (`12×3`) | `36+12=48` | `134` (`2.79/5`) | `-37.8 ± 6.8` | `94.1 ± 8.4` | `983 ± 1` | `489.7` | `84.9%` / `0.00` | `61.4%` / `2.50` (`1/4`) | `0.86%` |
| **4** (`12×4`) | `48+16=64` | `234` (`3.66/7`) | `-34.5 ± 7.9` | `74.8 ± 30.0` | `1060 ± 5` | `492.4` | `66.5%` / `1.00` | `23.0%` / `9.00` (`0/4`) | `0.70%` |
| **5** (`15×4`) | `60+16=76` | `309` (`4.07/7`) | `-52.3 ± 9.2` | `136.7 ± 73.1` | `3968 ± 151` | `483.1` | `60.8%` / `1.75` | `9.0%` / `11.00` (`0/4`) | `0.51%` |

- **Ammissibilità QPU:** 20/20 istanze risolte ammissibilmente, 7/20 all'ottimo globale esatto, *chain break* medio `< 1%` in tutti i blocchi.
- **Tempo totale QPU batch finale:** `9.65 s` (`2000 reads` per istanza).