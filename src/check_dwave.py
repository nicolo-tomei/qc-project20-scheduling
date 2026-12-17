from dwave.cloud import Client

def main():
    with Client.from_config() as client:
        qpu_solvers = client.get_solvers(qpu=True)
        print(f"Trovate {len(qpu_solvers)} QPU disponibili:\n")
        for s in qpu_solvers:
            props = s.properties
            topo = props.get("topology", {})
            print(f"=== {s.name} ===")
            print(f"  Topologia      : {topo.get('type')} (shape: {topo.get('shape')})")
            print(f"  Qubit attivi   : {len(s.nodes)}")
            print(f"  Coupler attivi : {len(s.edges)}")
            print(f"  Annealing time : {props.get('annealing_time_range')} us (default: {props.get('default_annealing_time')} us)")
            print(f"  Num reads range: {props.get('num_reads_range')}")
            print()

if __name__ == "__main__":
    main()
