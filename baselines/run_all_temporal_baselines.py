import argparse
import json
import subprocess
import sys
import time
import os


def run_model(model_name: str, dataset: str, num_epochs: int, gpu: int):
    print(f"\n{'='*50}\nRunning {model_name} on {dataset} ({num_epochs} epoch(s))...\n{'='*50}")
    t0 = time.time()
    
    if model_name == "EdgeBank":
        cmd = [
            sys.executable, "evaluate_link_prediction.py",
            "--dataset_name", dataset,
            "--model_name", "EdgeBank",
            "--edge_bank_memory_mode", "time_window_mode",
            "--time_window_mode", "fixed_proportion",
            "--num_runs", "1",
        ]
    else:
        cmd = [
            sys.executable, "train_link_prediction.py",
            "--dataset_name", dataset,
            "--model_name", model_name,
            "--num_epochs", str(num_epochs),
            "--num_runs", "1",
            "--gpu", str(gpu),
            "--load_best_configs",
        ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elapsed = round(time.time() - t0, 2)
        success = proc.returncode == 0
        tail_out = "\n".join((proc.stdout or "").splitlines()[-15:])
        tail_err = "\n".join((proc.stderr or "").splitlines()[-15:]) if not success else ""
        status = "OK" if success else f"FAILED (code {proc.returncode})"
        print(f"-> {model_name}: {status} in {elapsed}s")
        if not success:
            print("Error snippet:\n", tail_err)
        return {
            "status": status,
            "seconds": elapsed,
            "stdout_tail": tail_out,
            "stderr_tail": tail_err,
        }
    except Exception as e:
        return {"status": f"ERROR: {e}", "seconds": round(time.time() - t0, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="wikipedia")
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["EdgeBank", "JODIE", "DyRep", "TGAT", "GraphMixer", "DyGFormer", "TGN"],
    )
    args = parser.parse_args()

    results = {
        "dataset": args.dataset_name,
        "num_epochs": args.num_epochs,
        "models": {},
    }

    for m in args.models:
        results["models"][m] = run_model(m, args.dataset_name, args.num_epochs, args.gpu)

    out_path = f"results/temporal/{args.dataset_name}_smoke_test.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone! Saved summary to {out_path}")


if __name__ == "__main__":
    main()
