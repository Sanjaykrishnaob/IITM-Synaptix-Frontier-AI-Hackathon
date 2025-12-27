"""Simple menu to run BeliefFlow experiments."""
import subprocess
import sys

PYTHON = sys.executable

def main():
    print("\n=== BeliefFlow Demo Menu ===\n")
    print("1. Train Medical")
    print("2. Train Financial")
    print("3. Train Medical + Transformer Baseline")
    print("4. Train Financial + Transformer Baseline")
    print("5. Show Medical Belief Scores")
    print("6. Show Financial Belief Scores")
    print("7. Eval Medical Model")
    print("0. Exit")
    
    choice = input("\nPick option: ").strip()
    
    cmds = {
        "1": [PYTHON, "train_gpu.py", "--domain", "medical", "--plot-path", "belief_medical.png"],
        "2": [PYTHON, "train_gpu.py", "--domain", "financial", "--plot-path", "belief_financial.png"],
        "3": [PYTHON, "train_gpu.py", "--domain", "medical", "--train-baseline", "--plot-path", "belief_compare.png"],
        "4": [PYTHON, "train_gpu.py", "--domain", "financial", "--train-baseline", "--plot-path", "belief_compare_financial.png"],
        "5": [PYTHON, "belief_dump.py", "--domain", "medical"],
        "6": [PYTHON, "belief_dump.py", "--domain", "financial"],
        "7": [PYTHON, "eval_model.py"],
    }
    
    if choice == "0":
        return
    elif choice in cmds:
        subprocess.run(cmds[choice])
    else:
        print("Invalid choice")

if __name__ == "__main__":
    main()
