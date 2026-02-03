import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def main():
    parser = argparse.ArgumentParser(description="MINet1.0: Multi-view Interaction Network")
    parser.add_argument("command", choices=["train", "predict", "evaluate"], help="Command to execute")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--input", help="Input file (for prediction)")
    parser.add_argument("--model", help="Path to trained model (for prediction)")
    parser.add_argument("--output", help="Output file (for predictions)")
    
    args = parser.parse_args()
    
    if args.command == "train":
        print("Training MINet1.0 model...")
        print(f"Config: {args.config}")
        print("Training implementation to be added based on requirements")
        
    elif args.command == "predict":
        if not args.input:
            raise ValueError("--input is required for predict command")
        if not args.model:
            raise ValueError("--model is required for predict command")
        print("Making predictions...")
        print(f"Input: {args.input}")
        print(f"Model: {args.model}")
        print(f"Output: {args.output}")
        print("Prediction implementation to be added")
        
    elif args.command == "evaluate":
        if not args.model:
            raise ValueError("--model is required for evaluate command")
        print("Evaluating model...")
        print(f"Model: {args.model}")
        print("Evaluation implementation to be added")


if __name__ == "__main__":
    main()
