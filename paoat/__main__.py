import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="python -m paoat")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Verify ten labelled ALC examples with HermiT")
    label = commands.add_parser("label", help="Ask HermiT an instance question")
    label.add_argument("file", type=Path)
    predict = commands.add_parser("predict", help="Run one checkpoint on an instance query")
    predict.add_argument("file", type=Path)
    predict.add_argument("checkpoint", type=Path)
    predict.add_argument("--canonical", action="store_true",
                         help="Sort axioms for legacy sequence checkpoints at inference")
    default_data = Path("data/generated/smoke.jsonl")
    generate = commands.add_parser("generate")
    generate.add_argument("--path", type=Path, default=default_data)
    generate.add_argument("--groups", type=int, default=48)
    generate.add_argument("--seed", type=int, default=42)
    train = commands.add_parser("train")
    train.add_argument("--data", type=Path, default=default_data)
    train.add_argument("--out", type=Path, default=Path("runs"))
    train.add_argument("--versions", nargs="+", choices=["V0", "V1", "V2", "V3", "C1"],
                       help="Default all versions for id, V3 for shared/bound")
    train.add_argument("--preset", choices=["tiny", "full"], default="tiny")
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", choices=["cpu", "cuda"])
    from .features import ORDERS
    train.add_argument("--symbols", choices=["id", "shared", "bound"], default="id",
                       help="shared/bound require --order set and exclude C1")
    train.add_argument("--order", choices=ORDERS,
                       help="Default canonical for id, set for shared/bound")
    from .model import READOUTS
    train.add_argument("--readout", choices=READOUTS, default="cls",
                       help="Select the query representation used by the classifier")
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "predict":
        from .predict import predict
        predict(**args)
    if command == "check":
        from .examples import check
        check()
    if command == "label":
        from .reasoner import Hermit
        obj = json.loads(args["file"].read_text(encoding="utf-8-sig"))
        print(Hermit().label(obj["axioms"], obj["query"]))
    if command == "generate":
        from .data import generate
        generate(**args)
    if command == "train":
        from .train import train
        invariant = args["symbols"] != "id"
        args["versions"] = args["versions"] or (["V3"] if invariant else ["V0", "V1", "V2", "V3", "C1"])
        args["order"] = args["order"] or ("set" if invariant else "canonical")
        if invariant and (args["order"] != "set" or "C1" in args["versions"]):
            parser.error("shared/bound require --order set and exclude C1")
        train(**args)


if __name__ == "__main__":
    main()
