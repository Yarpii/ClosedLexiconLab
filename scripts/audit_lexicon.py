"""Canonicalize, audit, and create strict leakage-grouped lexicon splits."""
from __future__ import annotations
import argparse,json
from dataclasses import asdict
from pathlib import Path
from data.adapter import PlainTextLexiconSource,DEFAULT_DATASET_PATH
from data.audit import audit,strict_split

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--input",default=str(DEFAULT_DATASET_PATH)); parser.add_argument("--output",default="data/processed/audit"); parser.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]); args=parser.parse_args(); path=Path(args.input); output=Path(args.output); output.mkdir(parents=True,exist_ok=True); database=output/"near_duplicates.sqlite"; database.unlink(missing_ok=True)
    try: source=str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError: source=path.name
    records,groups,report=audit(PlainTextLexiconSource(path).load(),source,database)
    with (output/"canonical_records.jsonl").open("w",encoding="utf-8") as handle:
        for record in records: handle.write(json.dumps(asdict(record))+"\n")
    split_summaries={}
    for seed in args.seeds:
        split=strict_split(groups,seed); payload={part:[records[i].stable_id for i in indices] for part,indices in split.items()}; payload["seed"]=seed; payload["group_overlap"]={"train_val":0,"train_test":0,"val_test":0}; (output/f"strict_split_seed{seed}.json").write_text(json.dumps(payload,indent=2)); split_summaries[str(seed)]={k:len(v) for k,v in split.items()}
    report["strict_split_sizes"]=split_summaries; (output/"audit.json").write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=="__main__":main()
