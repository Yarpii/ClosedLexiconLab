"""Synthetic 500k disk-backed LSH stress test; makes no language claim."""
from __future__ import annotations
import argparse,json,random,time,tracemalloc
from pathlib import Path
from data.audit import CanonicalRecord,strict_split
from data.minhash_lsh import DiskBackedMinHashLSH,band_keys,definition_shingles,disk_backed_near_duplicate_pairs,minhash_signature

def record(index,tokens):
    text=" ".join(tokens); return CanonicalRecord(str(index),f"word{index}",f"word{index}",text,text,tuple(tokens),"synthetic-stress",())

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--records",type=int,default=500_000); parser.add_argument("--output",default="results/data_audit_stress.json"); args=parser.parse_args(); n=args.records; output=Path(args.output); database=output.with_suffix(".sqlite"); database.unlink(missing_ok=True); started=time.perf_counter(); tracemalloc.start(); index=DiskBackedMinHashLSH(database); pending=[]; vocabulary=[f"semantic{i}" for i in range(8192)]
    for i in range(n):
        tokens=("a","kind","of",vocabulary[i%8192],vocabulary[(i*37+11)%8192],f"detail{i%100003}"); shingles=definition_shingles(tokens); keys=band_keys(minhash_signature(shingles))
        pending.extend((key,len(shingles),i) for key in keys)
        if len(pending)>=16000:index.insert_many(pending); pending=[]
    if pending:index.insert_many(pending)
    bucket_diagnostics=index.diagnostics(); index.close()
    # Recall is measured through the complete candidate+verification path.
    sample=[]; expected=[]
    for i in range(5000):
        tokens=("a","specific","kind","of",f"topic{i}",f"detail{i%997}","described","clearly"); original=len(sample); sample.append(record(original,tokens))
        if i<250:
            changed=tokens+("plainly",); duplicate=len(sample); sample.append(record(duplicate,changed)); expected.append((original,duplicate))
    recall_db=output.with_name(output.stem+"_recall.sqlite"); recall_db.unlink(missing_ok=True); found,recall_diag=disk_backed_near_duplicate_pairs(sample,.85,recall_db); found=set(found); recall=sum(pair in found for pair in expected)/len(expected)
    rng=random.Random(0); groups=[]; cursor=0
    while cursor<n:
        draw=rng.random(); size=1 if draw<.70 else (2 if draw<.90 else (5 if draw<.985 else min(50,n-cursor))); size=min(size,n-cursor); groups.append(list(range(cursor,cursor+size))); cursor+=size
    split=strict_split(groups,0); _,peak=tracemalloc.get_traced_memory(); elapsed=time.perf_counter()-started; balance=max(abs(len(split[k])/n-t) for k,t in {"train":.7,"val":.15,"test":.15}.items())
    report={"synthetic_only":True,"n_records":n,"elapsed_seconds":elapsed,"peak_memory_mb":peak/1024/1024,"minhash_lsh":{**bucket_diagnostics,"candidate_recall_on_250_injected_pairs":recall,"recall_sample_diagnostics":recall_diag},"leakage_groups":{"n_groups":len(groups),"largest_group":max(map(len,groups)),"split_sizes":{k:len(v) for k,v in split.items()},"max_fraction_error":balance},"go_no_go":{"split_balancing":"go" if balance<.001 else "no-go","disk_backed_minhash_lsh":"go" if recall>=.95 and bucket_diagnostics["skipped_buckets"]==0 and recall_diag["max_candidates_per_record"]<10000 else "no-go"}}
    output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=="__main__":main()
