"""Deterministic disk-backed MinHash/LSH candidate index for definition deduplication."""
from __future__ import annotations

import hashlib
import math
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path

PRIME = 18_446_744_073_709_551_557


def definition_shingles(tokens) -> frozenset[str]:
    values={f"u:{token}" for token in tokens}
    values.update(f"b:{a}\0{b}" for a,b in zip(tokens,tokens[1:]))
    return frozenset(values)


def _hash64(text: str, person: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(),digest_size=8,person=person).digest(),"big")


def minhash_signature(shingles, num_perm=32) -> tuple[int,...]:
    if not shingles:return (0,)*num_perm
    signature=[PRIME]*num_perm
    for shingle in shingles:
        first=_hash64(shingle,b"cll-mh-a"); step=_hash64(shingle,b"cll-mh-b")|1
        value=first
        for i in range(num_perm):
            value=(value+step)%PRIME
            if value<signature[i]:signature[i]=value
    return tuple(signature)


def band_keys(signature, rows_per_band=4):
    if len(signature)%rows_per_band:raise ValueError("signature length must divide rows_per_band")
    output=[]
    for band,start in enumerate(range(0,len(signature),rows_per_band)):
        raw=",".join(map(str,signature[start:start+rows_per_band]))
        output.append(f"{band}:{hashlib.blake2b(raw.encode(),digest_size=12).hexdigest()}")
    return tuple(output)


def jaccard(left,right):
    union=len(left|right)
    return len(left&right)/union if union else 0.0


class DiskBackedMinHashLSH:
    def __init__(self,path: str|Path,num_perm=32,rows_per_band=4):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True); self.num_perm=num_perm; self.rows_per_band=rows_per_band
        self.connection=sqlite3.connect(self.path); self.connection.execute("PRAGMA journal_mode=WAL"); self.connection.execute("PRAGMA synchronous=OFF"); self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute("CREATE TABLE IF NOT EXISTS buckets (band_key TEXT NOT NULL, cardinality INTEGER NOT NULL, record_id INTEGER NOT NULL)")
        self.connection.execute("CREATE INDEX IF NOT EXISTS idx_buckets_key_card ON buckets(band_key,cardinality)")
        self.max_bucket_size=0; self.oversized_bucket_count=0; self.skipped_buckets=0

    def candidates(self,keys,cardinality,threshold):
        minimum=math.ceil(cardinality*threshold); maximum=math.floor(cardinality/threshold)
        marks=",".join("?" for _ in keys); query=f"SELECT DISTINCT record_id FROM buckets WHERE band_key IN ({marks}) AND cardinality BETWEEN ? AND ?"
        return [row[0] for row in self.connection.execute(query,(*keys,minimum,maximum))]

    def insert_many(self,rows):
        self.connection.executemany("INSERT INTO buckets VALUES (?,?,?)",rows); self.connection.commit()

    def diagnostics(self):
        sizes=[row[0] for row in self.connection.execute("SELECT COUNT(*) FROM buckets GROUP BY band_key")]; ordered=sorted(sizes)
        page_count=self.connection.execute("PRAGMA page_count").fetchone()[0]; page_size=self.connection.execute("PRAGMA page_size").fetchone()[0]
        return {"n_buckets":len(sizes),"max_bucket_size":max(sizes,default=0),"p99_bucket_size":ordered[int(.99*(len(ordered)-1))] if ordered else 0,"oversized_bucket_count":sum(x>200 for x in sizes),"records_in_oversized_buckets_with_band_multiplicity":sum(x for x in sizes if x>200),"skipped_buckets":self.skipped_buckets,"database_bytes":page_count*page_size}

    def close(self):self.connection.close()


def disk_backed_near_duplicate_pairs(records,threshold=.85,database_path=None):
    temporary=None
    if database_path is None:
        temporary=tempfile.TemporaryDirectory(prefix="closedlexicon-lsh-"); database_path=Path(temporary.name)/"index.sqlite"
    index=DiskBackedMinHashLSH(database_path); sets=[]; pairs=[]; pending=[]; local=defaultdict(list); candidate_total=0; max_candidates=0
    try:
        for record_id,record in enumerate(records):
            shingles=definition_shingles(record.tokens); signature=minhash_signature(shingles,index.num_perm); keys=band_keys(signature,index.rows_per_band); candidates=set(index.candidates(keys,len(shingles),threshold))
            min_size=math.ceil(len(shingles)*threshold); max_size=math.floor(len(shingles)/threshold)
            for key in keys:
                candidates.update(other for other,size in local[key] if min_size<=size<=max_size)
            candidate_total+=len(candidates); max_candidates=max(max_candidates,len(candidates))
            for other in candidates:
                if jaccard(shingles,sets[other])>=threshold:pairs.append((other,record_id))
            sets.append(shingles)
            for key in keys:pending.append((key,len(shingles),record_id)); local[key].append((record_id,len(shingles)))
            if len(pending)>=8000:index.insert_many(pending); pending=[]; local.clear()
        if pending:index.insert_many(pending)
        diagnostics=index.diagnostics(); diagnostics["mean_candidates_per_record"]=candidate_total/max(len(records),1); diagnostics["max_candidates_per_record"]=max_candidates
        return sorted(set(pairs)),diagnostics
    finally:
        index.close()
        if temporary is not None:temporary.cleanup()
