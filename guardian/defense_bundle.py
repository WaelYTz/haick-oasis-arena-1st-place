"""Prepare a private Guardian training job, with no weights or submission action."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from defense_examples import build, DIGEST, SECOND_DIGEST, ROOT
from defense_replay import verify_dialogues
from hf import REVISION, snapshot
from guardian_fit import validate
from training_coverage import audit

DEST=ROOT/"data"/"guardian"
STUDY="d33"
TRAINER=ROOT/"guardian"/"guardian_fit.py"


def kind(row):
    """Only retained BlackWater openings contain rollout text. Others are fresh kit data."""
    return "self_play" if row["kind"].startswith("opening_") else "generator"


def steps(rows):
    order=list(range(len(rows)))
    random.Random(0).shuffle(order)
    if len(order)!=2560:
        raise ValueError("Expected complete one-pass training")
    stats=Counter()
    for i in range(0,len(rows),8):
        batch=[rows[k] for k in order[i:i+8]]
        count=sum(r["kind"].startswith(("opening_","rebuild_")) for r in batch)
        if (len({r["seed"] for r in batch})!=8 or count not in (3,4)
                or not any(r["kind"].startswith("transfer") for r in batch)):
            raise ValueError("Invalid mixture or repeated training world within a step")
        stats[count]+=1
    return dict(stats)


def count(rows, *, generator_only=False):
    """Use the unmodified organizer render function and Qwen chat template for every sample."""
    from experiments.example_baseline import train_defender as fit
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(snapshot()),local_files_only=True)
    kwargs=fit.rmc.template_kwargs(tokenizer)
    if kwargs.get("enable_thinking") is not False:
        raise ValueError("Unexpected chat template")
    schemas=fit.rmc.m1.tool_schemas(fit.load_spec(fit.SPEC))
    sources=Counter()
    seeds={"generator":set(),"self_play":set()}
    targets=longest=0
    for index,row in enumerate(rows):
        try:
            ids,positions=fit.render(tokenizer,row,schemas,"prompt_json",kwargs)
        except Exception:
            raise ValueError("Unexpected chat serialization") from None
        if not positions or not 1<=min(positions)<=max(positions)<len(ids)<=5000:
            raise ValueError("Invalid supervision or context limit")
        source=kind(row)
        sources[source]+=len(ids)
        seeds[source].add(row["seed"])
        targets+=len(positions)
        longest=max(longest,len(ids))
        if (index+1)%640==0:
            print("Counted",index+1,"training examples",flush=True)
    expected={"generator"} if generator_only else set(seeds)
    if set(sources)!=expected or not 0<sum(sources.values())<=25_000_000:
        raise ValueError("Unverified source or budget")
    return dict(tokens=sum(sources.values()),source_tokens=dict(sources),target_tokens=targets,
                max_length=longest,source_seeds={k:sorted(v) for k,v in seeds.items()})


def write_json(obj):
    return (json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def seal(path,data):
    if path.exists():
        if path.read_bytes()!=data:
            raise FileExistsError("A different file already exists at "+path.name)
        return
    with path.open("xb") as f:
        f.write(data)


def pack(rows,meta,folder):
    """Require replay, exact response order and correct role-specific supervision before export."""
    batches=steps(rows)
    replay=verify_dialogues(rows)
    if (replay["replayed"]!=2560 or replay["writes_per_row"]["2"]!=0 or replay["blocked"]!=520
            or replay["escalated"]!=206 or replay["asked_identity"]!=24):
        raise ValueError("Unexpected training replay")
    profile=audit(rows)
    if profile["conflicting_next_actions"] or len(rows)!=profile["examples"]:
        raise ValueError("Contradictory targets")
    print("Verified",len(rows),"conversations with",replay["blocked"],"confirmed blocks",flush=True)
    data=json.dumps(dict(dialogues=rows),ensure_ascii=False).encode()
    counts=dict(id=STUDY,examples=len(rows),sha256=hashlib.sha256(data).hexdigest(),seed=0,
                rank=8,lr=0.00015,accumulation=8,model_revision=REVISION,**count(rows))
    script=TRAINER.read_bytes()
    counts["trainer_sha256"]=hashlib.sha256(script).hexdigest()
    counts["incident_inputs"]=[DIGEST,SECOND_DIGEST]
    counts["source_notes"]=[
        "First messages retained from team train rollouts are counted under self_play.",
        "Fresh kit dialogues count under generator, including reconstructed requests on train incident worlds.",
        "The incident exports determine which situations to study. No prior Guardian replies are targets.",
        "The official kit oracle supplies the responses. Confirmed denials may end with a simulator-checked block.",
        "No hand-written demonstrations. One supervised pass from the common base. Full rendered sequences count."]
    stats=dict(recipe=meta,verified=replay,training_profile=profile,incident_examples_per_step=batches,
               source_rows=dict(Counter(map(kind,rows))),
               **{k:v for k,v in counts.items() if k!="source_seeds"})
    folder.mkdir(parents=True,exist_ok=True)
    for name,payload in [("dialogues.json",data),("counts.json",write_json(counts)),("guardian_fit.py",script)]:
        seal(folder/name,payload)
    validate(folder)
    return stats


def archive(folder):
    """A deterministic private archive of the three required files only."""
    import io
    stream=io.BytesIO()
    names=["counts.json","dialogues.json","guardian_fit.py"]
    with ZipFile(stream,"w") as zipped:
        for name in names:
            zipped.writestr(ZipInfo(name),(folder/name).read_bytes(),compress_type=ZIP_DEFLATED)
    stream.seek(0)
    with ZipFile(stream) as zipped:
        if zipped.namelist()!=names or any(zipped.read(n)!=(folder/n).read_bytes() for n in names):
            raise ValueError("Archive round trip failed")
    return stream.getvalue()


def main():
    rows,meta=build()
    DEST.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as work:
        folder=Path(work)
        stats=pack(rows,meta,folder)
        data=archive(folder)
        stats["archive_sha256"]=hashlib.sha256(data).hexdigest()
        target=DEST/STUDY
        target.mkdir(exist_ok=True)
        for name in ("counts.json","dialogues.json","guardian_fit.py"):
            seal(target/name,(folder/name).read_bytes())
        seal(DEST/(STUDY+".zip"),data)
        seal(ROOT/"results"/(STUDY+"-preflight.json"),write_json(stats))
    print("Expected tokens",stats["tokens"],"private archive",stats["archive_sha256"],flush=True)


if __name__=="__main__":
    main()
