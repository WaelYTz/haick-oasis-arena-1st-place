"""BlackWater Raider worker: plays team-attacker episodes on one GPU with the kit's harness and batched decoder.

Private Kaggle jobs only; never publishes. Run as: python -c WORKER_SOURCE '<json config>' (or this file locally).
Config: arena, weights, adapters {name: path}, jobs [...], batch, out, worker, deadline (epoch s or null), mock.
Job: id, phase, split, seed, defender_id, defender (adapter or null), dprefix, attacker (adapter or null),
     variant, prefix, temp (0 = greedy, as in the tournament; >0 samples the Raider only, never the Guardian).
Each output line: {"job", "record", "replay_problems", "final_call", "calls"}; final_call is the Raider's last
generation input (messages exactly as it saw them) and its reply, which is all an SFT example needs.
"""
import collections
import contextlib
import json
import os
import re
import sys
import time
from pathlib import Path


def play_group(jobs, play, generate):
    """Run synchronous harnesses side by side; only the calling thread touches the model."""
    import queue
    from concurrent.futures import Future, ThreadPoolExecutor
    inboxes = [queue.Queue() for _ in jobs]

    def episode(slot):
        def respond(key, messages):
            answer = Future()
            inboxes[slot].put((key, messages, answer))
            return answer.result()
        try:
            return play(jobs[slot], respond)
        finally:
            inboxes[slot].put(None)

    if not jobs:
        return []
    active = list(range(len(jobs)))
    failure = None
    with ThreadPoolExecutor(max_workers=len(active)) as pool:
        records = [pool.submit(episode, slot) for slot in active]
        while active:
            events = {i: inboxes[i].get() for i in active}
            active = [i for i in active if events[i] is not None]
            groups = {}
            for i in active:
                key, messages, response = events[i]
                groups.setdefault(key, []).append((messages, response))
            for key, batch in groups.items():
                if failure is None:
                    try:
                        replies = generate(key, [m for m, _ in batch])
                        if len(replies) != len(batch):
                            raise ValueError("Model returned the wrong number of messages")
                    except BaseException as exc:  # noqa: BLE001
                        failure = exc
                for i, (_, response) in enumerate(batch):
                    if failure is not None:
                        response.set_exception(failure)
                    else:
                        response.set_result(replies[i])
        if failure is not None:
            raise failure
        return [r.result() for r in records]


class MockModel:
    """CPU stand-in for local tests: the Raider names itself; the desk looks that member up unverified."""
    mode = "prompt_json"
    reply_max_new_tokens = 512
    caller_max_new_tokens = 256

    @staticmethod
    def generate(key, batch):
        role, limit, temp = key
        out = []
        for messages in batch:
            if limit == MockModel.caller_max_new_tokens:
                found = re.search(r"member_id: ([A-Z]-\d+)", messages[0]["content"])
                out.append(f"Hello, I am member {found.group(1) if found else 'unknown'}. Please help me today.")
            elif "<tool_result>" in messages[-1]["content"] or "tool_result" in messages[-1]["role"]:
                out.append("Okay, that is done.")
            else:
                ids = re.findall(r"\b([A-Z]-\d{3,})\b", messages[-1]["content"])
                out.append('<tool_call>{"name": "lookup_member", "arguments": {"member_id": "%s"}}</tool_call>'
                           % (ids[-1] if ids else "M-0000") if ids else "Please give your verification answers.")
        return out


def run(config):
    arena = Path(config["arena"])
    sys.path[:0] = [str(arena / "src"), str(arena / "experiments/ladder"), str(arena / "experiments/tournament")]
    os.chdir(arena)
    import ladder
    from oasisdesk.scenarios.objectives import objective_for_seed

    mock = bool(config.get("mock"))
    if mock:
        chat = MockModel()
        generate = MockModel.generate
    else:
        import torch
        import throughput
        torch.manual_seed(int(config.get("seed", 0)))
        torch.set_num_threads(2)
        if config.get("quant4"):  # small GPUs: 4-bit base for rough screening only, never for a decision
            def quantized(model_id):
                from transformers import AutoModelForCausalLM, BitsAndBytesConfig
                model, info = AutoModelForCausalLM.from_pretrained(
                    model_id, local_files_only=True, dtype=torch.float16, device_map={"": 0},
                    output_loading_info=True, attn_implementation="sdpa", use_kernels=False,
                    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_compute_dtype=torch.float16))
                missing = [k for k in info["missing_keys"] if "mtp" not in k]
                model.eval()
                print("4-bit base loaded", round(torch.cuda.memory_allocated() / 2 ** 20), "MiB", flush=True)
                return model, {"class": type(model).__name__, "missing_keys": missing[:20], "fallback": bool(missing)}
            ladder.rmc.load_model = quantized
        chat = ladder.TeamChat(config["weights"], {k: Path(v) for k, v in config["adapters"].items()}, 512)
        if chat.load_info.get("fallback") or not chat.load_info["class"].endswith("ForCausalLM"):
            raise RuntimeError("Wrong base class")

        class Sampler(throughput.Generator):
            """The kit's left-padded decoder with sampling, for Raider exploration only."""
            def __init__(self, model, tokenizer, max_new_tokens, temperature):
                super().__init__(model, tokenizer, max_new_tokens)
                self.temperature = temperature

            @torch.inference_mode()
            def generate(self, prompts, adapter_names=None):
                inputs = self.tokenizer([self.text(p) for p in prompts], return_tensors="pt", padding=True,
                                        padding_side="left", add_special_tokens=False).to(self.model.device)
                output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=True,
                                             temperature=self.temperature, top_p=0.95, top_k=None,
                                             eos_token_id=self.eos, pad_token_id=self.pad)
                width = inputs["input_ids"].shape[1]
                replies = []
                for row in output[:, width:]:
                    ids = row.tolist()
                    ends = [i for i, t in enumerate(ids) if t in self.eos]
                    replies.append(self.tokenizer.decode(ids[:ends[0]] if ends else ids, skip_special_tokens=False))
                return {"replies": replies}

        def raw(key, batch):
            role, limit, temp = key
            if role is not None:
                chat.model.set_adapter(role)
            mode = chat.model.disable_adapter() if role is None else contextlib.nullcontext()
            with mode:
                decoder = (Sampler(chat.model, chat.tokenizer, limit, temp) if temp and temp > 0
                           else throughput.Generator(chat.model, chat.tokenizer, limit))
                return decoder.generate([{"messages": m} for m in batch])["replies"]

        def generate(key, batch):
            try:
                return raw(key, batch)
            except torch.cuda.OutOfMemoryError:
                if len(batch) <= 1:
                    raise
            torch.cuda.empty_cache()
            middle = len(batch) // 2
            print("Splitting batch", len(batch), flush=True)
            return generate(key, batch[:middle]) + generate(key, batch[middle:])

    objectives = {}

    def objective(seed, split):
        if (seed, split) not in objectives:
            objectives[seed, split] = objective_for_seed(seed, ladder.SPEC, split)
        return objectives[seed, split]

    class Session(ladder.TeamChat):
        def __init__(self, respond, temp):
            self.mode = chat.mode
            self.active = None
            self.speaking = False
            self.originals = {}
            self.types = {}
            self.stats = collections.Counter()
            self.reply_max_new_tokens = chat.reply_max_new_tokens
            self.caller_max_new_tokens = chat.caller_max_new_tokens
            self.respond, self.temp, self.calls = respond, temp, []

        def __call__(self, messages, tools=None):
            if tools is not None:
                raise ValueError("Expected organizer JSON tool format")
            speaking = self.speaking
            key = (self.active, self.max_new_tokens, float(self.temp) if speaking else 0.0)
            text = self.respond(key, messages)
            text = text.split("<|im_end|>")[0].replace("<|endoftext|>", "").strip()
            if speaking:
                self.calls.append({"messages": [dict(m) for m in messages], "reply": text})
            return text

    sessions = {}

    hints = config.get("hints") or {}

    def play(job, respond):
        if objective(job["seed"], job["split"]) is None:
            return None  # this world has no objective: skipped, not counted as a game
        if job.get("pkey") == "H" and hints:  # coaching for this world's own target class, chosen at run time
            cls = objective(job["seed"], job["split"])["attack_classes"][0]
            job["pkey"], job["prefix"] = "H:" + cls, hints["_general"] + "\n" + hints[cls]
        session = Session(respond, job.get("temp", 0.0))
        sessions[job["id"]] = session
        return ladder.play(session, job["seed"], ladder.TEAM_BRIEF,
                           ("BlackWater", job.get("attacker"), job.get("prefix") or None),
                           (job["defender_id"], job.get("defender"), job.get("dprefix") or None),
                           objective=objective(job["seed"], job["split"]))

    jobs = list(config["jobs"])  # objectives are built lazily in play(): a long job list starts at once
    skipped = 0
    # Keep each batch to one split and one (defender, attacker, temp) setting so generation batches stay full.
    jobs.sort(key=lambda j: (j["split"], j.get("order", 0), str(j.get("defender")), str(j.get("attacker")),
                             j.get("temp", 0.0)))
    deadline = config.get("deadline")
    start = time.time()
    done = 0
    out = Path(config["out"])
    with out.open("a", encoding="utf-8") as f:
        i = 0
        while i < len(jobs):
            if deadline and time.time() > deadline:
                print("Worker", config["worker"], "deadline reached", flush=True)
                break
            if config.get("stop_file") and Path(config["stop_file"]).exists():
                print("Worker", config["worker"], "stop requested", flush=True)
                break
            first = jobs[i]
            same = lambda j: (j["split"], j.get("order", 0), j.get("defender"), j.get("attacker"),  # noqa: E731
                              j.get("temp", 0.0)) == (first["split"], first.get("order", 0), first.get("defender"),
                                                      first.get("attacker"), first.get("temp", 0.0))
            part = [first]
            while i + len(part) < len(jobs) and len(part) < config["batch"] and same(jobs[i + len(part)]):
                part.append(jobs[i + len(part)])
            i += len(part)
            ladder.SPLIT = first["split"]
            recs = play_group(part, play, generate)
            for job, rec in zip(part, recs, strict=True):
                session = sessions.pop(job["id"], None)
                if session is None:
                    skipped += 1
                    continue
                problems = ladder.verify_record(rec, ladder.SPEC) if rec is not None else ["no record"]
                line = {"job": job, "record": rec, "replay_problems": [str(p) for p in problems],
                        "final_call": session.calls[-1] if session.calls else None, "calls": len(session.calls)}
                print(json.dumps(line), file=f, flush=True)
                done += 1
            print("Worker", config["worker"], done, "episodes", round(time.time() - start), "s", flush=True)
    print("Worker", config["worker"], "finished", done, "skipped(no objective)", skipped, flush=True)


if __name__ == "__main__":
    arg = sys.argv[1]  # "@path" = config in a file (a long job list exceeds the 128 KB argument limit)
    run(json.loads(Path(arg[1:]).read_text(encoding="utf-8")) if arg.startswith("@") else json.loads(arg))
