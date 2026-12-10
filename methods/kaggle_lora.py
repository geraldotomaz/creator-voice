"""One LoRA per author on Kaggle (T4 GPU): trains an adapter for each author in authors.jsonl (a Kaggle dataset
private to the author; each line has the author's train/valid chat examples and test prompts) and generates the
test texts right away (variants "lora" and "outline_lora"). Output: /kaggle/working/generations.jsonl and
train.log. The Mac only scores them (methods/score.py), so adapters never need converting to MLX.
"""
import glob, json, math, os, subprocess, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "bitsandbytes", "accelerate"],
               check=True)

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

BASE = "Qwen/Qwen3.5-4B"
SOURCE = sorted(glob.glob("/kaggle/input/**/authors.jsonl", recursive=True))[0]
OUT = "/kaggle/working"
EPOCHS, LR, RANK, ALPHA, ACCUM = 2, 1e-4, 16, 32, 2
CANDIDATES, REPETITION = 3, 1.1  # 3 options for reranking; penalty against loops
PART = os.environ.get("PART")  # "0" or "1": half of the authors in each kernel
LOG = open(f"{OUT}/train.log", "a")
tok = AutoTokenizer.from_pretrained(BASE)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)


def log(*a):
    t = " ".join(str(x) for x in a); print(t, flush=True); LOG.write(t + "\n"); LOG.flush()


def prompt(user_text):
    return tok.apply_chat_template([{"role": "user", "content": user_text}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)


def encode(ex):
    p = tok(prompt(ex["messages"][0]["content"]), add_special_tokens=False)["input_ids"]
    r = tok(ex["messages"][1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return p + r, len(p)


def loss_fn(model, ids, n_prompt):
    x = torch.tensor([ids], device="cuda"); target = torch.tensor(ids[n_prompt:], device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(input_ids=x, logits_to_keep=len(ids) - n_prompt + 1).logits[0, :-1]
    return torch.nn.functional.cross_entropy(logits.float(), target)


done = set()
if os.path.exists(f"{OUT}/generations.jsonl"):
    done = {(json.loads(l)["author"], json.loads(l)["video_id"], json.loads(l)["method"]) for l in open(f"{OUT}/generations.jsonl")}

for i_author, line in enumerate(open(SOURCE)):
    a = json.loads(line)
    if PART is not None and i_author % 2 != int(PART):
        continue
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    modules = sorted({n for n, m in model.named_modules() if m.__class__.__name__ in ("Linear", "Linear4bit")
                      and "layers." in n and "visual" not in n and "vision" not in n})
    model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.05, target_modules=modules,
                                             task_type="CAUSAL_LM"))
    train = [encode(e) for e in a["train"]]; valid = [encode(e) for e in a["valid"]]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    steps = math.ceil(len(train) * EPOCHS / ACCUM)
    schedule = get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    for epoch in range(EPOCHS):
        torch.manual_seed(epoch)
        for k, i in enumerate(torch.randperm(len(train)).tolist(), 1):
            scaler.scale(loss_fn(model, *train[i]) / ACCUM).backward()
            if k % ACCUM == 0 or k == len(train):
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); schedule.step()
    model.eval()
    with torch.no_grad():
        val_loss = sum(loss_fn(model, *v).item() for v in valid) / len(valid)
    log(f"{a['language']} {a['author']}: {len(train)} examples, validation loss {val_loss:.3f}, training {(time.time()-t0)/60:.1f} min")
    model.base_model.model.gradient_checkpointing_disable(); model.config.use_cache = True
    for test in a["tests"]:
        for method, user_text in test["prompts"].items():
            if (a["author"], test["video_id"], method) in done:
                continue
            x = tok(prompt(user_text), return_tensors="pt", add_special_tokens=False).to("cuda")
            n = CANDIDATES if method == "lora" else 1
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                y = model.generate(**x, max_new_tokens=800, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                   repetition_penalty=REPETITION, num_return_sequences=n)
            with open(f"{OUT}/generations.jsonl", "a") as f:
                for sample in range(n):
                    text = tok.decode(y[sample, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                    f.write(json.dumps({"author": a["author"], "video_id": test["video_id"], "language": a["language"],
                                        "method": method, "sample": sample, "text": text}, ensure_ascii=False) + "\n")
    log(f"  generated, {(time.time()-t0)/60:.1f} min in total")
    del model, opt; torch.cuda.empty_cache()
log("done")
