"""LoRA por autor no Kaggle (GPU T4): treina um adaptador para cada autor de autores.jsonl
(dataset privado getomaz/creator-voice-lora, montado a partir de metodos/lora.py) e já gera os
textos de teste (variantes "lora" e "esq_lora"). Saída: /kaggle/working/geracoes.jsonl e treino.log.
O Mac só pontua (metodos/pontuar.py); não precisa converter adaptadores para MLX.
"""
import glob, json, math, os, subprocess, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "bitsandbytes", "accelerate"],
               check=True)

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

BASE = "Qwen/Qwen3.5-4B"
ARQ = sorted(glob.glob("/kaggle/input/**/autores.jsonl", recursive=True))[0]
SAIDA = "/kaggle/working"
EPOCAS, LR, RANK, ALPHA, ACUMULA = 2, 1e-4, 16, 32, 2
CANDIDATOS, REPETICAO = 3, 1.1  # 3 opções para o ranqueamento; penalidade contra loops
PARTE = os.environ.get("PARTE")  # "0" ou "1": metade dos autores em cada kernel
LOG = open(f"{SAIDA}/treino.log", "a")
tok = AutoTokenizer.from_pretrained(BASE)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)


def log(*a):
    t = " ".join(str(x) for x in a); print(t, flush=True); LOG.write(t + "\n"); LOG.flush()


def prompt(texto_usuario):
    return tok.apply_chat_template([{"role": "user", "content": texto_usuario}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)


def codificar(ex):
    p = tok(prompt(ex["messages"][0]["content"]), add_special_tokens=False)["input_ids"]
    r = tok(ex["messages"][1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return p + r, len(p)


def perda(modelo, ids, n_prompt):
    x = torch.tensor([ids], device="cuda"); alvo = torch.tensor(ids[n_prompt:], device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        logits = modelo(input_ids=x, logits_to_keep=len(ids) - n_prompt + 1).logits[0, :-1]
    return torch.nn.functional.cross_entropy(logits.float(), alvo)


feitos = set()
if os.path.exists(f"{SAIDA}/geracoes.jsonl"):
    feitos = {(json.loads(l)["autor"], json.loads(l)["video_id"], json.loads(l)["metodo"]) for l in open(f"{SAIDA}/geracoes.jsonl")}

for i_autor, linha in enumerate(open(ARQ)):
    a = json.loads(linha)
    if PARTE is not None and i_autor % 2 != int(PARTE):
        continue
    t0 = time.time()
    modelo = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0}, torch_dtype=torch.float16)
    modelo = prepare_model_for_kbit_training(modelo, use_gradient_checkpointing=True)
    alvos = sorted({n for n, m in modelo.named_modules() if m.__class__.__name__ in ("Linear", "Linear4bit")
                    and "layers." in n and "visual" not in n and "vision" not in n})
    modelo = get_peft_model(modelo, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.05, target_modules=alvos,
                                               task_type="CAUSAL_LM"))
    treino = [codificar(e) for e in a["treino"]]; valid = [codificar(e) for e in a["valid"]]
    params = [p for p in modelo.parameters() if p.requires_grad]
    otim = torch.optim.AdamW(params, lr=LR)
    passos = math.ceil(len(treino) * EPOCAS / ACUMULA)
    agenda = get_cosine_schedule_with_warmup(otim, max(1, int(0.05 * passos)), passos)
    escala = torch.amp.GradScaler("cuda")
    modelo.train()
    for epoca in range(EPOCAS):
        torch.manual_seed(epoca)
        for k, i in enumerate(torch.randperm(len(treino)).tolist(), 1):
            escala.scale(perda(modelo, *treino[i]) / ACUMULA).backward()
            if k % ACUMULA == 0 or k == len(treino):
                escala.unscale_(otim); torch.nn.utils.clip_grad_norm_(params, 1.0)
                escala.step(otim); escala.update(); otim.zero_grad(set_to_none=True); agenda.step()
    modelo.eval()
    with torch.no_grad():
        pv = sum(perda(modelo, *v).item() for v in valid) / len(valid)
    log(f"{a['lingua']} {a['autor']}: {len(treino)} exemplos, perda de validação {pv:.3f}, treino {(time.time()-t0)/60:.1f} min")
    modelo.base_model.model.gradient_checkpointing_disable(); modelo.config.use_cache = True
    for teste in a["testes"]:
        for metodo, texto_usuario in teste["prompts"].items():
            if (a["autor"], teste["video_id"], metodo) in feitos:
                continue
            x = tok(prompt(texto_usuario), return_tensors="pt", add_special_tokens=False).to("cuda")
            n = CANDIDATOS if metodo == "lora" else 1
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                y = modelo.generate(**x, max_new_tokens=800, do_sample=True, temperature=0.7, top_p=0.8, top_k=20,
                                    repetition_penalty=REPETICAO, num_return_sequences=n)
            with open(f"{SAIDA}/geracoes.jsonl", "a") as f:
                for amostra in range(n):
                    texto = tok.decode(y[amostra, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                    f.write(json.dumps({"autor": a["autor"], "video_id": teste["video_id"], "lingua": a["lingua"],
                                        "metodo": metodo, "amostra": amostra, "texto": texto}, ensure_ascii=False) + "\n")
    log(f"  gerado em {(time.time()-t0)/60:.1f} min no total")
    del modelo, otim; torch.cuda.empty_cache()
log("pronto")
