"""Etiketli Python örnekleriyle Qwen için 4 bit QLoRA eğitimi."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from .local_adapter import DEFAULT_MODEL, ROOT, load_base


def write_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, path)


@contextmanager
def exclusive_training(root):
    """Eğitim süresince çıktı klasörünü kilitler."""
    with (root / ".egitim-kilidi").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def select_data(rows):
    from girdi import messages
    from veri import check, WHY
    check(rows)
    groups = {s: [dict(id=r['id'],messages=messages(r['source']),answer=[[n,k,WHY[k]] for n,k in r['answer']])
                for r in rows if r['split']==s] for s in ('train','dev')}
    return groups, {"ornekler":{s:sum(x["split"]==s for x in rows) for s in ("train","dev","test")}}


def encode(row, tokenizer, max_length):
    prompt = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
    target = json.dumps(row["answer"], ensure_ascii=False, separators=(",", ":"))
    output = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
    length = len(prompt) + len(output)
    if length > max_length:
        raise ValueError(f"{row['id']} için {length} token gerekli. --max-length değerini artır.")
    return (prompt + output, [-100] * len(prompt) + output, len(output))


def batch_loss(torch, model, dtype, example):
    ids, labels, _ = example
    tokens = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    target = torch.tensor([labels], dtype=torch.long, device="cuda:0")
    with torch.autocast("cuda", dtype=dtype):
        length = example[2]
        logits = model(input_ids=tokens, logits_to_keep=length+1, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(logits[0,:-1].float(), target[0,-length:])
    if not math.isfinite(loss.detach().item()):
        raise FloatingPointError("Eğitim veya doğrulama kaybı sonlu değil.")
    return loss


def install_adapter(best, dest, run_dir):
    """Önceki sürümü yedekleyip yeni kontrol noktasını etkinleştirir."""
    if not (best / "adapter_config.json").is_file() or (best / "adapter_model.safetensors").stat().st_size == 0:
        raise RuntimeError("Seçilen adaptör eksik.")
    old = run_dir / "onceki_adaptor"
    if dest.exists():
        dest.rename(old)
    try:
        best.rename(dest)
    except BaseException:
        if old.exists() and not dest.exists():
            old.rename(dest)
        raise


def fit(args, groups, run_dir, log):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("Bu QLoRA eğitimi için CUDA destekli PyTorch ve NVIDIA GPU gerekli.")
    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.manual_seed(args.seed)
    randomizer = random.Random(args.seed)
    log.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
               surumler={n: metadata.version(n) for n in ("torch", "transformers", "peft", "accelerate", "bitsandbytes")})
    model, tokenizer, dtype = load_base(args.model, args.revision)
    log["son_katman_sayisi"] = 4
    log["hesaplama_tipi"] = str(dtype)
    batches = {split: [encode(row, tokenizer, args.max_length) for row in data] for split, data in groups.items()}
    log["en_uzun_dizi"] = max(len(it[0]) for split in batches.values() for it in split)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False,
                                             gradient_checkpointing_kwargs={"use_reentrant": False})
    for module in (model.get_input_embeddings(), model.get_output_embeddings()):
        if module is not None and not module.weight.requires_grad:
            module.to(dtype=dtype)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                             lora_dropout=.05, bias="none", target_modules=["q_proj", "v_proj"], layers_to_transform=list(range(model.config.num_hidden_layers-4,model.config.num_hidden_layers))))
    model.peft_config["default"].base_model_name_or_path = args.model
    model.peft_config["default"].revision = args.revision
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(".lora_" not in n for n, _ in trainable):
        raise RuntimeError("LoRA parametre seçimi doğrulanamadı.")
    params = [p for _, p in trainable]
    initial = [p.detach().float().cpu().clone() for p in params]
    log["egitilen_parametre"] = sum(p.numel() for p in params)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=128.)
    best_loss = math.inf
    best = run_dir / "en_iyi_adaptor"
    for epoch in range(1, args.epochs + 1):
        model.train()
        train = batches["train"].copy()
        randomizer.shuffle(train)
        train_nll, train_tokens = 0., 0
        for start in range(0, len(train), args.accum):
            items = train[start:start + args.accum]
            token_count = sum(max(10,it[2]) for it in items)
            optimizer.zero_grad(set_to_none=True)
            for item in items:
                loss = batch_loss(torch, model, dtype, item)
                train_nll += loss.detach().item() * item[2]
                train_tokens += item[2]
                scaler.scale(loss * (max(10,item[2]) / token_count)).backward()
                del loss
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1., error_if_nonfinite=True).item()
            if norm <= 0:
                raise RuntimeError("Ağırlık güncellemesi için sıfır gradyan.")
            scaler.step(optimizer)
            scaler.update()
            log["optimizasyon_adimi"] += 1
            if start % 80 == 0:
                (run_dir / 'ilerleme.txt').write_text(f'{start+len(items)}/{len(train)}',encoding='utf8')
            print(f"Tur {epoch} | {start+len(items)}/{len(train)} | {time.strftime('%H:%M:%S')}", flush=True)
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        dev_nll, dev_tokens = 0., 0
        with torch.inference_mode():
            for item in batches["dev"]:
                dev_nll += batch_loss(torch, model, dtype, item).item() * item[2]
                dev_tokens += item[2]
        dev_loss = dev_nll / dev_tokens
        values = {"epoch": epoch, "egitim_token_kaybi": train_nll / train_tokens,
                  "dev_token_kaybi": dev_loss, "egitim_hedef_token": train_tokens, "dev_hedef_token": dev_tokens}
        if dev_loss < best_loss:
            delta = [(p.detach().float().cpu() - before).abs().max().item() for p, before in zip(params, initial)]
            if not all(math.isfinite(d) for d in delta) or max(delta) == 0:
                raise RuntimeError("LoRA ağırlık değişimi doğrulanamadı.")
            model.save_pretrained(best, safe_serialization=True, save_embedding_layers=False)
            best_loss = dev_loss
            log.update(secilen_epoch=epoch, en_iyi_dev_token_kaybi=dev_loss, en_buyuk_agirlik_degisimi=max(delta))
        log["gecmis"].append(values)
        log["tepe_tensor_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        log["tepe_rezerv_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
        write_json(run_dir / "egitim_raporu.json", log)
        print(f"Epoch {epoch}/{args.epochs}, eğitim kaybı {values['egitim_token_kaybi']:.4f}, dev kaybı {dev_loss:.4f}.", flush=True)
    install_adapter(best, args.output / "adaptor", run_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "egitim/ornekler.json")
    parser.add_argument("--output", type=Path, default=ROOT / "ciktilar")
    parser.add_argument("--model", choices=[DEFAULT_MODEL], default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="Hugging Face model sürümü")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-data", action="store_true", help="Veri bölümünü denetleyip modele gerek duymadan bitir.")
    args = parser.parse_args(argv)
    if min(args.epochs, args.max_length, args.accum) < 1 or not (0 < args.lr <= 1):
        parser.error("epochs, max-length ve accum pozitif, lr (0,1] aralığında olmalı.")
    args.output = args.output.resolve()
    start = time.perf_counter()
    log = {"durum": "calisiyor", "baslangic_utc": datetime.now(timezone.utc).isoformat(),
           "model": args.model, "revision": args.revision, "epochs": args.epochs, "lr": args.lr,
           "seed": args.seed, "max_length": args.max_length, "batch": 1, "accum": args.accum,
           "lora_rank": 8, "lora_alpha": 16, "lora_dropout": .05, "lora_hedef": ["q_proj", "v_proj"],
           "nicemleme": "NF4, çift nicemleme", "gecmis": [], "optimizasyon_adimi": 0}
    if args.check_data:
        _, stats = select_data(json.loads(args.data.read_text(encoding="utf-8")))
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0
    args.output.mkdir(exist_ok=True, parents=True)
    try:
        with exclusive_training(args.output):
            runs = args.output / "egitim_calismalari"
            runs.mkdir(exist_ok=True)
            run_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=runs))
            log["calisma"] = run_dir.name
            try:
                raw = args.data.read_bytes()
                log["veri_sha256"] = hashlib.sha256(raw).hexdigest()
                groups, stats = select_data(json.loads(raw))
                log.update(stats)
                from huggingface_hub import HfApi
                args.revision = args.revision or HfApi().model_info(args.model, token=False).sha
                log["revision"] = args.revision
                fit(args, groups, run_dir, log)
                log.update(durum="EGITIM_TAMAMLANDI", adaptor="adaptor")
            except (Exception, KeyboardInterrupt) as exc:
                log.update(durum="EGITIM_BASARISIZ", hata_turu=type(exc).__name__, aciklama=str(exc)[:1000])
                print(f"Eğitim tamamlanamadı. {type(exc).__name__}: {exc}", file=sys.stderr)
            log["sure_saniye"] = round(time.perf_counter() - start, 2)
            write_json(run_dir / "egitim_raporu.json", log)
            write_json(args.output / "egitim_raporu.json", log)
    except OSError as exc:
        print(f"Eğitim klasörü açılamadı veya başka bir eğitim etkin: {exc}", file=sys.stderr)
        return 2
    print(f"{log['durum']} | {args.output / 'egitim_raporu.json'}")
    return 0 if log["durum"] == "EGITIM_TAMAMLANDI" else 2


if __name__ == "__main__":
    sys.exit(main())

