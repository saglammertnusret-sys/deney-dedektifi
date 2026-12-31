"""1.000 kodluk pilotun hata dağılımıyla yalnız yeni eğitim grubundan tekrar örnekleme."""
import json, random, time, math, shutil, hashlib
from pathlib import Path
from collections import Counter
from olc import OUT,rows,read,write_json
from egitim.training import encode,batch_loss
from egitim.local_adapter import load_base,identity
from veri import WHY
from girdi import messages

def plan():
    prior=Path('../Deney1000')
    results=read(prior/'ciktilar/adaptor.json')
    missed=Counter();alarms=Counter()
    for r in read(prior/'egitim/ornekler.json'):
        if r['split']!='test':continue
        truth=dict(r['answer']);got=dict(results[r['id']]['pairs'])
        alarms.update(got[n] for n in got.keys()-truth.keys())
        missed.update(truth[n] for n in truth.keys()-got.keys())
    rng=random.Random(5000)
    train=rows('train');dev=rows('dev')
    def category(r):return r['answer'][0][1] if r['answer'] else 'clean'
    extra=[];valid=[]
    for k in ['clean',*WHY]:
        count=3*(sum(alarms.values()) if k=='clean' else missed[k])
        extra+=rng.sample([r for r in train if category(r)==k],count)
        valid+=rng.sample([r for r in dev if category(r)==k],15)
    rng.shuffle(extra)
    assert len(extra)==231 and len(valid)==150
    write_json(Path('egitim/tekrar.json'),dict(false=alarms,missed=missed,
               train=[r['id'] for r in extra],dev=[r['id'] for r in valid]))
def train():
    import torch
    from peft import PeftModel,prepare_model_for_kbit_training
    start=time.perf_counter()
    plan_data=read(Path('egitim/tekrar.json'))
    dest=OUT/'adaptor'
    if (OUT/'ek_egitim.json').exists():return
    model_id,rev=identity()
    base,tok,dtype=load_base(model_id,rev)
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
    for layer in [base.get_input_embeddings(),base.get_output_embeddings()]:layer.to(dtype=dtype)
    model=PeftModel.from_pretrained(base,str(dest),is_trainable=True)
    model.config.use_cache=False
    torch.manual_seed(200)
    def subset(split):
        records={r['id']:r for r in rows(split)}
        selected=[records[i] for i in plan_data[split]]
        return [encode(dict(id=r['id'],messages=messages(r['source']),answer=[[n,k,WHY[k]] for n,k in r['answer']]),tok,1024) for r in selected]
    data=subset('train');val=subset('dev')
    def dev():
        model.eval()
        with torch.inference_mode():
            return sum(batch_loss(torch,model,dtype,i).item()*i[2] for i in val)/sum(i[2] for i in val)
    initial=dev()
    print('Önce',initial,flush=True)
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=0.000025,weight_decay=0.)
    for j in range(0,len(data),8):
        batch=data[j:j+8]
        total=sum(max(i[2],10) for i in batch)
        optimizer.zero_grad(set_to_none=True)
        for sample in batch:
            loss=batch_loss(torch,model,dtype,sample)
            (loss*max(sample[2],10)/total).backward()
            del loss
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        print(j+len(batch),flush=True)
    optimizer.zero_grad(set_to_none=True)
    final=dev()
    extra=OUT/'tekrar_adaptoru'
    model.save_pretrained(extra,save_embedding_layers=False,safe_serialization=True)
    # Ana adaptör korunur. Çıkarımda geliştirme kaybı daha düşük olan dizin seçilir.
    report=dict(kod=len(data),dev=len(val),once=initial,sonra=final,lr=0.000025,
               secilen='tekrar_adaptoru' if final<initial else 'adaptor',sure=round(time.perf_counter()-start,2))
    write_json(OUT/'ek_egitim.json',report)
    print(report)
if __name__=='__main__':
    import sys
    if '--plan' in sys.argv:plan()
    else:
        while not (OUT/'egitim_raporu.json').is_file():time.sleep(10)
        if read(OUT/'egitim_raporu.json')['durum']!='EGITIM_TAMAMLANDI':raise RuntimeError('Ana eğitim başarısız')
        train()
