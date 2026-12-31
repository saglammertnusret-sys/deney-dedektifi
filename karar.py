"""Akış bulgularını dil modelinin açıklama ve önerilerinden ayrı tutar."""
import ast,time
from denetci.genis import analyze,facts
from onar import repair
from dogrulama import evidence

def run(src,mode='local'):
    start=time.perf_counter()
    pairs=analyze(src)
    fix=repair(src,pairs)
    summary=evidence(src,fix)
    result=dict(main=facts(src,pairs),review=[],errors=[],steps=['Akış denetimi'],corrected=fix,
                remaining=analyze(fix) if fix else [],experiment=summary,suggestions=[])
    saved=mode=='saved'
    if saved:
        if not summary:
            result['errors'].append('Bu kod için kayıtlı model sonucu yok. Yalnızca akış denetimi yapıldı.')
            return result
        from olc import get
        from dogrulama import digest
        def recorded(file):
            item=get(file)[summary['id']]
            if item['sha256']!=digest(src):raise ValueError('Kayıt uyuşmuyor')
            return item
    if mode in ('qwen','cloud','saved'):
        from qwen_test import predict_batch
        notes=[]
        try:
            prediction=recorded('adaptor') if saved else predict_batch([src])[0]
            result['steps'].append('Kayıtlı Qwen' if saved else 'Qwen')
            if prediction.get('invalid'):result['errors'].append('Qwen gerekli biçimde yanıt vermedi.')
            notes=prediction.get('notes',[])
            for f in result['main']:
                f['explanation']=next((n['why'] for n in notes if (n['line'],n['kind'])==(f['line'],f['kind'])),None)
            result['review']=facts(src,[p for p in prediction['pairs'] if p not in pairs])
        except Exception as exc:
            result['errors'].append('Yerel Qwen kullanılamadı. '+type(exc).__name__)
        if mode in ('cloud','saved') and pairs:
            from duzeltme_modeli import propose
            try:
                edits=recorded('oneriler') if saved else propose(src,pairs,notes)
                if edits.get('invalid'):result['errors'].append('Öneri biçimi doğrulanamadı.')
                from oneri_kontrol import inspect_edit
                result['suggestions']=[dict(item,warnings=inspect_edit(src,item)) for item in edits['suggestions']]
                result['steps'].append('Kayıtlı Nemotron' if saved else 'Nemotron')
            except Exception as exc:
                result['errors'].append('Nemotron önerisi alınamadı. '+type(exc).__name__)
    result['elapsed']=round(time.perf_counter()-start,3)
    return result
