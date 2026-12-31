"""Kayıtlı Qwen yanıtlarını arayüzdeki karar işlevinden geçirir. Yeni model çağrısı yapmaz."""
from unittest.mock import patch
import hashlib
from olc import rows,get,OUT,write_json,record,evaluate
from karar import run
from veri import WHY
def main():
    qwen=get('adaptor')
    static=get('akis')
    result={}
    test=rows()
    matched=extra=examples=0
    for row in test:
        key=row['id']
        src=row['source']
        pred=qwen[key]
        assert pred['sha256']==hashlib.sha256(src.encode()).hexdigest()
        with patch('qwen_test.predict_batch',return_value=[pred]) as infer:
            out=run(src,'qwen')
            infer.assert_called_once_with([src])
        assert out['experiment']['id']==key
        pairs=[[f['line'],f['kind']] for f in out['main']]
        assert pairs==static[key]['pairs']
        assert bool(out['corrected'])==bool(pairs)
        assert out['remaining']==[]
        notes=[f for f in out['main'] if f.get('explanation')]
        matched+=len(notes)
        examples+=sum(f['explanation']==WHY[f['kind']] for f in notes)
        extra+=len(out['review'])
        result[key]=dict(record(src,pairs,out['elapsed']),aciklama=len(notes),ek_suphe=len(out['review']),hata=out['errors'])
    summary=evaluate(result,test)
    summary.pop('medyan_sn')
    summary.update(aciklama=matched,sablon=examples,ek_suphe=extra,uyari_olan_kod=sum(bool(x['hata']) for x in result.values()))
    write_json(OUT/'uygulama_ozet.json',summary)
    print(summary['satir'],matched,examples,extra)
if __name__=='__main__':main()
