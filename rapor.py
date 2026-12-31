"""Kaydedilmiş ölçümlerden tablo, sunumda açılabilir HTML ve ham CSV üretir."""
import csv,html,json,statistics
from pathlib import Path
from olc import report,OUT,read,rows,get,evaluate
from veri import KINDS
from denetci.genis import RULES

names={'kural':'Kural denetçisi','eski_akis':'Önceki akış denetçisi','akis':'Yeni akış denetçisi',
       'temel':'Temel Qwen','onceki_qwen':'Qwen · 1.000 serisi','adaptor':'Qwen · 5.000 serisi'}
def number(v,d=3):return '—' if v is None else f'{v:.{d}f}'.replace('.',',')
def percent(v):return '—' if v is None else '%'+number(100*v,2)
def score(m):return [m['TP'],m['FP'],m['FN'],percent(m['precision']),percent(m['recall']),number(m['F1'])]
def bounds(a):return '–'.join(number(x) for x in a)
def label(k):return RULES[k][0] if k!='clean' else 'Temiz'
def csv_files(test,models,experiments):
    with (OUT/'kod_bazinda.csv').open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.writer(f,delimiter=';')
        c.writerow(['Kod','Aile','Yöntem','Cevap [satır,tür]','Tahmin [satır,tür]','Doğru satır','Yanlış alarm','Kaçan','Geçersiz çıktı','Kod özeti SHA-256'])
        for row in test:
            key=row['id']
            want={n for n,k in row['answer']}
            for name,data in models.items():
                pred=data[key]
                got={n for n,k in pred['pairs']}
                c.writerow(['K'+key,row['family'],names[name],json.dumps(row['answer']),json.dumps(pred['pairs']),
                    len(want&got),len(got-want),len(want-got),int(bool(pred.get('invalid'))),pred['sha256']])
    with (OUT/'deneyler.csv').open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.writer(f,delimiter=';')
        c.writerow(['Kod','Bölüm','Senaryo','İlk doğruluk','Son doğruluk','Ayrım aynı','Eğitim değişti','Tahmin değişti','Ortak kişi',
                    'Düzeltme sonrası eğitim değişti','Düzeltme sonrası tahmin değişti','Son ortak kişi','Kalan bulgu','Sayısal uyarı'])
        for r in sorted(experiments,key=lambda d:d['id']):
            a,b=r['initial'],r['fixed']
            c.writerow(['K'+r['id'],r['split'],label(r['kind']),number(a['accuracy'],6),number(b['accuracy'],6) if b else '',
                        int(a['split']==b['split']) if b else '',int(a['changed']),int(a['decision_changed']),a['shared_groups'],
                        int(b['changed']) if b else '',int(b['decision_changed']) if b else '',b['shared_groups'] if b else '',
                        len(r['after_flags']) if b else '',','.join(r['warnings'])])
def render(lines):
    md=[];body=[]
    def esc(x):return html.escape(str(x))
    for x in lines:
        if isinstance(x,str):
            md.append(x)
            tag='h1' if x.startswith('# ') else 'h2' if x.startswith('## ') else 'p'
            body.append(f'<{tag}>{esc(x.lstrip("# "))}</{tag}>')
        else:
            headers,data=x
            md.append('| '+' | '.join(headers)+' |')
            md.append('|:---|'+'---:|'*(len(headers)-1))
            body.append('<div><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in headers)+'</tr></thead><tbody>')
            for row in data:
                assert len(row)==len(headers)
                md.append('| '+' | '.join(map(str,row))+' |')
                body.append('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>')
            body.append('</tbody></table></div>')
        md.append('')
    Path('SONUCLAR.md').write_text('\n'.join(md),encoding='utf8')
    Path('Sonuclar.html').write_text("""<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Deney Dedektifi · 5.000 kod</title>
<style>body{font:17px/1.57 system-ui,sans-serif;background:#f5f7f6;color:#133532;margin:0}
main{max-width:1080px;margin:auto;background:white;padding:4vw}h1{margin:0;font-size:clamp(28px,4vw,44px);line-height:1.15;letter-spacing:-.03em}
h2{margin:2rem 0 .6rem;color:#005c55;font-size:24px}h1+p{font-size:21px;background:#e0f3ee;padding:18px;border-left:5px solid #00796b}
div{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px}th{background:#083b3a;color:white}
th,td{padding:10px 8px;text-align:right;border-bottom:1px solid #dae5e1;font-variant-numeric:tabular-nums}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#edf5f2}
a{color:#005c55}footer{padding-top:22px} @media print{body{font-size:11pt}main{padding:0}h2{break-after:avoid}tr,table{break-inside:avoid}div{overflow:visible}td,th{font-size:9pt;padding:4px}th{color:inherit}footer{display:none}}</style><main>"""+''.join(body)+
        '<footer><a href="ciktilar/kod_bazinda.csv">Satır tahminleri</a> · <a href="ciktilar/deneyler.csv">5.000 deney</a> · <a href="https://github.com/smilevo/data-leakage-manifestation/tree/eb78b6916e379b03b87a8bceba978d43606ed6cd/data">Dış veri kaynağı</a></footer></main></html>',encoding='utf8')
def main():
    report()
    data=get('sonuclar')
    test=rows()
    assert len(test)==750
    models={k:get(k) for k in names if k in data}
    experiments=[json.loads(x) for x in (OUT/'deneyler.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(experiments)==len({r['id'] for r in experiments})==5000
    csv_files(test,models,experiments)
    ext=get('dis_test')
    ci=get('araliklar')
    pilot=get('pilot_kontrol')
    q=data['adaptor']
    exp=get('deney_ozeti')['test']
    demo=exp['target']
    final=exp['hepsi']
    train=get('egitim_raporu')
    more=get('ek_egitim')
    hdr=['Yöntem','Doğru','Yanlış alarm','Kaçan','Kesinlik','Yakalama','F1']
    lines=['# Deney Dedektifi · 5.000 kod',
        f"600 gerçek kod kesitinde akış denetçisinin F1 puanı {number(ext['eski']['birlesik']['F1'])}’ten {number(ext['yeni']['birlesik']['F1'])}’e çıktı. Yeni denetçi 270 etiketli riskin 162’sini buldu. Yanlış alarm sayısı 16’dan 35’e yükseldi.",
        '## Gerçek kodda ne değişti?',
        'Draoui ve arkadaşlarının GitHub ve Kaggle arşivinde 614 kayıt bulunuyor. İki kayıtta etiket eksikti, 12 kayıtta kod veya satır eşleşmesi bulunamadı. Kalan 600 kesit yalnızca yerelde, çalıştırılmadan incelendi. Her kesit için ön işleme ve örtüşme ayrı değerlendirildi. Aşağıdaki sayılar kesit ve kategori eşleşmelerini gösterir.',
        (hdr,[[v]+score(ext[k]['birlesik']) for k,v in [('eski','Önceki akış'),('yeni','Yeni akış')]]),
        (['Risk','Önceki F1','Yeni F1','Doğru','Yanlış alarm','Kaçan'],[[v,number(ext['eski'][k]['F1']),number(ext['yeni'][k]['F1'])]+score(ext['yeni'][k])[:3] for k,v in [('preproc','Ön işleme'),('overlap','Örtüşme')]]),
        f"İyileşme ön işleme denetiminden geldi. Örtüşme için doğru sayısı aynı kaldı ve bir ek yanlış alarm oluştu. F1 farkı için %95 yeniden örnekleme aralığı {bounds(ci['dis_akis']['fark_aralik'])}. Her tekrarda iki yöntem aynı kesitlerle karşılaştırıldı. 5.000 tekrar yapıldı.",
        'Bu arşiv önceki geliştirme aşamasında da incelendi. Aralık, örnek seçimine bağlı değişimi gösterir. Geliştirme sırasında arşivin görülmesinden kaynaklanabilecek yanlılığı ölçmez.']
    if (OUT/'dis_eslesmis.json').exists():
        m=get('dis_eslesmis')
        lines+=['## Dil modelleri aynı gerçek kesitlerde',
            'Önceki çalışmadaki 1.024 belirteçlik giriş sınırına uyan 484 kesit iki sürüm için birebir eşleştirildi. Diğer 116 kesit bu tablonun dışında kaldı. Kesit, satır ve kategori eşleşmeleri farklı ölçülerdir.',
            (hdr+['Geçersiz'],[[v]+score(m[k]['birlesik'])+[m[k].get('gecersiz','—')] for k,v in [('eski','Önceki akış'),('yeni','Yeni akış'),('qwen1000','Qwen · 1.000 serisi'),('qwen5000','Qwen · 5.000 serisi')]]),
            'Yeni sistemde akış denetçisi ana bulguyu verir. Qwen eşleşen satır ve türü açıklar. Tek başına modelin işaretlediği riskler, ayrıca incelenecek şüpheler olarak gösterilir.']
    lines+=['## 5.000 kod nereden geldi?',
        'scikit-learn 1.9.1 paketinin 35 test dosyasındaki 500 fonksiyondan 17 sınıflandırıcının sınıf adı ve uygun sabit ayarları alındı. Her biri için yeni bir kontrollü program, ardından dokuz ayrı tek hatalı sürüm üretildi. 500 temiz ve 4.500 riskli program sentetiktir. Aynı kod ailesi ve aynı kaynak dosya yalnız bir bölümde yer aldı.',
        (['Bölüm','Aile','Temiz','Riskli','Toplam'],[['Eğitim',350,350,3150,3500],['Doğrulama',75,75,675,750],['Test',75,75,675,750]]),
        '5.000 kaynak metni benzersizdir. Değişken adları ve sayısal sabitler standartlaştırıldığında 4.500 farklı yapı kalır. Bu yapıların bölümler arasında kesişmediği doğrulandı. Yine de tüm örnekler aynı üretim mantığını paylaşır.',
        'Her ailede 48 hayalî kişi için dörder kayıt üretilir. Bu 192 satır, örnek programın sınıflandırma verisidir. Kod denetçisinin test birimi bir Python programıdır.',
        '## 750 sentetik test kodunda tespit',
        '75 kod temizdir. 675 kodda birer riskli satır bulunur. Doğru ve kaçan bulguların toplamı her zaman 675 eder. Yanlış alarm, cevap anahtarında bulunmayan ek bir uyarıdır. F1, kesinlik ile yakalama oranının harmonik ortalamasıdır.',
        (hdr+['Satır ve tür F1','Geçersiz'],[[names[k]]+score(data[k]['satir'])+[number(data[k]['satir_ve_tur']['F1']),data[k]['gecersiz']] for k in models]),
        'Satır ölçütü dosya ile satırın eşleşmesini arar. Satır ve tür ölçütü doğru hata adını da gerektirir. Geçersiz model yanıtları boş tahmin olarak kaldı. Bunlar başarılı inceleme sayılmadı. Uyarı üretmeyen yöntemlerde kesinlik tanımsızdır.',
        'Yeni üreticide eğitim ve test satırları çoğunlukla GroupShuffleSplit ile elde edilen indislerden seçilir. Eski denetçiler bu yolu izleyemedi. Yeni kurallar üreticideki kalıpları tanıdığı için tam puan aldı. Gerçek kodlardaki başarı için üstteki dış değerlendirme esas alınmalıdır.',
        f"Önceki 150 kod geliştirme amacıyla ayrıca denetlendi. Denetçi artık iç doğrulama verisini nihai test verisinden ayırıyor. 83 riskli satırın tamamı iki sürümde de bulundu. Önceki sürümdeki {pilot['eski']['satir']['FP']} yanlış alarm yeni sürümde görülmedi. Bu kontrol bağımsız test değildir."]
    valid={}
    comparisons=[]
    for name in ('temel','onceki_qwen'):
        if name not in models:continue
        both=[r for r in test if all(not models[m][r['id']].get('invalid') for m in [name,'adaptor'])]
        if not both:continue
        valid[name]={m:evaluate(models[m],both) for m in [name,'adaptor']}
        comparisons.append([names[name],len(both),valid[name][name]['gercek_satir'],number(valid[name][name]['satir']['F1']),number(valid[name]['adaptor']['satir']['F1'])])
    if comparisons:
        from egitim.training import write_json
        write_json(OUT/'ortak_gecerli.json',valid)
        lines+=['## Yanıt biçiminin etkisi',
                'Temel ve yeni Qwen aynı kısa istemle en fazla 56 yeni belirteç üretir. Önceki Qwen kendi iki alanlı istemiyle 48 belirteç kullanır. Kesilen ya da şemaya uymayan yanıtlar ilk tabloyu etkiler. Aşağıdaki ek kontrol her karşılaştırmada yalnız iki tarafın da okunabilen yanıtlarını kullanır.',
                (['Karşılaştırılan model','Ortak kod','Gerçek risk','Karşılaştırılan F1','Yeni Qwen F1'],comparisons),
                'Ortak kodlar yanıt geçerliliğine göre seçildi. Zorluk dağılımı değişebileceği için ana sonuç tüm 750 kod üzerinden verildi.']
    if 'sentetik_qwen' in ci:
        lines+=[f"Qwen sürümleri aynı 750 kodu kendi eğitimlerindeki istem ve çıktı biçimleriyle inceledi. Satır F1 farkı {number(ci['sentetik_qwen']['fark'])}. 75 kod ailesi düzeyinde eşlenik yeniden örneklemeyle %95 aralık {bounds(ci['sentetik_qwen']['fark_aralik'])}. Veri miktarıyla birlikte istem ve eğitim düzeni de değiştiğinden fark tek bir etkene bağlanamaz."]
    if (OUT/'uygulama_ozet.json').exists():
        app=get('uygulama_ozet')
        lines+=['## Uygulama hangi sonuçları gösteriyor?',
                f"Kayıtlı Qwen yanıtları 750 test kodunda uygulamanın karar işlevinden geçirildi. Ana raporun satır F1 puanı {number(app['satir']['F1'])} oldu. Ana bulgular akış denetçisinden geldiği için bu puan aynı sonucu ölçer.",
                f"Qwen {app['aciklama']} bulguya eşleşen açıklama ekledi. Bunların {app['sablon']} tanesi eğitimde kullanılan kısa gerekçe metniyle aynıydı. Gerekçelerin doğruluğu ayrıca insan değerlendirmesinden geçmedi. {app['ek_suphe']} ek şüphe ana bulgu listesi dışında gösterildi."]
    lines+=['## Yeni Qwen hangi hataları kaçırdı?',
        (['Tür','Gerçek','Doğru tür ve satır','Yanlış alarm','Kaçan','F1'],[[label(k),75]+score(q['tur'][k])[:3]+[number(q['tur'][k]['F1'])] for k in KINDS]),
        f"Yeni Qwen {q['satir']['TP']} riskli satırı buldu. Bunların {q['satir_ve_tur']['TP']} tanesinde türü de doğru söyledi. Gelecek bilgisinin kullanıldığı 75 örneğin yalnız {q['tur']['time']['TP']} tanesinde iki koşulu birden sağladı.",
        f"Qwen2.5-Coder-7B-Instruct modeli 4 bit NF4 ve QLoRA ile bir tur eğitildi. Son dört katmanda {train['egitilen_parametre']:,} parametre güncellendi. Ana eğitim {round(train['sure_saniye'])} saniye sürdü. Önceki deneydeki 44 yanlış alarm ve 33 kaçırma temel alınarak yeni eğitim grubundan 231 örnek tekrar gösterildi.",
        f"Doğrulama grubundan dengeli seçilen 150 kodda kayıp {number(more['once'],5)} değerinden {number(more['sonra'],5)} değerine çıktı. Düşük kayıp tercih edildiği için ilk adaptör korundu. Ek eğitim {round(more['sure'])} saniye sürdü.",
        '## Düzeltme sonucu nasıl sınandı?',
        f"Hedefin girdiye katıldığı 75 kodda ortalama sınıflandırma doğruluğu {percent(demo['ilk'])} iken düzeltme sonrası {percent(demo['son'])} oldu. {number((demo['ilk']-demo['son'])*100,2)} puanlık fark, test puanının ne kadar şişebildiğine örnektir. Bu doğruluk, kod denetçisinin F1 puanından farklıdır.",
        (['Senaryo','Kod','İlk doğruluk','Son doğruluk','Testten etkilenen','Onarılan'],[[label(k),exp[k]['kod'],percent(exp[k]['ilk']),percent(exp[k]['son']) if k!='clean' else '—',exp[k]['etki'],exp[k]['onarilan']] for k in ['clean',*KINDS]]),
        'Yalnız testteki ölçümler ve etiketler değiştirildi. Ardından eğitim girdileri ve etiketleri ile sabit girdilerdeki tahminler karşılaştırıldı. Eğitim verisi 427, tahminler 460 kodda değişti. Gruplar kesiştiği için ikisinden en az birinin değiştiği toplam 471 kod var. Hedef ve gelecek sızıntılarında bu kontrol tek başına uyarı üretmedi.',
        'Grup ayrımı düzeltilen 75 örnekte test kümesi değiştiği için iki doğruluk doğrudan karşılaştırılamaz. Test verisini kullanan her hata puanı yükseltmeyebilir. Yeniden örnekleme için projedeki beş komşulu sayısal SMOTE uygulaması kullanıldı.',
        f"Kurallarla düzeltilen {final['onarilan']} test kodu yeniden çalıştırıldı. {final['kalan']} kodda statik uyarı kaldı, {final['sonraki_etki']} kodda test değişikliği etkisi, {final['sonraki_ortak']} kodda ortak kişi görüldü. Bu kontroller bilinmeyen her sızıntıyı dışlamaz.",
        f"Tüm bölümlerde 5.000 ilk sürüm ve 4.500 düzeltme hem olağan hem değiştirilmiş test verisiyle çalıştı. Eğitim ve doğrulama bölümleri test puanına katılmadı. Özellik seçiminde sayısal uyarı veren {get('deney_ozeti')['all']['hepsi']['uyari']} kodun {final['uyari']} tanesi test grubundaydı. Bu çalıştırmalar sonuç verdi.",
        '## Nemotron önerileri']
    if (OUT/'oneriler.json').exists():
        ns=get('oneriler')
        lines+=[f"675 adayın {len(ns)} tanesinde istek sonucu kaydedildi. {sum(bool(x['suggestions']) for x in ns.values())} kod için uygun satır ve türe bağlı bir öneri geldi. Öneriler metin olarak saklandı. Bu sayı, çalışan düzeltme veya bağımsız tespit başarısını göstermez."]
        if (OUT/'oneri_ozet.json').exists():
            no=get('oneri_ozet')
            assert no['kayit']==len(ns)
            lines+=[f"NVIDIA API’ye yeniden denemelerle birlikte {no['istek']} çağrı yapıldı. {no['gecersiz']} sonuç doğrulanamadı. Öneri gelen kodlardan {no['uyari']} tanesinde doğrudan satır değişimi için en az bir uyarı oluştu. {no['ad']} kodda henüz hazırlanmamış değişken adı görüldü. {no['kalan']} kodda aynı tür risk yeniden işaretlendi. Bu gruplar kesişebilir.",
                    (['Tür','İncelenen','Öneri geldi','Kontrol uyarısı'],[[label(k),v['kayit'],v['onerili'],v['uyari']] for k,v in no['turler'].items()]),
                    'Denetim öneriyi yalnızca metin olarak ilgili satıra yerleştirir. Sözdizimini, kullanılan adları ve aynı türde risk kalıp kalmadığını inceler. Model seçiminde puanın hangi kümeden geldiği ayrıca kontrol gerektirir. Önerinin farklı bir konuma taşınması gerekebilir. Uyarı çıkmaması başarı kanıtı sayılmaz.']
    else:lines+=['Bu çalıştırmada NVIDIA üzerinden yeni öneri ölçümü yapılmadı. Otomatik onarım sonuçlarının tümü yerel kurallardan geldi.']
    lines+=['## Sonuçların izlenmesi','egitim/ornekler.json her kodun kaynağını ve yanıt anahtarını, ciktilar/kod_bazinda.csv her yöntemin satır tahminlerini, ciktilar/deneyler.csv ise çalıştırma sonuçlarını içerir. Veri kaynağı ve tekrar adımları README.md içindedir.']
    render(lines)
if __name__=='__main__':main()
