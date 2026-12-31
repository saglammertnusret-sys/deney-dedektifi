# Deney Dedektifi

Python ile yazılmış makine öğrenmesi deneylerinde test bilgisinin eğitime karıştığı satırları bulur. Kodu çalıştırmadan veri akışını izler, riskin kaynağını açıklar ve desteklediği kalıplar için düzeltme önerir.

**Bir örnek** · Hedef değişkenini girdi sütunlarına eklediğimde karar ağacı, 60 test örneğinin tamamını doğru sınıflandırdı. Sızıntıya yol açan satırı kaldırdığımda aynı test kümesinde 47 doğru tahmin kaldı. Uygulamada `0381` numaralı deneyi açarak doğruluğun neden %100’den %78,33’e indiğini inceleyebilirsiniz.

## Hızlı başlangıç

Akış denetimi ve kayıtlı model yanıtları yalnızca Python’un standart kütüphanesini kullanır. Bu sürüm Python 3.15 ile test edildi.

```bash
git clone https://github.com/saglammertnusret-sys/deney-dedektifi.git
cd deney-dedektifi
python baslat.py
```

Windows’ta `Deney_5000_Ac.cmd` dosyasını da açabilirsiniz. Arayüz yalnızca kendi bilgisayarınızda çalışır. Durdurmak için terminalde Ctrl+C tuşlarına basın.

1. Hazır gelen **Hedef sızıntısı** örneğinde **Kodu incele** düğmesine basın. 13. satırdaki `design['extra'] = label` işlemini ve önerilen değişikliği karşılaştırın.
2. **Kayıtlı Qwen ve Nemotron** seçeneğiyle aynı kodu yeniden inceleyin. Önceden kaydedilmiş açıklama ve öneriler için GPU veya API anahtarı gerekmez.
3. Kendi Python kodunuzu yapıştırın ya da bir `.py` dosyası seçin. Sınır 160 satır ve 6.000 karakterdir. Kayıtlı sonuçlar yalnızca eşleşen örneklerde görünür.

## Nasıl çalışır?

- [Akış denetçisi](denetci/genis.py) Python’un soyut sözdizimi ağacını kullanır. Hedef sızıntısı, bölmeden önce öğrenilen dönüşümler, ortak kişiler, gelecek bilgisi ve test verisiyle model seçimi gibi riskleri izler.
- [Karar modülü](karar.py) ana bulguları akış denetçisinden alır. Qwen aynı satır ve risk türünü bulduğunda açıklamasını ekler. Diğer tahminler ayrı gösterilir.
- [Düzeltme modülü](onar.py) kodun bir kopyasını düzenler ve tekrar tarar. Nemotron önerileri ayrıca gösterilir. Önerileri kullanmadan önce işlem sırasını ve değişkenleri kontrol edin.

## Değerlendirme

500 kod ailesinden 5.000 sentetik örnek üretildi. Aynı ailenin temiz ve dokuz riskli sürümü aynı bölümde tutuldu. Eğitimde 3.500, doğrulamada 750, testte 750 örnek kullanıldı.

| Değerlendirme | Sonuç |
| --- | --- |
| 750 sentetik test kodu, eğitilmiş Qwen | Satır F1 0,942 · Satır ve tür F1 0,919 |
| 600 gerçek kod kesiti, önceki akış denetçisi | F1 0,483 · 91 doğru bulgu · 16 yanlış alarm |
| Aynı 600 kesit, güncel akış denetçisi | F1 0,694 · 162 doğru bulgu · 35 yanlış alarm |

Gerçek kodlarda ön işleme ve örtüşme, kesit ve kategori düzeyinde ölçüldü. Bu arşiv geliştirme sırasında da incelendi. Ölçüm birimleri farklı olduğu için iki veri kümesindeki F1 puanları doğrudan karşılaştırılamaz. Dinamik işlemler ve özel fonksiyonlar eksik veya hatalı uyarılara neden olabilir.

[Sonuç tabloları ve sınırlılıklar](SONUCLAR.md) · [Örnek bazında sonuçlar](ciktilar/kod_bazinda.csv) · [Testler](test_akisi.py)

## Deneyi yeniden çalıştırma ve testler

Ayrı bir sanal ortamda aşağıdaki komutları çalıştırın. İlk komut kontrollü deneylerin sayısal bağımlılıklarını kurar.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_akisi
python tek.py 0381
```

**Deneyi yeniden çalıştır** düğmesi, eşleşen kayıtlı deneyin kimliğinden yerel şablonu yeniden oluşturur. Kullanıcının yapıştırdığı kod ve model önerileri yürütülmez. Farklı paket sürümlerinde ölçümler değişebilir.

## İsteğe bağlı canlı model kullanımı

Qwen2.5-Coder-7B-Instruct için NF4 ve QLoRA kullandım. Ağırlıklar depoya dahil değildir. Eğitim için CUDA destekli NVIDIA GPU, yerel model önbelleği ve [eğitim raporundaki](ciktilar/egitim_raporu.json) PyTorch, Transformers, PEFT, Accelerate ve bitsandbytes paketleri gerekir. Kayıtlı çıktıları korumak için yeni bir çıktı dizini seçin.

```bash
python -m egitim.training --revision c03e6d358207e414f1eca0bb1891e29f1db0e242 --epochs 1 --accum 8 --lr 0.00013 --output ciktilar/yeni
```

`DENEY_ADAPTOR` değişkenini oluşan `ciktilar/yeni/adaptor` dizinine ayarlayın. **Qwen ve NVIDIA önerileri** seçeneği onayınızla, bulgu varsa kaynak kodu, aday satırları ve açıklamaları NVIDIA API’ye gönderir. Kendi `NVIDIA_API_KEY` ortam değişkeninizi kullanın. API kotası harcanabilir. Gizli kodu bu modda paylaşmayın.

## Kaynaklar

- [scikit-learn lisansı](SKLEARN-LICENSE.txt) ve [örnek üretiminde kullanılan test fonksiyonları](egitim/kaynaklar.json).
- Draoui ve çalışma arkadaşlarının [veri sızıntısı arşivi](https://github.com/smilevo/data-leakage-manifestation/tree/eb78b6916e379b03b87a8bceba978d43606ed6cd/data). Harici arşiv depoya dahil değildir. Dış değerlendirmeyi tekrarlamak için Windows üzerinde `dis_veri/files.rar` ile `dis_veri/etiket.csv` (Dataset annotation.csv) gerekir.
- Önceki 1.000 kodluk pilotla karşılaştırma betikleri ayrıca `../Deney1000` dizinini kullanır. Hazır sonuçları görüntülemek, uygulamayı çalıştırmak ve testleri yapmak için bu dizin gerekmez.

**Mert Nusret Sağlam** · Gazi Üniversitesi, Bilgisayar Mühendisliği Yüksek Lisans · [Portfolyo](https://mertnusretsaglam.com.tr/)
