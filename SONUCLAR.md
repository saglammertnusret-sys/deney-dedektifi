# Deney Dedektifi · 5.000 kod

600 gerçek kod kesitinde akış denetçisinin F1 puanı 0,483’ten 0,694’e çıktı. Yeni denetçi 270 etiketli riskin 162’sini buldu. Yanlış alarm sayısı 16’dan 35’e yükseldi.

## Gerçek kodda ne değişti?

Draoui ve arkadaşlarının GitHub ve Kaggle arşivinde 614 kayıt bulunuyor. İki kayıtta etiket eksikti, 12 kayıtta kod veya satır eşleşmesi bulunamadı. Kalan 600 kesit yalnızca yerelde, çalıştırılmadan incelendi. Her kesit için ön işleme ve örtüşme ayrı değerlendirildi. Aşağıdaki sayılar kesit ve kategori eşleşmelerini gösterir.

| Yöntem | Doğru | Yanlış alarm | Kaçan | Kesinlik | Yakalama | F1 |
|:---|---:|---:|---:|---:|---:|---:|
| Önceki akış | 91 | 16 | 179 | %85,05 | %33,70 | 0,483 |
| Yeni akış | 162 | 35 | 108 | %82,23 | %60,00 | 0,694 |

| Risk | Önceki F1 | Yeni F1 | Doğru | Yanlış alarm | Kaçan |
|:---|---:|---:|---:|---:|---:|
| Ön işleme | 0,249 | 0,651 | 97 | 26 | 78 |
| Örtüşme | 0,774 | 0,769 | 65 | 9 | 30 |

İyileşme ön işleme denetiminden geldi. Örtüşme için doğru sayısı aynı kaldı ve bir ek yanlış alarm oluştu. F1 farkı için %95 yeniden örnekleme aralığı 0,159–0,265. Her tekrarda iki yöntem aynı kesitlerle karşılaştırıldı. 5.000 tekrar yapıldı.

Bu arşiv önceki geliştirme aşamasında da incelendi. Aralık, örnek seçimine bağlı değişimi gösterir. Geliştirme sırasında arşivin görülmesinden kaynaklanabilecek yanlılığı ölçmez.

## Dil modelleri aynı gerçek kesitlerde

Önceki çalışmadaki 1.024 belirteçlik giriş sınırına uyan 484 kesit iki sürüm için birebir eşleştirildi. Diğer 116 kesit bu tablonun dışında kaldı. Kesit, satır ve kategori eşleşmeleri farklı ölçülerdir.

| Yöntem | Doğru | Yanlış alarm | Kaçan | Kesinlik | Yakalama | F1 | Geçersiz |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Önceki akış | 78 | 13 | 133 | %85,71 | %36,97 | 0,517 | — |
| Yeni akış | 137 | 26 | 74 | %84,05 | %64,93 | 0,733 | — |
| Qwen · 1.000 serisi | 16 | 26 | 195 | %38,09 | %7,58 | 0,126 | 0 |
| Qwen · 5.000 serisi | 50 | 106 | 161 | %32,05 | %23,70 | 0,272 | 17 |

Yeni sistemde akış denetçisi ana bulguyu verir. Qwen eşleşen satır ve türü açıklar. Tek başına modelin işaretlediği riskler, ayrıca incelenecek şüpheler olarak gösterilir.

## 5.000 kod nereden geldi?

scikit-learn 1.9.1 paketinin 35 test dosyasındaki 500 fonksiyondan 17 sınıflandırıcının sınıf adı ve uygun sabit ayarları alındı. Her biri için yeni bir kontrollü program, ardından dokuz ayrı tek hatalı sürüm üretildi. 500 temiz ve 4.500 riskli program sentetiktir. Aynı kod ailesi ve aynı kaynak dosya yalnız bir bölümde yer aldı.

| Bölüm | Aile | Temiz | Riskli | Toplam |
|:---|---:|---:|---:|---:|
| Eğitim | 350 | 350 | 3150 | 3500 |
| Doğrulama | 75 | 75 | 675 | 750 |
| Test | 75 | 75 | 675 | 750 |

5.000 kaynak metni benzersizdir. Değişken adları ve sayısal sabitler standartlaştırıldığında 4.500 farklı yapı kalır. Bu yapıların bölümler arasında kesişmediği doğrulandı. Yine de tüm örnekler aynı üretim mantığını paylaşır.

Her ailede 48 hayalî kişi için dörder kayıt üretilir. Bu 192 satır, örnek programın sınıflandırma verisidir. Kod denetçisinin test birimi bir Python programıdır.

## 750 sentetik test kodunda tespit

75 kod temizdir. 675 kodda birer riskli satır bulunur. Doğru ve kaçan bulguların toplamı her zaman 675 eder. Yanlış alarm, cevap anahtarında bulunmayan ek bir uyarıdır. F1, kesinlik ile yakalama oranının harmonik ortalamasıdır.

| Yöntem | Doğru | Yanlış alarm | Kaçan | Kesinlik | Yakalama | F1 | Satır ve tür F1 | Geçersiz |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kural denetçisi | 0 | 0 | 675 | — | %0,00 | 0,000 | 0,000 | 0 |
| Önceki akış denetçisi | 0 | 0 | 675 | — | %0,00 | 0,000 | 0,000 | 0 |
| Yeni akış denetçisi | 675 | 0 | 0 | %100,00 | %100,00 | 1,000 | 1,000 | 0 |
| Temel Qwen | 89 | 296 | 586 | %23,12 | %13,18 | 0,168 | 0,070 | 457 |
| Qwen · 1.000 serisi | 140 | 216 | 535 | %39,33 | %20,74 | 0,272 | 0,134 | 0 |
| Qwen · 5.000 serisi | 604 | 3 | 71 | %99,51 | %89,48 | 0,942 | 0,919 | 1 |

Satır ölçütü dosya ile satırın eşleşmesini arar. Satır ve tür ölçütü doğru hata adını da gerektirir. Geçersiz model yanıtları boş tahmin olarak kaldı. Bunlar başarılı inceleme sayılmadı. Uyarı üretmeyen yöntemlerde kesinlik tanımsızdır.

Yeni üreticide eğitim ve test satırları çoğunlukla GroupShuffleSplit ile elde edilen indislerden seçilir. Eski denetçiler bu yolu izleyemedi. Yeni kurallar üreticideki kalıpları tanıdığı için tam puan aldı. Gerçek kodlardaki başarı için üstteki dış değerlendirme esas alınmalıdır.

Önceki 150 kod geliştirme amacıyla ayrıca denetlendi. Denetçi artık iç doğrulama verisini nihai test verisinden ayırıyor. 83 riskli satırın tamamı iki sürümde de bulundu. Önceki sürümdeki 10 yanlış alarm yeni sürümde görülmedi. Bu kontrol bağımsız test değildir.

## Yanıt biçiminin etkisi

Temel ve yeni Qwen aynı kısa istemle en fazla 56 yeni belirteç üretir. Önceki Qwen kendi iki alanlı istemiyle 48 belirteç kullanır. Kesilen ya da şemaya uymayan yanıtlar ilk tabloyu etkiler. Aşağıdaki ek kontrol her karşılaştırmada yalnız iki tarafın da okunabilen yanıtlarını kullanır.

| Karşılaştırılan model | Ortak kod | Gerçek risk | Karşılaştırılan F1 | Yeni Qwen F1 |
|:---|---:|---:|---:|---:|
| Temel Qwen | 293 | 266 | 0,273 | 0,949 |
| Qwen · 1.000 serisi | 749 | 674 | 0,272 | 0,943 |

Ortak kodlar yanıt geçerliliğine göre seçildi. Zorluk dağılımı değişebileceği için ana sonuç tüm 750 kod üzerinden verildi.

Qwen sürümleri aynı 750 kodu kendi eğitimlerindeki istem ve çıktı biçimleriyle inceledi. Satır F1 farkı 0,671. 75 kod ailesi düzeyinde eşlenik yeniden örneklemeyle %95 aralık 0,641–0,702. Veri miktarıyla birlikte istem ve eğitim düzeni de değiştiğinden fark tek bir etkene bağlanamaz.

## Uygulama hangi sonuçları gösteriyor?

Kayıtlı Qwen yanıtları 750 test kodunda uygulamanın karar işlevinden geçirildi. Ana raporun satır F1 puanı 1,000 oldu. Ana bulgular akış denetçisinden geldiği için bu puan aynı sonucu ölçer.

Qwen 589 bulguya eşleşen açıklama ekledi. Bunların 589 tanesi eğitimde kullanılan kısa gerekçe metniyle aynıydı. Gerekçelerin doğruluğu ayrıca insan değerlendirmesinden geçmedi. 18 ek şüphe ana bulgu listesi dışında gösterildi.

## Yeni Qwen hangi hataları kaçırdı?

| Tür | Gerçek | Doğru tür ve satır | Yanlış alarm | Kaçan | F1 |
|:---|---:|---:|---:|---:|---:|
| Hedef sızıntısı | 75 | 75 | 0 | 0 | 1,000 |
| Ölçekleme | 75 | 74 | 2 | 1 | 0,980 |
| Eksik değer | 75 | 62 | 1 | 13 | 0,899 |
| Özellik seçimi | 75 | 75 | 10 | 0 | 0,938 |
| Yeniden örnekleme | 75 | 74 | 0 | 1 | 0,993 |
| Örtüşme | 75 | 75 | 1 | 0 | 0,993 |
| Gelecek bilgisi | 75 | 5 | 3 | 70 | 0,120 |
| Grup ayrımı | 75 | 75 | 1 | 0 | 0,993 |
| Testle seçim | 75 | 74 | 0 | 1 | 0,993 |

Yeni Qwen 604 riskli satırı buldu. Bunların 589 tanesinde türü de doğru söyledi. Gelecek bilgisinin kullanıldığı 75 örneğin yalnız 5 tanesinde iki koşulu birden sağladı.

Qwen2.5-Coder-7B-Instruct modeli 4 bit NF4 ve QLoRA ile bir tur eğitildi. Son dört katmanda 360,448 parametre güncellendi. Ana eğitim 1376 saniye sürdü. Önceki deneydeki 44 yanlış alarm ve 33 kaçırma temel alınarak yeni eğitim grubundan 231 örnek tekrar gösterildi.

Doğrulama grubundan dengeli seçilen 150 kodda kayıp 0,02374 değerinden 0,04629 değerine çıktı. Düşük kayıp tercih edildiği için ilk adaptör korundu. Ek eğitim 191 saniye sürdü.

## Düzeltme sonucu nasıl sınandı?

Hedefin girdiye katıldığı 75 kodda ortalama sınıflandırma doğruluğu %90,88 iken düzeltme sonrası %72,41 oldu. 18,47 puanlık fark, test puanının ne kadar şişebildiğine örnektir. Bu doğruluk, kod denetçisinin F1 puanından farklıdır.

| Senaryo | Kod | İlk doğruluk | Son doğruluk | Testten etkilenen | Onarılan |
|:---|---:|---:|---:|---:|---:|
| Temiz | 75 | %72,41 | — | 0 | 0 |
| Hedef sızıntısı | 75 | %90,88 | %72,41 | 0 | 75 |
| Ölçekleme | 75 | %72,01 | %72,41 | 75 | 75 |
| Eksik değer | 75 | %72,14 | %72,41 | 75 | 75 |
| Özellik seçimi | 75 | %70,36 | %72,41 | 74 | 75 |
| Yeniden örnekleme | 75 | %66,01 | %69,87 | 75 | 75 |
| Örtüşme | 75 | %77,12 | %72,41 | 75 | 75 |
| Gelecek bilgisi | 75 | %72,93 | %72,41 | 0 | 75 |
| Grup ayrımı | 75 | %71,87 | %72,41 | 53 | 75 |
| Testle seçim | 75 | %74,32 | %72,41 | 44 | 75 |

Yalnız testteki ölçümler ve etiketler değiştirildi. Ardından eğitim girdileri ve etiketleri ile sabit girdilerdeki tahminler karşılaştırıldı. Eğitim verisi 427, tahminler 460 kodda değişti. Gruplar kesiştiği için ikisinden en az birinin değiştiği toplam 471 kod var. Hedef ve gelecek sızıntılarında bu kontrol tek başına uyarı üretmedi.

Grup ayrımı düzeltilen 75 örnekte test kümesi değiştiği için iki doğruluk doğrudan karşılaştırılamaz. Test verisini kullanan her hata puanı yükseltmeyebilir. Yeniden örnekleme için projedeki beş komşulu sayısal SMOTE uygulaması kullanıldı.

Kurallarla düzeltilen 675 test kodu yeniden çalıştırıldı. 0 kodda statik uyarı kaldı, 0 kodda test değişikliği etkisi, 0 kodda ortak kişi görüldü. Bu kontroller bilinmeyen her sızıntıyı dışlamaz.

Tüm bölümlerde 5.000 ilk sürüm ve 4.500 düzeltme hem olağan hem değiştirilmiş test verisiyle çalıştı. Eğitim ve doğrulama bölümleri test puanına katılmadı. Özellik seçiminde sayısal uyarı veren 258 kodun 38 tanesi test grubundaydı. Bu çalıştırmalar sonuç verdi.

## Nemotron önerileri

675 adayın 675 tanesinde istek sonucu kaydedildi. 670 kod için uygun satır ve türe bağlı bir öneri geldi. Öneriler metin olarak saklandı. Bu sayı, çalışan düzeltme veya bağımsız tespit başarısını göstermez.

NVIDIA API’ye yeniden denemelerle birlikte 691 çağrı yapıldı. 5 sonuç doğrulanamadı. Öneri gelen kodlardan 393 tanesinde doğrudan satır değişimi için en az bir uyarı oluştu. 299 kodda henüz hazırlanmamış değişken adı görüldü. 160 kodda aynı tür risk yeniden işaretlendi. Bu gruplar kesişebilir.

| Tür | İncelenen | Öneri geldi | Kontrol uyarısı |
|:---|---:|---:|---:|
| Grup ayrımı | 75 | 75 | 20 |
| Eksik değer | 75 | 75 | 66 |
| Örtüşme | 75 | 75 | 8 |
| Ölçekleme | 75 | 71 | 71 |
| Özellik seçimi | 75 | 75 | 66 |
| Yeniden örnekleme | 75 | 74 | 66 |
| Hedef sızıntısı | 75 | 75 | 21 |
| Gelecek bilgisi | 75 | 75 | 33 |
| Testle seçim | 75 | 75 | 42 |

Denetim öneriyi yalnızca metin olarak ilgili satıra yerleştirir. Sözdizimini, kullanılan adları ve aynı türde risk kalıp kalmadığını inceler. Model seçiminde puanın hangi kümeden geldiği ayrıca kontrol gerektirir. Önerinin farklı bir konuma taşınması gerekebilir. Uyarı çıkmaması başarı kanıtı sayılmaz.

## Sonuçların izlenmesi

egitim/ornekler.json her kodun kaynağını ve yanıt anahtarını, ciktilar/kod_bazinda.csv her yöntemin satır tahminlerini, ciktilar/deneyler.csv ise çalıştırma sonuçlarını içerir. Veri kaynağı ve tekrar adımları README.md içindedir.
