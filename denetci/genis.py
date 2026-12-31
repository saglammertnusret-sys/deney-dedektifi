"""Kod çalıştırmadan bilinen veri akışlarını ve olası riskleri gösterir."""
import ast
import re
from .akis_v2 import analyze as analyze_v2

RULES={
'target':('Hedef sızıntısı','Hedefin kendisi veya bir dönüşümü girişe eklenmiş.','Hedeften üretilen sütunu girdilerden çıkarın.'),
'scale':('Ölçekleme','Ölçekleyici test verisinden de bilgi öğreniyor.','Ölçeği eğitim kümesinde öğrenip teste yalnızca transform uygulayın.'),
'impute':('Eksik değer','Eksik değerleri tamamlama adımı ayrım sınırını aşıyor.','Doldurma değerlerini yalnızca eğitim verisinden hesaplayın.'),
'select':('Özellik seçimi','Özellik seçimini test örnekleri de etkileyebilir.','Seçiciyi eğitim kümesinde veya her çapraz doğrulama katında eğitin.'),
'smote':('Yeniden örnekleme','Örnekleme eğitim ve test ayrımından önce yapılmış olabilir.','Yeniden örneklemeyi her katın eğitim bölümünde yapın.'),
'overlap':('Örtüşme','Eğitimdeki kayıtlar değerlendirmede tekrar kullanılıyor olabilir.','Kayıt kimliklerini kontrol edip birbirinden bağımsız kümeler oluşturun.'),
'time':('Gelecek bilgisi','İleri tarihteki bir değer özelliğe taşınıyor olabilir.','Tahmin anında bilinen değerlerle geçmişe dönük özellik üretin.'),
'group':('Grup ayrımı','Aynı kişiye ait birden fazla satır rastgele bölünmüş olabilir.','Kişi kimliğiyle GroupShuffleSplit veya GroupKFold kullanın.'),
'tune':('Testle seçim','Test puanı model seçimini etkiliyor olabilir.','Seçimi doğrulama kümesinde yapın, testi son değerlendirmeye ayırın.')}
from .onceki import analyze as old
from .izle import trace
RULES.update({
    "aggregate":("Grup istatistiği","Bölme öncesinde hesaplanan grup özeti, test satırlarından bilgi taşıyabilir.","Grup özetlerini eğitimde hesaplayın. Zaman sıralı veride yalnız bilinen geçmişi kullanın."),
    "encode":("Kategorik kodlama","Test kategorileri dönüşümü etkileyebilir.","Kodlayıcıyı eğitimde öğrenin. Bilinmeyen kategorileri yönetip sütunları eğitimle hizalayın."),
    "text":("Metin dönüşümü","Sözlük veya kelime ağırlıkları test metinlerini kullanıyor olabilir.","Vektörleştiriciyi yalnız eğitim metinlerinde eğitin."),
    "pipeline":("Birleşik dönüşüm","Birleşik dönüştürücü ayrımdan önce öğreniyor olabilir.","Önce ayırın, tüm zinciri yalnızca eğitim verisine fit edin.")})
def analyze(src):
    validation_scores=set()
    additional=trace(src,validation_scores)
    found=(set(map(tuple,old(src)))-validation_scores)|additional
    return [list(p) for p in sorted(found)]

def facts(src,pairs):
    lines=src.splitlines()
    return [dict(line=n,kind=k,quote=lines[n-1],title=RULES[k][0],why=RULES[k][1],fix=RULES[k][2]) for n,k in pairs]
