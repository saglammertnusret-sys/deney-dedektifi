import hashlib
from pathlib import Path
EXPECTED='31ee259b6ffd99749bfe4164cd20536c28a6586cfdd18dc91ed4ab7074e01df5'
def kaynak_kontrol():
    if hashlib.sha256(Path('egitim/kaynaklar.json').read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('Kaynak listesi değişti')

