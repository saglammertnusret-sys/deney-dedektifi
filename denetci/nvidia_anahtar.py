"""Nemotron anahtarını Windows'un kullanıcıya ait kimlik bilgisi kasasında tutar."""
import ctypes
import getpass
import os
import sys
from functools import cache


WINDOWS = sys.platform == "win32"
TARGET = "DeneyDedektifi/NVIDIA"
CRED_TYPE_GENERIC = 1
CRED_PERSIST_LOCAL_MACHINE = 2  # Aynı bilgisayarda, aynı Windows kullanıcısının sonraki oturumları.
ERROR_NOT_FOUND = 1168


class Credential(ctypes.Structure):
    # WinCred CREDENTIALW. FILETIME iki DWORD'dan, Attributes ise bir işaretçiden oluşur.
    _fields_ = [
        ("Flags", ctypes.c_uint32), ("Type", ctypes.c_uint32),
        ("TargetName", ctypes.c_wchar_p), ("Comment", ctypes.c_wchar_p),
        ("LastWritten", ctypes.c_uint32 * 2), ("CredentialBlobSize", ctypes.c_uint32),
        ("CredentialBlob", ctypes.c_void_p), ("Persist", ctypes.c_uint32),
        ("AttributeCount", ctypes.c_uint32), ("Attributes", ctypes.c_void_p),
        ("TargetAlias", ctypes.c_wchar_p), ("UserName", ctypes.c_wchar_p),
    ]


@cache
def _vault():
    dll = ctypes.WinDLL("Advapi32.dll", use_last_error=True)
    pointer = ctypes.POINTER(Credential)
    dll.CredReadW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(pointer)]
    dll.CredReadW.restype = ctypes.c_int
    dll.CredWriteW.argtypes = [pointer, ctypes.c_uint32]
    dll.CredWriteW.restype = ctypes.c_int
    dll.CredFree.argtypes = [ctypes.c_void_p]
    dll.CredFree.restype = None
    return dll


def read_saved():
    dll = _vault()
    record = ctypes.POINTER(Credential)()
    if not dll.CredReadW(TARGET, CRED_TYPE_GENERIC, 0, ctypes.byref(record)):
        code = ctypes.get_last_error()
        if code == ERROR_NOT_FOUND:
            return ""
        raise OSError(f"Windows Kimlik Bilgileri Yöneticisi okunamadı (Windows hata kodu {code}).")
    try:
        size = record.contents.CredentialBlobSize
        if not size:
            return ""
        try:
            return ctypes.string_at(record.contents.CredentialBlob, size).decode("utf-16-le")
        except UnicodeError:
            raise ValueError("Kayıt okunamadı. Nemotron_ile_Ac.cmd --anahtari-yenile ile yeni anahtar gir.") from None
    finally:
        dll.CredFree(record)


def write_saved(key):
    if not key or len(key) > 1280 or not all(33 <= ord(ch) <= 126 for ch in key):
        raise ValueError("Geçerli bir API anahtarı gir. Boşluk ve satır sonu içermemeli.")
    blob = ctypes.create_string_buffer(key.encode("utf-16-le"))
    record = Credential(Type=CRED_TYPE_GENERIC, TargetName=TARGET, UserName="NVIDIA",
                        CredentialBlobSize=ctypes.sizeof(blob)-1, CredentialBlob=ctypes.cast(blob, ctypes.c_void_p),
                        Persist=CRED_PERSIST_LOCAL_MACHINE)
    try:
        if not _vault().CredWriteW(ctypes.byref(record), 0):
            code = ctypes.get_last_error()
            raise OSError(f"Windows Kimlik Bilgileri Yöneticisi kayıt yapamadı (Windows hata kodu {code}).")
    finally:
        ctypes.memset(blob, 0, ctypes.sizeof(blob))


def api_key():
    """Normal araştırma ve değerlendirme komutlarında açıkça verilen ortam ayarı önceliklidir."""
    value = os.environ.get("NVIDIA_API_KEY", "").strip()
    return read_saved() if WINDOWS and not value else value


def prepare_nemotron(renew=False):
    """Özel başlatıcı ilk açılışta kaydeder, sonraki açılışlarda kasayı kullanır."""
    if not WINDOWS:
        if renew or not api_key():
            raise ValueError("Bu sistemde araştırma sunucusu için NVIDIA_API_KEY ortam değişkenini ayarla.")
        return
    if renew or not read_saved():
        if not sys.stdin.isatty():
            raise ValueError("İlk kaydı yapmak için Nemotron_ile_Ac.cmd dosyasını kendi Windows oturumunda aç.")
        key = getpass.getpass("NVIDIA API anahtarını yapıştır ve Enter'a bas (giriş gizlidir): ").strip()
        write_saved(key)
        print("Anahtar Windows Kimlik Bilgileri Yöneticisi'ne kaydedildi.", flush=True)
    # Bu başlatıcıda eski bir PowerShell değişkeni yeni kasa kaydını gölgelememeli.
    os.environ.pop("NVIDIA_API_KEY", None)
