"""Yerel kaynak denetimi ve isteğe bağlı model isteği için yardımcılar."""
import ast
import json
import urllib.request

NEMOTRON = "nvidia/nemotron-3.5-lightning-30b-a3b"

class ReportError(ValueError):
    pass

def source_lines(source):
    if not isinstance(source,str) or not source.strip() or len(source)>6000:
        raise ValueError("1–6.000 karakterlik Python kodu gir.")
    lines = source.splitlines()
    if len(lines)>160:
        raise ValueError("Bir incelemede en fazla 160 satır gönderilebilir.")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"Python sözdizimini kontrol et. Satır {exc.lineno}: {exc.msg}") from exc
    if not tree.body:
        raise ValueError("Dosyada incelenecek Python ifadesi bulunamadı.")
    return lines

def request_json(open_url, url, headers, payload, timeout):
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers=headers)
    with open_url(req,timeout=timeout) as response:
        raw=response.read(250001)
    if len(raw)>250000:
        raise ReportError("Servis yanıtının boyutu sınırı aştı.")
    try:
        return json.loads(raw)
    except (ValueError,UnicodeError):
        raise ReportError("Servis okunabilir JSON göndermedi.") from None
