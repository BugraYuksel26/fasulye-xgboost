"""Test tablosunu çevrimdışı kullanılabilen HTML sayfasına göm."""
from pathlib import Path
import json

import pandas as pd

KOK = Path(__file__).resolve().parent


def guncelle():
    klasor = KOK / "sonuclar"
    ayar = json.loads((klasor / "ayarlar.json").read_text(encoding="utf-8"))
    tablo = pd.read_csv(klasor / "test.csv")
    veri = dict(ad=ayar["siniflar"], esik=round(100 * ayar["esik"]),
                kayit=tablo.to_numpy().tolist())
    yol = KOK / "inceleme.html"
    metin = yol.read_text(encoding="utf-8")
    bas = '<script type="application/json" id="veri">'
    once, kalan = metin.split(bas, 1)
    _, sonra = kalan.split("</script>", 1)
    json_metin = json.dumps(veri, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    yol.write_text(once + bas + json_metin + "</script>" + sonra, encoding="utf-8")
    (KOK / "docs" / "index.html").write_bytes(yol.read_bytes())


if __name__ == "__main__":
    guncelle()
