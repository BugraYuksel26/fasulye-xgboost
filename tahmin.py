"""Komut satırından bir veya birden çok tanenin 16 ölçümünü sınıflandır."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

KOK = Path(__file__).resolve().parent


def tahmin_et(tablo):
    klasor = KOK / "sonuclar"
    bilgi = json.loads((klasor / "ayarlar.json").read_text(encoding="utf-8"))
    alanlar = bilgi["ozellikler"]
    if tablo.empty or sorted(tablo.columns) != sorted(alanlar):
        raise ValueError("Sütunlar veri/ornek.csv ile eşleşmeli ve en az bir satır olmalı.")
    X = tablo[alanlar].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(X.to_numpy()).all() or (X <= 0).any().any():
        raise ValueError("Ölçümler boş bırakılamaz ve pozitif olmalı.")
    if ((X.MajorAxisLength < X.MinorAxisLength) | (X.Area > X.ConvexArea)).any():
        raise ValueError("Eksenlerin ve alanların sırasını kontrol edin.")
    model = XGBClassifier()
    model.load_model(klasor / "model.ubj")
    p = model.predict_proba(X)
    sirali = np.argsort(-p, axis=1)
    isim = np.array(bilgi["siniflar"])
    return pd.DataFrame({
        "tahmin": isim[sirali[:, 0]], "ikinci": isim[sirali[:, 1]],
        "skor": p.max(axis=1).round(5),
        "karar": np.where(p.max(axis=1) < bilgi["esik"], "incele", "otomatik"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dosya", type=Path, nargs="?", default=KOK / "veri/ornek.csv")
    args = parser.parse_args()
    print(tahmin_et(pd.read_csv(args.dosya)).to_string(index=False))
