"""Yedi çeşidi ayırma ve kararsız tahminleri incelemeye gönderme deneyi."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "sonuclar"
TOHUM = 26
ISIMLER = {"BARBUNYA": "Barbunya", "BOMBAY": "Bombay", "CALI": "Çalı",
           "DERMASON": "Dermason", "HOROZ": "Horoz", "SEKER": "Şeker", "SIRA": "Sıra"}


def veri_oku():
    veri = pd.read_csv(KOK / "veri/fasulye.csv")
    if veri.isna().any().any() or set(veri.Class) != set(ISIMLER):
        raise ValueError("Etiketleri ve eksik gözlemleri kontrol edin.")
    tekil = veri.drop_duplicates()
    X = tekil.drop(columns="Class")
    if X.duplicated().any():
        raise ValueError("Aynı ölçüm birden fazla etiket taşıyor.")
    y = tekil.Class.map({ad: i for i, ad in enumerate(ISIMLER)})
    return X, y


def bol(y):
    egitim, test = train_test_split(y.index, test_size=0.20, random_state=TOHUM, stratify=y)
    egitim, dogrulama = train_test_split(
        egitim, test_size=0.25, random_state=TOHUM, stratify=y.loc[egitim]
    )
    return egitim, dogrulama, test


def agaclar(derinlik, tur):
    return XGBClassifier(
        max_depth=derinlik, n_estimators=tur, learning_rate=0.08,
        tree_method="hist", objective="multi:softprob", eval_metric="mlogloss",
        min_child_weight=2, random_state=TOHUM, n_jobs=3
    )


def sec(X, y):
    katlar = StratifiedKFold(n_splits=4, shuffle=True, random_state=TOHUM)
    satirlar = []
    for d in (3, 5):
        for n in (60, 120):
            puan = cross_val_score(agaclar(d, n), X, y, scoring="f1_macro", cv=katlar)
            satirlar.append(dict(derinlik=d, tur=n, ortalama=puan.mean(),
                                 sapma=puan.std(), **{f"kat{i+1}": s for i, s in enumerate(puan)}))
    tablo = pd.DataFrame(satirlar).sort_values("ortalama", ascending=False)
    tablo.to_csv(CIKTI / "arama.csv", index=False)
    return int(tablo.derinlik.iloc[0]), int(tablo.tur.iloc[0])


def esik_tablosu(y, olasilik):
    skor = olasilik.max(axis=1)
    hata = olasilik.argmax(axis=1) != np.asarray(y)
    satirlar = []
    for yuzde in range(100):
        kabul = skor >= yuzde / 100
        adet = int(kabul.sum())
        yanlis = int(hata[kabul].sum())
        satirlar.append(dict(esik=yuzde / 100, otomatik=adet, inceleme=len(y)-adet,
                             yanlis=yanlis, kapsama=adet/len(y),
                             hata_orani=yanlis/adet if adet else np.nan))
    return pd.DataFrame(satirlar)


def esik_sec(tablo, hedef=0.03):
    # Eşit kapsamada ilk (en küçük) eşik. Sıfır kabul varsa oran tanımsızdır.
    uygun = tablo.loc[tablo.hata_orani <= hedef]
    if uygun.empty:
        raise ValueError("Hata hedefini karşılayan eşik yok.")
    return float(uygun.loc[uygun.otomatik.idxmax(), "esik"])


def main():
    CIKTI.mkdir(exist_ok=True)
    X, y = veri_oku()
    eg, dog, test = bol(y)
    eg_X, eg_y = X.loc[eg], y.loc[eg]
    d, n = sec(eg_X, eg_y)
    xgb = agaclar(d, n).fit(eg_X, eg_y)
    tarama = esik_tablosu(y.loc[dog], xgb.predict_proba(X.loc[dog]))
    tarama.to_csv(CIKTI / "dogrulama.csv", index=False)
    esik = esik_sec(tarama)
    print("Doğrulama", tarama.loc[tarama.esik == esik].to_string(index=False))

    # Model ve inceleme kuralı artık sabit. Test sonuçları seçime geri beslenmez.
    siniflar = list(ISIMLER.values())
    ayarlar = dict(esik=esik, derinlik=d, tur=n, siniflar=siniflar,
                   ozellikler=X.columns.tolist(), bolumler=list(map(len, (eg, dog, test))))
    (CIKTI / "ayarlar.json").write_text(
        json.dumps(ayarlar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    xgb.save_model(CIKTI / "model.ubj")
    test_X, test_y = X.loc[test], y.loc[test]
    p = xgb.predict_proba(test_X)
    tahmin = p.argmax(axis=1)
    skor = p.max(axis=1)
    iki = ["Area", "AspectRation"]
    modeller = {
        "Çoğunluk": DummyClassifier(strategy="most_frequent"),
        "Karar ağacı": DecisionTreeClassifier(max_depth=5, random_state=TOHUM),
        "Lojistik regresyon": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "Rastgele orman": RandomForestClassifier(n_estimators=180, n_jobs=2, random_state=TOHUM),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=3)),
        "XGBoost (2 ölçüm)": agaclar(d, n),
    }
    sonuclar = []
    for ad, model in modeller.items():
        sutun = iki if ad == "XGBoost (2 ölçüm)" else X.columns
        pred = model.fit(eg_X[sutun], eg_y).predict(test_X[sutun])
        sonuclar.append((ad, accuracy_score(test_y, pred), f1_score(test_y, pred, average="macro")))
    sonuclar.append(("XGBoost", accuracy_score(test_y, tahmin), f1_score(test_y, tahmin, average="macro")))
    tablo = pd.DataFrame(sonuclar, columns=["model", "dogruluk", "makro_f1"])
    tablo.to_csv(CIKTI / "modeller.csv", index=False)
    print(tablo.to_string(index=False))

    matris = pd.DataFrame(confusion_matrix(test_y, tahmin), index=siniflar, columns=siniflar)
    matris.to_csv(CIKTI / "karisiklik.csv", index_label="gercek")
    rapor = pd.DataFrame(
        dict(zip(["kesinlik", "duyarlilik", "f1", "adet"],
                 precision_recall_fscore_support(test_y, tahmin, average=None))), index=siniflar
    )
    rapor["inceleme"] = [int(((test_y == i) & (skor < esik)).sum()) for i in range(7)]
    rapor.to_csv(CIKTI / "siniflar.csv", index_label="cesit")
    print(matris, rapor, sep="\n")

    detay = pd.DataFrame({"satir": test.to_numpy() + 1, "gercek": test_y.to_numpy(),
                          "tahmin": tahmin, "skor": skor.astype(float),
                          "alan": test_X.Area.to_numpy(), "oran": test_X.AspectRation.to_numpy()})
    detay[siniflar] = p
    detay.to_csv(CIKTI / "test.csv", index=False)
    test_X.iloc[:8].to_csv(KOK / "veri/ornek.csv", index=False)
    kural = esik_tablosu(test_y, p)
    kural.to_csv(CIKTI / "test_esikleri.csv", index=False)
    print(kural.loc[kural.esik.isin([0, 0.7, esik, 0.9, 0.95, 0.99])].to_string(index=False))
    print(ayarlar)


if __name__ == "__main__":
    main()

