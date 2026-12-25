"""Kaynak veriden karar tablosuna kadar sayısal tutarlılık kontrolleri."""
import json
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from xgboost import XGBClassifier

from analiz import KOK, CIKTI, bol, esik_sec, esik_tablosu, veri_oku
from tahmin import tahmin_et


class Deney(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = veri_oku()
        cls.eg, cls.dog, cls.test = bol(cls.y)
        cls.ayar = json.loads((CIKTI / "ayarlar.json").read_text(encoding="utf8"))
        cls.model = XGBClassifier()
        cls.model.load_model(CIKTI / "model.ubj")
        cls.p = cls.model.predict_proba(cls.X.loc[cls.test])
        cls.detay = pd.read_csv(CIKTI / "test.csv")

    def test_veri(self):
        ham = pd.read_csv(KOK / "veri/fasulye.csv")
        self.assertEqual(ham.duplicated().sum(), 68)
        self.assertEqual(self.X.shape, (13543, 16))
        self.assertFalse(self.X.duplicated().any())
        self.assertEqual(self.X.columns.tolist(), self.ayar["ozellikler"])

    def test_ayrim(self):
        parcalar = [self.eg, self.dog, self.test]
        self.assertEqual(list(map(len, parcalar)), self.ayar["bolumler"])
        tum = np.concatenate(parcalar)
        self.assertEqual(len(tum), len(set(tum)))
        self.assertEqual(set(tum), set(self.X.index))
        for parca in parcalar:
            self.assertEqual(self.y.loc[parca].nunique(), 7)

    def test_olasiliklar(self):
        np.testing.assert_allclose(self.p.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(self.p, self.detay[self.ayar["siniflar"]], atol=1e-6)
        np.testing.assert_array_equal(self.p.argmax(axis=1), self.detay.tahmin)
        np.testing.assert_array_equal(self.test + 1, self.detay.satir)
        np.testing.assert_array_equal(self.y.loc[self.test], self.detay.gercek)

    def test_model_secimi(self):
        arama = pd.read_csv(CIKTI / "arama.csv")
        katlar = arama[["kat1","kat2","kat3","kat4"]]
        np.testing.assert_allclose(katlar.mean(axis=1), arama.ortalama)
        en_iyi = arama.loc[arama.ortalama.idxmax()]
        self.assertEqual(en_iyi.tur, self.ayar["tur"])
        self.assertEqual(en_iyi.derinlik, self.ayar["derinlik"])

    def test_dogrulama_kurali(self):
        p = self.model.predict_proba(self.X.loc[self.dog])
        tablo = esik_tablosu(self.y.loc[self.dog], p)
        self.assertEqual(esik_sec(tablo), self.ayar["esik"])
        pd.testing.assert_frame_equal(tablo, pd.read_csv(CIKTI / "dogrulama.csv"))

    def test_sinir(self):
        p = np.array([[.78,.22],[.77,.23]])
        tablo = esik_tablosu([0,1], p)
        self.assertEqual(tablo.iloc[78].otomatik, 1)
        self.assertTrue(np.isnan(tablo.iloc[79].hata_orani))
        self.assertEqual(esik_sec(tablo), .78)
        with self.assertRaises(ValueError):
            esik_sec(esik_tablosu([1,1],p))

    def test_hatalar(self):
        y, t = self.detay.gercek, self.detay.tahmin
        mat = pd.read_csv(CIKTI / "karisiklik.csv", index_col=0)
        np.testing.assert_array_equal(confusion_matrix(y,t), mat.values)
        self.assertEqual((y!=t).sum(),191)
        rapor = pd.read_csv(CIKTI / "modeller.csv").set_index("model").loc["XGBoost"]
        self.assertAlmostEqual(rapor.makro_f1, f1_score(y,t,average="macro"))
        self.assertAlmostEqual(rapor.dogruluk, (t==y).mean())
        pd.testing.assert_frame_equal(esik_tablosu(y, self.p), pd.read_csv(CIKTI / "test_esikleri.csv"))

    def test_yayin(self):
        for kaynak, sayfa in [("inceleme.html", "index.html"), ("rapor.pdf", "rapor.pdf")]:
            with self.subTest(dosya=kaynak):
                self.assertEqual((KOK / kaynak).read_bytes(), (KOK / "docs" / sayfa).read_bytes())

    def test_panel(self):
        html = (KOK / "inceleme.html").read_text(encoding="utf8")
        veri = json.loads(html.split('id="veri">')[1].split("</script>")[0])
        self.assertEqual(veri["ad"], self.ayar["siniflar"])
        self.assertEqual(veri["esik"], round(100*self.ayar["esik"]))
        np.testing.assert_allclose(veri["kayit"], self.detay.to_numpy(), atol=1e-7)

    def test_ornek(self):
        veri = pd.read_csv(KOK / "veri/ornek.csv")
        sonuc = tahmin_et(veri)
        np.testing.assert_allclose(sonuc.skor, self.p[:8].max(axis=1), atol=1e-5)
        pd.testing.assert_frame_equal(sonuc, tahmin_et(veri.iloc[:,::-1]))

    def test_gecersiz_girdi(self):
        veri = pd.read_csv(KOK / "veri/ornek.csv")
        for hatali in [veri.drop(columns="Area"), veri.assign(Area=-10),
                       veri.assign(Area=np.nan), veri.assign(MinorAxisLength=1e6)]:
            with self.assertRaises(ValueError):
                tahmin_et(hatali)


if __name__ == "__main__":
    unittest.main()
