r"""AstroGuard | 2. üye | Karar ağacı, rassal orman ve özellik önemi.

Proje klasöründe PowerShell komutu
    .\.venv\Scripts\python.exe .\kisi2_agaclar.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")  # Grafikleri pencere açmadan PNG olarak kaydet.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Memory
from sklearn import config_context
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from threadpoolctl import threadpool_limits

from veri_hazirla import on_isleyici_olustur, veriyi_getir


KOK = Path(__file__).resolve().parent
GRAFIKLER = KOK / "grafikler"
SONUCLAR = KOK / "sonuclar"
TOHUM = 42
ESIK = 0.50


def donustur(on_isleyici, X):
    """Yalnızca eğitim katında öğrenilmiş dönüşümü uygula."""
    return on_isleyici.transform(X)


class AgacHatti(Pipeline):
    """Aynı katın maliyetli KNN dönüşümünü her aday için tekrarlama."""

    def predict(self, X):
        # Pipeline.memory eğitim dönüşümünü saklar. Burada doğrulama için de
        # hem eğitilmiş ön işleyici hem X aynıysa önceki sonucu kullanıyoruz.
        if self.memory is None:
            return super().predict(X)
        hazir_X = self.memory.cache(donustur)(self.named_steps["prep"], X)
        return self.named_steps["model"].predict(hazir_X)


def egit(X_train, y_train, model, parametreler, bellek):
    # Ön işleyici her katta yalnızca o katın eğitim örneklerine göre öğrenilir.
    hat = AgacHatti([
        ("prep", on_isleyici_olustur(X_train)),
        ("model", model),
    ], memory=bellek)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=TOHUM)
    arama = GridSearchCV(
        hat, param_grid=parametreler, scoring="f1", cv=cv, refit=True,
        n_jobs=1, verbose=2, error_score="raise",
    )
    arama.fit(X_train, y_train)
    return arama


def degerlendir(ad, arama, X_test, y_test):
    """En iyi modeli bir kez test et ve pozitif sınıf olasılığını döndür."""
    olasilik = arama.best_estimator_.predict_proba(X_test)[:, 1]
    tahmin = (olasilik >= ESIK).astype(int)
    matris = confusion_matrix(y_test, tahmin, labels=[0, 1])
    tn, fp, fn, tp = matris.ravel()
    ayarlar = {k.split("__")[-1]: v for k, v in arama.best_params_.items()}
    print(f"\n{ad} | En iyi parametreler: {ayarlar}")
    print(f"5 katlı doğrulama ortalama F1: {arama.best_score_:.4f}")
    print("Confusion Matrix (satır: gerçek 0/1, sütun: tahmin 0/1)")
    print(matris)
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    metrikler = {
        "Model": ad,
        "Accuracy": accuracy_score(y_test, tahmin),
        "Precision": precision_score(y_test, tahmin, zero_division=0),
        "Recall": recall_score(y_test, tahmin, zero_division=0),
        "F1": f1_score(y_test, tahmin, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, olasilik),
    }
    return olasilik, metrikler


def ozellik_adlari(hat):
    # OneHotEncoder'ın ürettiği her sütunu doğru sırada al.
    adlar = hat.named_steps["prep"].get_feature_names_out()
    return [ad.split("__", 1)[-1] for ad in adlar]


def agac_ciz(hat):
    """İlk üç seviyeyi çiz. Eşikleri yalnızca grafikte özgün ölçeğe çevir."""
    model = hat.named_steps["model"]
    agac = model.tree_
    adlar = ozellik_adlari(hat)
    olcek = hat.named_steps["prep"].named_transformers_["num"].named_steps["scaler"]

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.06, top=0.84)
    fig.text(0.04, 0.91, "Karar ağacının ilk üç seviyesi", fontsize=21,
             weight="bold", color="#142D46")
    fig.text(0.04, 0.855, "Koşul sağlanıyorsa sola, sağlanmıyorsa sağa gidilir. "
             "Sayısal eşikler verinin özgün birimlerindedir.", fontsize=11, color="#43596C")
    # Kök 0. derinliktedir. 0, 1 ve 2 toplam üç seviyedir.
    etiketler = plot_tree(model, max_depth=2, feature_names=adlar, node_ids=True,
                          label="none", impurity=False, rounded=True, fontsize=12, ax=ax)
    for etiket in etiketler:
        metin = etiket.get_text().strip()
        if metin in ("True", "False"):
            etiket.set_text("Evet  " if metin == "True" else "  Hayır")
        elif metin.startswith("#"):
            # plot_tree'nin gösterdiği düğüm numarasıyla eşik ve örnek sayısını bul.
            dugum = int(metin.splitlines()[0][1:])
            sutun = agac.feature[dugum]
            if sutun >= 0:
                esik = agac.threshold[dugum]
                if sutun < len(olcek.scale_):  # Sadece sayısal sütunlar ölçeklendi.
                    esik = esik * olcek.scale_[sutun] + olcek.mean_[sutun]
                kural = f"{adlar[sutun]} ≤ {esik:.5g}".replace(".", ",")
                if dugum == 0:
                    print(f"{kural.replace('≤', '<=')} ise ilk ayrımda sola, aksi halde sağa gidilir.")
                renk = "#DEF2F2"
            else:
                kural = "PHA" if agac.value[dugum, 0].argmax() == 1 else "PHA değil"
                renk = "#FCE7C6"
            etiket.set_text(f"{kural}\n{agac.n_node_samples[dugum]} örnek")
            etiket.set_bbox(dict(boxstyle="round,pad=0.6", fc=renk, ec="#688093"))
        elif "..." in metin:
            etiket.set_text("…")
            etiket.set_bbox(dict(boxstyle="round,pad=0.3", fc="#EEF3F7", ec="#CBD5DF"))
        etiket.set_color("#142D46")
    fig.text(0.04, 0.035, "Üç nokta, dalın sonraki seviyelerde devam ettiğini gösterir.",
             fontsize=10, color="#43596C")
    fig.savefig(GRAFIKLER / "karar_agaci.png", dpi=300)
    plt.close(fig)


def onem_ciz(hat):
    onem = pd.Series(hat.named_steps["model"].feature_importances_,
                     index=ozellik_adlari(hat)).sort_values(ascending=False)
    print("En önemli beş özellik:", ", ".join(onem.head(5).index))
    isimler = {
        "q": "Enberi uzaklığı (q)", "H": "Mutlak parlaklık (H)",
        "e": "Eksantriklik (e)", "i": "Yörünge eğikliği (i)",
        "diameter": "Çap (diameter)", "albedo": "Yansıtma oranı (albedo)",
        "a": "Yarı büyük eksen (a)", "om": "Çıkış düğümü boylamı (om)",
        "w": "Enberi argümanı (w)", "ma": "Ortalama anomali (ma)",
        "ad": "Enöte uzaklığı (ad)", "n": "Ortalama hareket (n)",
        "per": "Yörünge dönemi (per)",
    }
    adlar = [isimler.get(ad, ad.replace("class_", "Sınıf • ")) for ad in onem.index]
    yuzde = 100 * onem.to_numpy()
    fig, ax = plt.subplots(figsize=(11, max(6, 2 + len(adlar) * 0.36)))
    fig.subplots_adjust(left=0.3, right=0.97, top=0.83, bottom=0.08)
    fig.text(0.04, 0.91, "Rassal ormanda özellik önemi", fontsize=21,
             weight="bold", color="#142D46")
    fig.text(0.04, 0.858, "Her çubuk, özelliğin toplam safsızlık azalmasındaki payını gösterir.",
             fontsize=11, color="#43596C")
    cubuklar = ax.barh(adlar, yuzde, height=0.67, color="#0B7975")
    ax.invert_yaxis()
    ax.bar_label(cubuklar, labels=[f"%{v:.2f}".replace(".", ",") for v in yuzde],
                 padding=5, fontsize=10, color="#142D46")
    ax.set_xlim(0, max(1, yuzde.max() * 1.2))
    ax.margins(y=0.01)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9, labelsize=10, colors="#142D46")
    ax.set_xticks([])
    fig.savefig(GRAFIKLER / "ozellik_onemi.png", dpi=300)
    plt.close(fig)


def csv_kaydet(y_test, agac_prob, orman_prob):
    # Etiketleri NumPy dizisi olarak yaz, ortak test sırasını koru.
    tablo = pd.DataFrame({
        "y_true": y_test.to_numpy(),
        "DecisionTree_prob": agac_prob,
        "RandomForest_prob": orman_prob,
    })
    yol = SONUCLAR / "kisi2_olasiliklar.csv"
    tablo.to_csv(yol, index=False)
    print(f"\n{yol.name} kaydedildi ({len(tablo)} satır).")
    # Diğer üyelerin dosyaları varsa sadece y_true sıralarını karşılaştır.
    for kisi in (1, 3):
        diger = SONUCLAR / f"kisi{kisi}_olasiliklar.csv"
        if diger.is_file():
            try:
                etiket = pd.read_csv(diger, usecols=["y_true"])["y_true"]
            except (OSError, ValueError):
                print(f"UYARI: {diger.name} dosyasının y_true sütunu okunamadı.")
                continue
            if np.array_equal(etiket.to_numpy(), tablo["y_true"].to_numpy()):
                print(f"{diger.name} ile y_true sırası aynı.")
            else:
                print(f"UYARI: {diger.name} ile y_true sırası farklı. Göndermeden önce kontrol et.")


def main():
    X_train, X_test, y_train, y_test = veriyi_getir(KOK / "veri" / "neo_asteroids.csv")
    print(f"Eğitim: {len(X_train)} | Test: {len(X_test)}", flush=True)
    if len(X_test) != 8654:
        print("UYARI: Proje planında 8654 test satırı bekleniyor. Veri sürümünü kontrol et.")
    GRAFIKLER.mkdir(exist_ok=True)
    SONUCLAR.mkdir(exist_ok=True)

    # Geçici dosyalar proje dışında tutulur ve çalışma sonunda silinir.
    with TemporaryDirectory(prefix="astroguard_") as gecici:
        bellek = Memory(gecici, verbose=0)
        print("\n1/3 Karar ağacı eğitiliyor. İlk beş deneme uzun sürebilir.", flush=True)
        # max_depth ağacın derinliğini sınırlar. ccp_alpha büyüdükçe budama artar.
        agac = egit(
            X_train, y_train,
            DecisionTreeClassifier(criterion="gini", class_weight="balanced",
                                   random_state=TOHUM),
            {"model__max_depth": list(range(3, 11)),
             "model__ccp_alpha": [0.0, 0.0001, 0.0005, 0.001]},
            bellek,
        )

        print("\n2/3 Rassal orman eğitiliyor (her adayda 300 ağaç).", flush=True)
        # min_samples_leaf, her yaprakta bulunması gereken en az örnek sayısıdır.
        orman = egit(
            X_train, y_train,
            RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                   class_weight="balanced", random_state=TOHUM, n_jobs=-1),
            {"model__max_depth": [8, 16, None], "model__min_samples_leaf": [1, 5]},
            bellek,
        )

        print(f"\n3/3 Test sonuçları | Karar eşiği = {ESIK:.2f}", flush=True)
        agac_prob, satir1 = degerlendir("DecisionTree", agac, X_test, y_test)
        orman_prob, satir2 = degerlendir("RandomForest", orman, X_test, y_test)
        print("\n" + pd.DataFrame([satir1, satir2]).to_string(index=False, float_format="%.4f"))
        csv_kaydet(y_test, agac_prob, orman_prob)
        agac_ciz(agac.best_estimator_)
        onem_ciz(orman.best_estimator_)
        print("\nGrafikler kaydedildi: grafikler/karar_agaci.png ve grafikler/ozellik_onemi.png")


if __name__ == "__main__":
    # KNN uzaklıklarını küçük bloklarla hesapla. Bellek kullanımını sınırlar.
    with config_context(working_memory=64), threadpool_limits(limits=2, user_api="blas"):
        main()
