r"""AstroGuard | 2. üye | Karar ağacı, rassal orman ve özellik önemi.

Proje klasöründe PowerShell komutu:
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
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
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

    def predict(self, X, **params):
        if self.memory is None or params:
            return super().predict(X, **params)
        hazir_X = self.memory.cache(donustur)(self.named_steps["prep"], X)
        return self.named_steps["model"].predict(hazir_X)

    def predict_proba(self, X, **params):
        if self.memory is None or params:
            return super().predict_proba(X, **params)
        hazir_X = self.memory.cache(donustur)(self.named_steps["prep"], X)
        return self.named_steps["model"].predict_proba(hazir_X)


def egit(X_train, y_train, model, parametreler, bellek):
    # Ön işleyici her katta yalnızca o katın eğitim örneklerine göre öğrenilir.
    hat = AgacHatti([
        ("prep", on_isleyici_olustur(X_train)),
        ("model", model),
    ], memory=bellek)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=TOHUM)
    arama = GridSearchCV(
        hat,
        param_grid=parametreler,
        scoring="f1",
        cv=cv,
        refit=True,
        return_train_score=True,
        n_jobs=1,
        verbose=2,
        error_score="raise",
    )
    arama.fit(X_train, y_train)
    return arama


def degerlendir(ad, arama, X_test, y_test):
    """En iyi modeli bir kez test et ve olasılık, tahmin, metrik döndür."""
    olasilik = arama.best_estimator_.predict_proba(X_test)[:, 1]
    tahmin = (olasilik >= ESIK).astype(int)
    matris = confusion_matrix(y_test, tahmin, labels=[0, 1])
    tn, fp, fn, tp = matris.ravel()
    ayarlar = {k.split("__")[-1]: v for k, v in arama.best_params_.items()}
    egitim_f1 = arama.cv_results_["mean_train_score"][arama.best_index_]

    print(f"\n=== {ad} | En iyi parametreler: {ayarlar} ===")
    print(f"5 katlı CV ortalama Eğitim F1: {egitim_f1:.4f} | Doğrulama F1: {arama.best_score_:.4f}")
    print("Confusion Matrix (satır: gerçek 0/1, sütun: tahmin 0/1)")
    print(matris)
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(classification_report(
        y_test, tahmin, target_names=["Tehlikesiz", "PHA"], zero_division=0
    ))

    metrikler = {
        "Model": ad,
        "Accuracy": accuracy_score(y_test, tahmin),
        "Precision": precision_score(y_test, tahmin, zero_division=0),
        "Recall": recall_score(y_test, tahmin, zero_division=0),
        "F1": f1_score(y_test, tahmin, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, olasilik),
    }
    return olasilik, tahmin, metrikler


def ozellik_adlari(hat):
    # OneHotEncoder'ın ürettiği her sütunu doğru sırada al.
    adlar = hat.named_steps["prep"].get_feature_names_out()
    return [ad.split("__", 1)[-1] for ad in adlar]


def sayisal_olcek_haritasi(prep):
    """ColumnTransformer sırasından bağımsız olarak (mean, scale) eşlemesini bul."""
    ham_adlar = prep.get_feature_names_out()
    esleme = {}
    num_key = next((k for k in ("num", "sayi") if k in prep.named_transformers_), None)
    if num_key is None:
        return esleme

    donusturucu = prep.named_transformers_[num_key]
    if not hasattr(donusturucu, "named_steps"):
        return esleme

    adimlar = donusturucu.named_steps
    olcek = adimlar.get("scaler") or adimlar.get("standardscaler")
    if olcek is None or not hasattr(olcek, "scale_") or not hasattr(olcek, "mean_"):
        return esleme

    sayisal_indeksler = [i for i, ad in enumerate(ham_adlar) if ad.startswith(f"{num_key}__")]
    for sira, sutun_idx in enumerate(sayisal_indeksler):
        if sira < len(olcek.scale_):
            esleme[sutun_idx] = (olcek.mean_[sira], olcek.scale_[sira])
    return esleme


def kok_gini_yazdir(hat):
    """Kök düğüm Gini safsızlığını ve ilk bölmenin Gini kazancını yazdır."""
    agac = hat.named_steps["model"].tree_
    adlar = ozellik_adlari(hat)
    kok_gini = agac.impurity[0]
    sol, sag = agac.children_left[0], agac.children_right[0]

    ozellik = adlar[agac.feature[0]] if sol != -1 else "yaprak"
    print(f"\nKök düğüm ({ozellik}) Gini: {kok_gini:.4f}")
    if sol != -1 and sag != -1:
        n_kok = agac.weighted_n_node_samples[0]
        n_sol = agac.weighted_n_node_samples[sol]
        n_sag = agac.weighted_n_node_samples[sag]
        if n_kok > 0:
            cocuk_gini = (n_sol / n_kok) * agac.impurity[sol] + (n_sag / n_kok) * agac.impurity[sag]
            print(
                f"Çocuk ağırlıklı Gini: {cocuk_gini:.4f} | "
                f"Gini kazancı: {kok_gini - cocuk_gini:.4f} (class_weight='balanced' ağırlıklı)"
            )


def agac_ciz(hat):
    """İlk üç seviyeyi çiz. Eşikleri yalnızca grafikte özgün ölçeğe çevir."""
    model = hat.named_steps["model"]
    agac = model.tree_
    adlar = ozellik_adlari(hat)
    olcek_haritasi = sayisal_olcek_haritasi(hat.named_steps["prep"])

    fig, ax = plt.subplots(figsize=(13, 7))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.06, top=0.84)
    fig.text(0.04, 0.91, "Karar ağacının ilk üç seviyesi", fontsize=21,
             weight="bold", color="#142D46")
    fig.text(0.04, 0.855, "Koşul sağlanıyorsa sola, sağlanmıyorsa sağa gidilir. "
             "Sayısal eşikler verinin özgün birimlerindedir.", fontsize=11, color="#43596C")

    etiketler = plot_tree(
        model, max_depth=2, feature_names=adlar, node_ids=True,
        label="none", impurity=False, rounded=True, fontsize=12, ax=ax,
    )
    for etiket in etiketler:
        metin = etiket.get_text().strip()
        if metin in ("True", "False"):
            etiket.set_text("Evet  " if metin == "True" else "  Hayır")
        elif metin.startswith("#"):
            dugum = int(metin.splitlines()[0][1:])
            sutun = agac.feature[dugum]
            if sutun >= 0:
                esik = agac.threshold[dugum]
                if sutun in olcek_haritasi:
                    ort, sapma = olcek_haritasi[sutun]
                    esik = esik * sapma + ort
                esik_metin = f"{esik:.5g}".replace(".", ",")
                kural = f"{adlar[sutun]} ≤ {esik_metin}"
                if dugum == 0:
                    print(f"{adlar[sutun]} <= {esik:.5g} ise ilk ayrımda sola, aksi halde sağa gidilir.")
                renk = "#DEF2F2"
            else:
                degerler = agac.value[dugum, 0]
                toplam = degerler.sum()
                oran = degerler[1] / toplam if toplam > 0 else 0.0
                sinif = "PHA" if degerler.argmax() == 1 else "PHA değil"
                oran_metin = f"{oran:.2f}".replace(".", ",")
                kural = f"{sinif} (p={oran_metin})"
                renk = "#FCE7C6"
            etiket.set_text(f"{kural}\n{agac.n_node_samples[dugum]} örnek")
            etiket.set_bbox(dict(boxstyle="round,pad=0.6", fc=renk, ec="#688093"))
        elif "..." in metin:
            etiket.set_text("…")
            etiket.set_bbox(dict(boxstyle="round,pad=0.3", fc="#EEF3F7", ec="#CBD5DF"))
        etiket.set_color("#142D46")

    fig.text(0.04, 0.035, "Üç nokta, dalın sonraki seviyelerde devam ettiğini gösterir. "
             "Yaprak olasılıkları class_weight='balanced' ağırlıklıdır.",
             fontsize=10, color="#43596C")
    fig.savefig(GRAFIKLER / "karar_agaci.png", dpi=300)
    plt.close(fig)


def derinlik_analizi_ciz(arama):
    """max_depth ve ccp_alpha için Eğitim vs. 5 Katlı CV F1 eğrilerini çiz."""
    sonuclar = pd.DataFrame(arama.cv_results_)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    alt_derinlik = sonuclar[sonuclar["param_model__ccp_alpha"] == 0.0].copy()
    if not alt_derinlik.empty:
        alt_derinlik["derinlik"] = alt_derinlik["param_model__max_depth"].astype(int)
        alt_derinlik = alt_derinlik.sort_values("derinlik")
        ax1.plot(
            alt_derinlik["derinlik"], alt_derinlik["mean_train_score"],
            marker="o", linewidth=2, color="#4e79a7", label="Eğitim F1",
        )
        ax1.plot(
            alt_derinlik["derinlik"], alt_derinlik["mean_test_score"],
            marker="o", linewidth=2, color="#e15759", label="5 Katlı CV F1",
        )
        en_iyi_satir = alt_derinlik.loc[alt_derinlik["mean_test_score"].idxmax()]
        ax1.axvline(
            en_iyi_satir["derinlik"], color="#0B7975", linestyle="--",
            label=f"En iyi derinlik ({int(en_iyi_satir['derinlik'])})",
        )
        ax1.set_title("Karar Ağacı: max_depth (ccp_alpha = 0.0)")
        ax1.set_xlabel("max_depth")
        ax1.set_ylabel("F1 Skoru")
        ax1.set_xticks(alt_derinlik["derinlik"])
        ax1.legend()
        ax1.grid(alpha=0.3)

    en_iyi_derinlik = arama.best_params_["model__max_depth"]
    alt_budama = sonuclar[sonuclar["param_model__max_depth"] == en_iyi_derinlik].copy()
    if not alt_budama.empty:
        alt_budama["alfa"] = alt_budama["param_model__ccp_alpha"].astype(float)
        alt_budama = alt_budama.sort_values("alfa")
        konum = np.arange(len(alt_budama))
        ax2.plot(
            konum, alt_budama["mean_train_score"],
            marker="o", linewidth=2, color="#4e79a7", label="Eğitim F1",
        )
        ax2.plot(
            konum, alt_budama["mean_test_score"],
            marker="o", linewidth=2, color="#e15759", label="5 Katlı CV F1",
        )
        en_iyi_alfa = arama.best_params_["model__ccp_alpha"]
        eslesen = np.where(np.isclose(alt_budama["alfa"].values, en_iyi_alfa))[0]
        if len(eslesen) > 0:
            ax2.axvline(
                int(eslesen[0]), color="#0B7975", linestyle="--",
                label=f"Seçilen ({en_iyi_alfa:g})",
            )
        ax2.set_title(f"Karar Ağacı: ccp_alpha Budaması (max_depth = {en_iyi_derinlik})")
        ax2.set_xlabel("ccp_alpha")
        ax2.set_ylabel("F1 Skoru")
        ax2.set_xticks(konum)
        ax2.set_xticklabels([f"{v:g}" for v in alt_budama["alfa"]])
        ax2.legend()
        ax2.grid(alpha=0.3)

    plt.suptitle("Karar Ağacı Aşırı Öğrenme ve Budama Analizi", fontsize=13)
    plt.tight_layout()
    fig.savefig(GRAFIKLER / "agac_derinlik_analizi.png", dpi=300)
    plt.close(fig)


def karmasiklik_matrisleri_ciz(y_test, sonuclar):
    fig, axes = plt.subplots(1, len(sonuclar), figsize=(5.5 * len(sonuclar), 4.5))
    if len(sonuclar) == 1:
        axes = [axes]
    for ax, (ad, tahmin) in zip(axes, sonuclar):
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            tahmin,
            display_labels=["Tehlikesiz", "PHA"],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )
        ax.set_title(f"{ad} (Eşik = {ESIK:.2f})")
    plt.suptitle("2. Üye Modelleri - Karmaşıklık Matrisleri", fontsize=13)
    plt.tight_layout()
    fig.savefig(GRAFIKLER / "kisi2_karmasiklik_matrisleri.png", dpi=300)
    plt.close(fig)


def onem_ciz(hat):
    onem = pd.Series(
        hat.named_steps["model"].feature_importances_,
        index=ozellik_adlari(hat),
    ).sort_values(ascending=False)
    print("\nEn önemli beş özellik:", ", ".join(onem.head(5).index))
    print("(Not: a, q, ad, n, per gibi ilişkili yörünge değişkenleri önem skorunu paylaşabilir.)")

    isimler = {
        "q": "Enberi uzaklığı (q)", "H": "Mutlak parlaklık (H)",
        "e": "Eksantriklik (e)", "i": "Yörünge eğikliği (i)",
        "diameter": "Çap (diameter)", "albedo": "Yansıtma oranı (albedo)",
        "a": "Yarı büyük eksen (a)", "om": "Çıkış düğümü boylamı (om)",
        "w": "Enberi argümanı (w)", "ma": "Ortalama anomali (ma)",
        "ad": "Enöte uzaklığı (ad)", "n": "Ortalama hareket (n)",
        "per": "Yörünge dönemi (per)", "per_y": "Yörünge dönemi (per_y)",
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
    ax.bar_label(
        cubuklar,
        labels=[f"%{v:.2f}".replace(".", ",") for v in yuzde],
        padding=5, fontsize=10, color="#142D46",
    )
    ax.set_xlim(0, max(1, yuzde.max() * 1.2))
    ax.margins(y=0.01)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9, labelsize=10, colors="#142D46")
    ax.set_xticks([])
    fig.savefig(GRAFIKLER / "ozellik_onemi.png", dpi=300)
    plt.close(fig)


def cv_sonuc_kaydet(arama, dosya_adi):
    sutunlar = [
        "params", "mean_train_score", "std_train_score",
        "mean_test_score", "std_test_score", "rank_test_score",
    ]
    tablo = pd.DataFrame(arama.cv_results_)[sutunlar].sort_values("rank_test_score")
    tablo.to_csv(SONUCLAR / dosya_adi, index=False)


def csv_kaydet(y_test, agac_prob, orman_prob, ozet_df):
    tablo = pd.DataFrame({
        "y_true": y_test.to_numpy(),
        "DecisionTree_prob": agac_prob,
        "RandomForest_prob": orman_prob,
    })
    yol = SONUCLAR / "kisi2_olasiliklar.csv"
    tablo.to_csv(yol, index=False)
    ozet_df.to_csv(SONUCLAR / "kisi2_ozet_metrikler.csv", index=False)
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
        agac = egit(
            X_train,
            y_train,
            DecisionTreeClassifier(
                criterion="gini", class_weight="balanced", random_state=TOHUM
            ),
            {
                "model__max_depth": list(range(3, 11)),
                "model__ccp_alpha": [0.0, 0.0001, 0.0005, 0.001],
            },
            bellek,
        )

        print("\n2/3 Rassal orman eğitiliyor (her adayda 300 ağaç).", flush=True)
        orman = egit(
            X_train,
            y_train,
            RandomForestClassifier(
                n_estimators=300,
                max_features="sqrt",
                class_weight="balanced",
                random_state=TOHUM,
                n_jobs=-1,
            ),
            {"model__max_depth": [8, 16, None], "model__min_samples_leaf": [1, 5]},
            bellek,
        )

        print(f"\n3/3 Test sonuçları | Karar eşiği = {ESIK:.2f}", flush=True)
        print("(Not: İki modelde de class_weight='balanced' kullanıldığı için olasılıklar yukarı kayabilir.)")
        agac_prob, agac_tahmin, satir1 = degerlendir("DecisionTree", agac, X_test, y_test)
        orman_prob, orman_tahmin, satir2 = degerlendir("RandomForest", orman, X_test, y_test)

        ozet_df = pd.DataFrame([satir1, satir2])
        print("\n" + ozet_df.to_string(index=False, float_format="%.4f"))

        cv_sonuc_kaydet(agac, "kisi2_dt_cv_sonuclari.csv")
        cv_sonuc_kaydet(orman, "kisi2_rf_cv_sonuclari.csv")
        csv_kaydet(y_test, agac_prob, orman_prob, ozet_df)

        kok_gini_yazdir(agac.best_estimator_)
        agac_ciz(agac.best_estimator_)
        derinlik_analizi_ciz(agac)
        onem_ciz(orman.best_estimator_)
        karmasiklik_matrisleri_ciz(
            y_test, [("DecisionTree", agac_tahmin), ("RandomForest", orman_tahmin)]
        )

        print("\nKaydedilen çıktılar:")
        print("- sonuclar/kisi2_olasiliklar.csv")
        print("- sonuclar/kisi2_ozet_metrikler.csv")
        print("- sonuclar/kisi2_dt_cv_sonuclari.csv")
        print("- sonuclar/kisi2_rf_cv_sonuclari.csv")
        print("- grafikler/karar_agaci.png")
        print("- grafikler/agac_derinlik_analizi.png")
        print("- grafikler/ozellik_onemi.png")
        print("- grafikler/kisi2_karmasiklik_matrisleri.png")


if __name__ == "__main__":
    # KNN uzaklıklarını küçük bloklarla hesapla. Bellek kullanımını sınırlar.
    with config_context(working_memory=64), threadpool_limits(limits=2, user_api="blas"):
        main()