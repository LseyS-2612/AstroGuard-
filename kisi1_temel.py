import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay,
)
from veri_hazirla import veriyi_getir, on_isleyici_olustur


def metrikleri_hesapla(y_true, y_pred, y_prob):
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4),
    }


def main():
    os.makedirs("sonuclar", exist_ok=True)
    os.makedirs("grafikler", exist_ok=True)

    veri_yolu = "veri/neo_asteroids.csv"

    # ---------------------------------------------------------
    # ADIM 1: Ham Veri ve Kesifci Veri Analizi (EDA)
    # ---------------------------------------------------------
    print("1. Ham veri seti inceleniyor (EDA)...")
    ham_df = pd.read_csv(veri_yolu, low_memory=False)
    print(f"Ham veri boyutu: {ham_df.shape[0]} satir x {ham_df.shape[1]} sutun\n")

    print("--- Sutun Bilgileri (info) ---")
    ham_df.info()

    eksik_sayisi = ham_df.isna().sum()
    eksik_orani = (eksik_sayisi / len(ham_df)) * 100
    ozet_eda = pd.DataFrame({
        "Veri Tipi": ham_df.dtypes.astype(str),
        "Eksik Sayisi": eksik_sayisi,
        "Eksik Orani (%)": eksik_orani.round(2),
    })
    print("\n--- Eksik Deger Ozeti ---")
    print(ozet_eda.to_string())
    ozet_eda.to_csv("sonuclar/kisi1_eda_ozet.csv")

    yuksek_eksik = eksik_orani[eksik_orani > 60].round(2)
    if not yuksek_eksik.empty:
        print("\n[UYARI] %60 uzeri eksik veri iceren sutunlar (raporda gerekcelendirin):")
        print(yuksek_eksik.to_string())

    print("\n--- Sayisal Ozet Istatistikler (describe) ---")
    print(ham_df.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3).to_string())

    if "pha" in ham_df.columns:
        print(f"\npha sutunundaki eksik (NaN) satir sayisi: {ham_df['pha'].isna().sum()}")

    if "class" in ham_df.columns and "pha" in ham_df.columns:
        temiz_pha = ham_df.dropna(subset=["pha"]).copy()
        temiz_pha["pha_num"] = (
            temiz_pha["pha"].astype(str).str.strip().str.upper() == "Y"
        ).astype(int)
        sinif_bazli = temiz_pha.groupby("class")["pha_num"].agg(
            Toplam="count", PHA_Sayisi="sum", PHA_Orani="mean"
        )
        sinif_bazli["PHA_Orani (%)"] = (sinif_bazli["PHA_Orani"] * 100).round(2)
        print("\n--- Yorunge Sinifina (class) Gore PHA Dagilimi ---")
        print(sinif_bazli[["Toplam", "PHA_Sayisi", "PHA_Orani (%)"]].to_string())

    # Grafik 1: Sutun bazli eksik veri grafigi
    eksik_sirali = eksik_orani.sort_values(ascending=True)
    plt.figure(figsize=(10, 6))
    renkler = ["#d9534f" if v > 60 else "#4e79a7" for v in eksik_sirali.values]
    bars = plt.barh(eksik_sirali.index, eksik_sirali.values, color=renkler)
    plt.title("Sutun Bazli Eksik Veri Oranlari (%) - NASA JPL NEO Veri Seti")
    plt.xlabel("Eksik Veri Orani (%)")
    plt.ylabel("Sutunlar")
    plt.xlim(0, 130)
    plt.grid(axis="x", alpha=0.3)

    for bar, oran, adet in zip(bars, eksik_sirali.values, eksik_sayisi[eksik_sirali.index].values):
        if adet > 0:
            plt.text(
                bar.get_width() + 1.2,
                bar.get_y() + bar.get_height() / 2,
                f"%{oran:.2f} ({adet})",
                va="center",
                fontsize=8.5,
            )

    plt.tight_layout()
    plt.savefig("grafikler/eksik_veriler.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ADIM 2: Ortak Veri Bolmesi ve Stratify Kontrolu
    # ---------------------------------------------------------
    print("\n2. Ortak veri seti yukleniyor...")
    X_train, X_test, y_train, y_test = veriyi_getir(veri_yolu)
    toplam_temiz = len(X_train) + len(X_test)
    print(f"Egitim: {len(X_train)} | Test: {len(X_test)} | Cikarilan satir: {len(ham_df) - toplam_temiz}")
    print(
        f"PHA orani -> Egitim: %{y_train.mean() * 100:.2f} | "
        f"Test: %{y_test.mean() * 100:.2f} (stratify dogrulamasi)"
    )

    # Grafik 2: Sinif dagilimi grafigi
    tum_y = pd.concat([y_train, y_test])
    sinif_sayilari = tum_y.value_counts().sort_index()
    etiketler = ["Tehlikesiz (0)", "Tehlikeli / PHA (1)"]
    degerler = [sinif_sayilari.get(0, 0), sinif_sayilari.get(1, 0)]
    toplam = sum(degerler)

    plt.figure(figsize=(7, 5))
    bars = plt.bar(etiketler, degerler, color=["#4e79a7", "#e15759"], width=0.55)
    plt.title("Asteroit Sinif Dagilimi (PHA)")
    plt.ylabel("Asteroit Sayisi")
    plt.grid(axis="y", alpha=0.3)

    for bar, adet in zip(bars, degerler):
        oran = (adet / toplam) * 100
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (toplam * 0.015),
            f"{adet}\n(%{oran:.2f})",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.ylim(0, max(degerler) * 1.15)
    plt.tight_layout()
    plt.savefig("grafikler/sinif_dagilimi.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ADIM 3: Tek Seferlik On Isleme (Yalnizca Egitime fit)
    # ---------------------------------------------------------
    print("\n3. On isleme yalnizca egitim kumesine fit ediliyor...")
    on_isleyici = on_isleyici_olustur(X_train, olcekle=True)
    X_train_p = on_isleyici.fit_transform(X_train)
    X_test_p = on_isleyici.transform(X_test)

    if hasattr(X_train_p, "toarray"):
        X_train_p = X_train_p.toarray()
        X_test_p = X_test_p.toarray()

    # ---------------------------------------------------------
    # ADIM 4: Taban Modellerin Egitimi
    # ---------------------------------------------------------
    print("\n4. Taban modeller egitiliyor...")
    modeller = {
        "Dummy": (DummyClassifier(strategy="most_frequent"), False),
        "LogisticRegression": (LogisticRegression(max_iter=1000, random_state=42), True),
        "LogisticRegression_Balanced": (
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            True,
        ),
        "GaussianNB": (GaussianNB(), True),
    }

    sonuc_satirlari = []
    olasiliklar = {"y_true": y_test.values}

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, (isim, (model, on_isleme_kullan)) in zip(axes.ravel(), modeller.items()):
        X_tr = X_train_p if on_isleme_kullan else X_train
        X_te = X_test_p if on_isleme_kullan else X_test

        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        olasiliklar[f"{isim}_prob"] = y_prob
        sonuc_satirlari.append({"Model": isim, **metrikleri_hesapla(y_test, y_pred, y_prob)})

        print(f"\n=== {isim} (Esik = 0.50) ===")
        print(confusion_matrix(y_test, y_pred))
        print(classification_report(
            y_test, y_pred, target_names=["Tehlikesiz", "PHA"], zero_division=0
        ))

        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred,
            display_labels=["Tehlikesiz", "PHA"],
            cmap="Blues", colorbar=False, ax=ax
        )
        ax.set_title(isim)

    plt.suptitle("1. Uye Modelleri - Karmasiklik Matrisleri (Esik = 0.50)", fontsize=13)
    plt.tight_layout()
    plt.savefig("grafikler/kisi1_karmasiklik_matrisleri.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ADIM 5: Ozet Tablo ve Ciktilarin Kaydedilmesi
    # ---------------------------------------------------------
    ozet_df = pd.DataFrame(sonuc_satirlari)
    print("\n--- 1. Uye Final Test Sonuclari (Esik = 0.50) ---")
    print(ozet_df.to_string(index=False))

    ozet_df.to_csv("sonuclar/kisi1_ozet_metrikler.csv", index=False)
    pd.DataFrame(olasiliklar).to_csv("sonuclar/kisi1_olasiliklar.csv", index=False)

    print("\nKaydedildi:")
    print("- sonuclar/kisi1_eda_ozet.csv")
    print("- sonuclar/kisi1_ozet_metrikler.csv")
    print("- sonuclar/kisi1_olasiliklar.csv")
    print("- grafikler/eksik_veriler.png")
    print("- grafikler/sinif_dagilimi.png")
    print("- grafikler/kisi1_karmasiklik_matrisleri.png")


if __name__ == "__main__":
    main()