import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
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
    # ADIM 1: Ham Veri ve Eksiklik Analizi + Grafikler
    # ---------------------------------------------------------
    print("1. Ham veri seti inceleniyor (EDA)...")
    ham_df = pd.read_csv(veri_yolu, low_memory=False)
    print(f"Ham veri boyutu: {ham_df.shape[0]} satir x {ham_df.shape[1]} sutun")

    print("\n--- Sutun Tipleri ve Eksik Deger Ozeti ---")
    eksik_sayisi = ham_df.isna().sum()
    eksik_orani = (eksik_sayisi / len(ham_df)) * 100
    ozet_eda = pd.DataFrame({
        "Veri Tipi": ham_df.dtypes.astype(str),
        "Eksik Sayisi": eksik_sayisi,
        "Eksik Orani (%)": eksik_orani.round(2),
    })
    print(ozet_eda.to_string())

    # Grafik 1: Sutun bazli eksik veri grafigi
    eksik_sirali = eksik_orani.sort_values(ascending=True)
    plt.figure(figsize=(10, 6))
    renkler = ["#d9534f" if v > 50 else "#4e79a7" for v in eksik_sirali.values]
    bars = plt.barh(eksik_sirali.index, eksik_sirali.values, color=renkler)
    plt.title("Sutun Bazli Eksik Veri Oranlari (%) - NASA JPL NEO Veri Seti")
    plt.xlabel("Eksik Veri Orani (%)")
    plt.ylabel("Sutunlar")
    plt.xlim(0, 110)
    plt.grid(axis="x", alpha=0.3)

    for bar, oran, adet in zip(bars, eksik_sirali.values, eksik_sayisi[eksik_sirali.index].values):
        if adet > 0:
            plt.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                     f"%{oran:.2f} ({adet})", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("grafikler/eksik_veriler.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Ortak Veri Bolmesini Yukle
    # ---------------------------------------------------------
    print("\n2. Ortak veri seti yukleniyor...")
    X_train, X_test, y_train, y_test = veriyi_getir(veri_yolu)
    print(f"Egitim satiri: {len(X_train)} | Test satiri: {len(X_test)}")

    # Grafik 2: Sinif dagilimi grafigi (tum temizlenmis veri: egitim + test)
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
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (toplam * 0.015),
                 f"{adet}\n(%{oran:.2f})", ha="center", va="bottom", fontweight="bold")

    plt.ylim(0, max(degerler) * 1.15)
    plt.tight_layout()
    plt.savefig("grafikler/sinif_dagilimi.png", dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ADIM 2: Taban Modellerin Kurulumu ve Egitimi
    # ---------------------------------------------------------
    print("\n3. Taban modeller egitiliyor (Dummy, LogisticRegression, GaussianNB)...")

    modeller = {
        "Dummy": Pipeline([
            ("prep", on_isleyici_olustur(X_train, olcekle=True)),
            ("model", DummyClassifier(strategy="most_frequent"))
        ]),
        "LogisticRegression": Pipeline([
            ("prep", on_isleyici_olustur(X_train, olcekle=True)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
        ]),
        "GaussianNB": Pipeline([
            ("prep", on_isleyici_olustur(X_train, olcekle=True)),
            ("model", GaussianNB())
        ]),
    }

    sonuc_satirlari = []
    olasiliklar = {"y_true": y_test.values}

    for isim, boru_hatti in modeller.items():
        boru_hatti.fit(X_train, y_train)
        y_pred = boru_hatti.predict(X_test)
        y_prob = boru_hatti.predict_proba(X_test)[:, 1]

        olasiliklar[f"{isim}_prob"] = y_prob
        sonuc_satirlari.append({"Model": isim, **metrikleri_hesapla(y_test, y_pred, y_prob)})

        print(f"\n{isim} Karmasiklik Matrisi (Esik = 0.50):")
        print(confusion_matrix(y_test, y_pred))

    # ---------------------------------------------------------
    # ADIM 3: Ozet Tablo ve Test Olasiliklarini Kaydetme
    # ---------------------------------------------------------
    ozet_df = pd.DataFrame(sonuc_satirlari)
    print("\n--- 1. Uye Final Test Sonuclari (Esik = 0.50) ---")
    print(ozet_df.to_string(index=False))

    cikti_df = pd.DataFrame(olasiliklar)
    cikti_df.to_csv("sonuclar/kisi1_olasiliklar.csv", index=False)
    print("\nKaydedildi:")
    print("- grafikler/eksik_veriler.png")
    print("- grafikler/sinif_dagilimi.png")
    print("- sonuclar/kisi1_olasiliklar.csv")


if __name__ == "__main__":
    main()