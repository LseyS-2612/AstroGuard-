r"""AstroGuard | Final Analiz | Model karşılaştırma, ROC ve karar eşiği/maliyet analizi.

Proje klasöründe PowerShell komutu:
    .\.venv\Scripts\python.exe .\final_analiz.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Grafikleri pencere açmadan PNG olarak kaydet.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


KOK = Path(__file__).resolve().parent
SONUCLAR = KOK / "sonuclar"
GRAFIKLER = KOK / "grafikler"

# Maliyet varsayımı (şartnameye uygun - raporda varsayım olarak belirtin):
# FP: gereksiz ek teleskop gözlemi = 15 birim
# FN: tehlikeli (PHA) asteroidi gözden kaçırma riski = 1000 birim
YANLIS_ALARM_MALIYETI = 15
KACIRMA_MALIYETI = 1000
VARSAYILAN_ESIK = 0.50
DUYARLILIK_FN_MALIYETLERI = (300, 600, 1000, 1500)


def metrik_satiri(
    ad,
    y_true,
    y_prob,
    esik=VARSAYILAN_ESIK,
    fp_maliyet=YANLIS_ALARM_MALIYETI,
    fn_maliyet=KACIRMA_MALIYETI,
):
    """Verilen eşikte sınıflandırma metriklerini ve maliyet hesabını döndür."""
    y_pred = (y_prob >= esik).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    toplam_pha = int(tp + fn)
    toplam_neg = int(tn + fp)

    ozgulluk = tn / toplam_neg if toplam_neg > 0 else 0.0
    fpr = fp / toplam_neg if toplam_neg > 0 else 0.0
    toplam_maliyet = int(fp * fp_maliyet + fn * fn_maliyet)
    taban_maliyet = int(toplam_pha * fn_maliyet)  # Her şeye 0 (tehlikesiz) deme maliyeti
    net_tasarruf = taban_maliyet - toplam_maliyet

    return {
        "Model": ad,
        "Esik": round(float(esik), 2),
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "Specificity": round(ozgulluk, 4),
        "FPR": round(fpr, 4),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Toplam_Maliyet": toplam_maliyet,
        "Net_Tasarruf": net_tasarruf,
    }


def olasiliklari_yukle():
    """Üç ekip üyesinin test olasılık CSV dosyalarını doğrulayarak birleştir."""
    dosyalar = [
        SONUCLAR / "kisi1_olasiliklar.csv",
        SONUCLAR / "kisi2_olasiliklar.csv",
        SONUCLAR / "kisi3_olasiliklar.csv",
    ]
    referans_y = None
    tum_modeller = {}

    for yol in dosyalar:
        if not yol.is_file():
            raise FileNotFoundError(f"Eksik dosya: {yol}")
        df = pd.read_csv(yol)
        if "y_true" not in df.columns:
            raise ValueError(f"{yol.name} içinde 'y_true' sütunu bulunamadı.")

        mevcut_y = df["y_true"].to_numpy()
        if np.isnan(mevcut_y).any() or not np.isin(mevcut_y, [0, 1]).all():
            raise ValueError(f"{yol.name} içinde geçersiz y_true değeri var (yalnızca 0/1 beklenir).")
        mevcut_y = mevcut_y.astype(int)

        if referans_y is None:
            referans_y = mevcut_y
        elif not np.array_equal(referans_y, mevcut_y):
            raise ValueError(
                f"{yol.name} içindeki y_true sırası uyuşmuyor! "
                "Tüm üyeler aynı random_state=42 ve stratify=y bölmesini kullanmalı."
            )

        for col in df.columns:
            if col == "y_true" or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            olas = df[col].to_numpy(dtype=float)
            if not np.isfinite(olas).all():
                raise ValueError(f"{yol.name} -> {col} sütununda NaN veya sonsuz değer var.")
            if olas.min() < 0.0 or olas.max() > 1.0:
                raise ValueError(f"{yol.name} -> {col} değerleri [0, 1] aralığı dışında.")

            model_adi = col.removesuffix("_prob")
            if model_adi in tum_modeller:
                model_adi = f"{yol.stem.split('_')[0]}_{model_adi}"
            tum_modeller[model_adi] = olas

    if not tum_modeller:
        raise ValueError("Hiçbir olasılık sütunu bulunamadı.")
    return referans_y, tum_modeller


def esik_tara(ad, y_true, y_prob, fp_maliyet=YANLIS_ALARM_MALIYETI, fn_maliyet=KACIRMA_MALIYETI):
    """0.10..0.90 aralığında eşikleri tarayıp en düşük maliyetli eşiği seç."""
    esikler = np.round(np.arange(0.10, 0.91, 0.01), 2)
    tarama_df = pd.DataFrame([
        metrik_satiri(ad, y_true, y_prob, esik=t, fp_maliyet=fp_maliyet, fn_maliyet=fn_maliyet)
        for t in esikler
    ])
    sirali = tarama_df.sort_values(
        by=["Toplam_Maliyet", "Recall", "F1"],
        ascending=[True, False, False],
    )
    return tarama_df, sirali.iloc[0]


def roc_ciz(y_true, modeller, siralama):
    fig, ax = plt.subplots(figsize=(9.5, 7))
    renkler = plt.cm.tab10(np.linspace(0, 1, max(len(siralama), 1)))

    for renk, ad in zip(renkler, siralama):
        olas = modeller[ad]
        fpr, tpr, _ = roc_curve(y_true, olas)
        auc = roc_auc_score(y_true, olas)
        stil = ":" if "dummy" in ad.lower() else "-"
        kalinlik = 1.6 if "dummy" in ad.lower() else 2.2
        ax.plot(fpr, tpr, linestyle=stil, linewidth=kalinlik, color=renk, label=f"{ad} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Rastgele (AUC = 0.5000)")
    ax.set_title("Tüm Modellerin ROC Eğrileri - AstroGuard (NEO PHA)", fontsize=13, weight="bold")
    ax.set_xlabel("Yanlış Pozitif Oranı (FPR = FP / (FP + TN))")
    ax.set_ylabel("Duyarlılık / Doğru Pozitif Oranı (TPR = Recall)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.legend(loc="lower right", fontsize=8.8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(GRAFIKLER / "birlesik_roc_egrisi.png", dpi=300)
    plt.close(fig)


def metrik_karsilastirma_ciz(ozet_df, optimal_df):
    """Eşik=0.50 ve maliyet-optimal eşikte Recall / F1 / ROC-AUC karşılaştırması."""
    aday_df = ozet_df[~ozet_df["Model"].str.lower().str.contains("dummy")].copy()
    opt_harita = optimal_df.set_index("Model")
    modeller = aday_df["Model"].tolist()
    x = np.arange(len(modeller))
    g = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    b1 = ax1.bar(x - g, aday_df["Recall"], g, color="#e15759", label="Recall")
    b2 = ax1.bar(x, aday_df["F1"], g, color="#4e79a7", label="F1")
    b3 = ax1.bar(x + g, aday_df["ROC-AUC"], g, color="#0B7975", label="ROC-AUC")
    for b in (b1, b2, b3):
        ax1.bar_label(b, fmt="%.2f", padding=2, fontsize=7, rotation=90)
    ax1.set_title("Varsayılan Eşik (0.50)", weight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(modeller, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("Skor")
    ax1.set_ylim(0, 1.16)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    opt_rec = [opt_harita.loc[m, "Recall"] for m in modeller]
    opt_f1 = [opt_harita.loc[m, "F1"] for m in modeller]
    opt_auc = [opt_harita.loc[m, "ROC-AUC"] for m in modeller]

    c1 = ax2.bar(x - g, opt_rec, g, color="#e15759", label="Recall")
    c2 = ax2.bar(x, opt_f1, g, color="#4e79a7", label="F1")
    c3 = ax2.bar(x + g, opt_auc, g, color="#0B7975", label="ROC-AUC")
    for b in (c1, c2, c3):
        ax2.bar_label(b, fmt="%.2f", padding=2, fontsize=7, rotation=90)
    ax2.set_title(
        f"Maliyet-Optimal Eşik (FP:{YANLIS_ALARM_MALIYETI} | FN:{KACIRMA_MALIYETI})",
        weight="bold",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [f"{m}\n(t={opt_harita.loc[m, 'Esik']:.2f})" for m in modeller],
        rotation=28, ha="right", fontsize=8,
    )
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.suptitle("AstroGuard - Model Performans Karşılaştırması", fontsize=13.5, weight="bold")
    plt.tight_layout()
    fig.savefig(GRAFIKLER / "final_metrik_karsilastirma.png", dpi=300)
    plt.close(fig)


def esik_maliyet_ciz(en_iyi_ad, tarama_df, varsayilan_satir, optimal_satir, taban_maliyet):
    opt_esik = float(optimal_satir["Esik"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ax1.plot(tarama_df["Esik"], tarama_df["Recall"], linewidth=2.2, color="#e15759", label="Duyarlılık (Recall)")
    ax1.plot(tarama_df["Esik"], tarama_df["Precision"], linewidth=2.2, color="#4e79a7", label="Kesinlik (Precision)")
    ax1.plot(tarama_df["Esik"], tarama_df["F1"], linewidth=2.2, color="#0B7975", label="F1")
    ax1.axvline(VARSAYILAN_ESIK, color="gray", linestyle="--", label="Varsayılan (0.50)")
    ax1.axvline(opt_esik, color="#142D46", linestyle=":", linewidth=2, label=f"Optimal ({opt_esik:.2f})")
    ax1.set_title(f"{en_iyi_ad} - Eşiğe Göre Metrikler", weight="bold")
    ax1.set_xlabel("Karar Eşiği")
    ax1.set_ylabel("Skor")
    ax1.set_ylim(-0.02, 1.04)
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.3)

    ax2.plot(tarama_df["Esik"], tarama_df["Toplam_Maliyet"], linewidth=2.2, color="#e15759", label="Toplam Maliyet")
    ax2.axhline(taban_maliyet, color="#f28e2b", linestyle="-.", linewidth=1.6, label=f"Hiç uyarma (Dummy): {taban_maliyet}")
    ax2.axvline(VARSAYILAN_ESIK, color="gray", linestyle="--", label=f"0.50 -> {varsayilan_satir['Toplam_Maliyet']}")
    ax2.axvline(opt_esik, color="#0B7975", linestyle=":", linewidth=2, label=f"Optimal {opt_esik:.2f} -> {int(optimal_satir['Toplam_Maliyet'])}")
    ax2.scatter([opt_esik], [int(optimal_satir["Toplam_Maliyet"])], color="#0B7975", s=65, zorder=5)
    ax2.set_title(
        f"{en_iyi_ad} - Karar Eşiği ve Maliyet (FP:{YANLIS_ALARM_MALIYETI} | FN:{KACIRMA_MALIYETI})",
        weight="bold",
    )
    ax2.set_xlabel("Karar Eşiği")
    ax2.set_ylabel("Toplam Maliyet (Birim)")
    ax2.legend(fontsize=8.3)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(GRAFIKLER / "esik_maliyet_analizi.png", dpi=300)
    plt.close(fig)


def final_cm_ciz(en_iyi_ad, y_true, y_prob, opt_esik):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        (y_prob >= VARSAYILAN_ESIK).astype(int),
        display_labels=["Tehlikesiz", "PHA"],
        cmap="Blues",
        colorbar=False,
        ax=ax1,
    )
    ax1.set_title(f"{en_iyi_ad} (Eşik = {VARSAYILAN_ESIK:.2f})", weight="bold")

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        (y_prob >= opt_esik).astype(int),
        display_labels=["Tehlikesiz", "PHA"],
        cmap="Oranges",
        colorbar=False,
        ax=ax2,
    )
    ax2.set_title(f"{en_iyi_ad} (Optimal Eşik = {opt_esik:.2f})", weight="bold")

    plt.suptitle("En İyi Model - Karmaşıklık Matrisi Karşılaştırması", fontsize=12.5, weight="bold")
    plt.tight_layout()
    fig.savefig(GRAFIKLER / "final_en_iyi_model_cm.png", dpi=300)
    plt.close(fig)


def main():
    SONUCLAR.mkdir(exist_ok=True)
    GRAFIKLER.mkdir(exist_ok=True)

    y_true, modeller = olasiliklari_yukle()
    toplam_pha = int(y_true.sum())
    taban_maliyet = toplam_pha * KACIRMA_MALIYETI

    print(f"Toplam test örneği: {len(y_true)} | PHA: {toplam_pha} (%{100 * toplam_pha / len(y_true):.2f})")
    print(f"Birleştirilen modeller ({len(modeller)}): {', '.join(modeller.keys())}")
    print(f"Maliyet varsayımı -> FP: {YANLIS_ALARM_MALIYETI} birim | FN: {KACIRMA_MALIYETI} birim")
    print(f"Dummy (hiçbir PHA yakalamama) maliyeti: {taban_maliyet} birim\n")

    # 1. Tüm Modeller Karşılaştırma Tablosu (Varsayılan Eşik = 0.50)
    ozet_df = pd.DataFrame([
        metrik_satiri(ad, y_true, olas, esik=VARSAYILAN_ESIK)
        for ad, olas in modeller.items()
    ]).sort_values(
        by=["ROC-AUC", "F1", "Toplam_Maliyet"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    print("--- 1) Tüm Modeller Karşılaştırma Tablosu (Eşik = 0.50) ---")
    print(ozet_df.to_string(index=False))
    ozet_df.to_csv(SONUCLAR / "final_model_karsilastirma.csv", index=False)

    dummy_satir = ozet_df[ozet_df["Model"].str.lower().str.contains("dummy")]
    if not dummy_satir.empty:
        d = dummy_satir.iloc[0]
        print(
            f"\n[TUZAK] Dummy modeli %{d['Accuracy'] * 100:.2f} doğruluk almasına rağmen "
            f"{d['TP']}/{toplam_pha} PHA yakalıyor (Recall={d['Recall']:.2f}, AUC={d['ROC-AUC']:.2f})."
        )

    # 2. Adil Kıyaslama: Her Model İçin Kendi Maliyet-Optimal Eşiği (0.10..0.90)
    optimal_satirlar = []
    tarama_haritasi = {}
    for ad in ozet_df["Model"]:
        if "dummy" in ad.lower():
            continue
        tarama_df, en_iyi = esik_tara(ad, y_true, modeller[ad])
        tarama_haritasi[ad] = tarama_df
        optimal_satirlar.append(en_iyi.to_dict())

    optimal_df = pd.DataFrame(optimal_satirlar).sort_values(
        by=["Toplam_Maliyet", "ROC-AUC"],
        ascending=[True, False],
    ).reset_index(drop=True)

    print("\n--- 2) Tüm Modeller Kendi Maliyet-Optimal Eşiğinde (0.10..0.90) ---")
    print(optimal_df.to_string(index=False))
    optimal_df.to_csv(SONUCLAR / "final_optimal_esik_karsilastirma.csv", index=False)

    # 3. En İyi ROC-AUC Modelinin Detaylı Eşik ve Maliyet Analizi
    en_iyi_auc_ad = ozet_df[~ozet_df["Model"].str.lower().str.contains("dummy")].iloc[0]["Model"]
    en_dusuk_maliyet_ad = optimal_df.iloc[0]["Model"]

    en_iyi_prob = modeller[en_iyi_auc_ad]
    tarama_df = tarama_haritasi[en_iyi_auc_ad]
    tarama_df.to_csv(SONUCLAR / "final_esik_analizi.csv", index=False)

    varsayilan_satir = metrik_satiri(en_iyi_auc_ad, y_true, en_iyi_prob, esik=VARSAYILAN_ESIK)
    optimal_satir = optimal_df[optimal_df["Model"] == en_iyi_auc_ad].iloc[0]
    opt_esik = float(optimal_satir["Esik"])

    print(f"\n--- 3) En İyi ROC-AUC Modeli: {en_iyi_auc_ad} ---")
    if en_dusuk_maliyet_ad != en_iyi_auc_ad:
        print(
            f"(Not: FP={YANLIS_ALARM_MALIYETI}, FN={KACIRMA_MALIYETI} maliyetinde "
            f"en düşük toplam maliyetli model: {en_dusuk_maliyet_ad})"
        )
    print(pd.DataFrame([varsayilan_satir, optimal_satir.to_dict()]).to_string(index=False))

    if np.isclose(opt_esik, 0.10):
        print("(Not: Optimal eşik tarama alt sınırına (0.10) dayandı; raporda belirtin.)")

    benzersiz_olas = len(np.unique(en_iyi_prob))
    if benzersiz_olas <= 10:
        print(
            f"(Uyarı: {en_iyi_auc_ad} yalnızca {benzersiz_olas} farklı olasılık üretiyor; "
            "eşik eğrisi basamaklı olabilir.)"
        )

    print(f"\n{en_iyi_auc_ad} Sınıflandırma Raporu (Optimal Eşik = {opt_esik:.2f}):")
    print(classification_report(
        y_true,
        (en_iyi_prob >= opt_esik).astype(int),
        target_names=["Tehlikesiz", "PHA"],
        zero_division=0,
    ))

    # 4. Maliyet Duyarlılık Analizi (FP=15 sabit, farklı FN senaryoları)
    duyarlilik_satirlari = []
    for fn_maliyet in DUYARLILIK_FN_MALIYETLERI:
        _, en_iyi = esik_tara(
            en_iyi_auc_ad, y_true, en_iyi_prob,
            fp_maliyet=YANLIS_ALARM_MALIYETI, fn_maliyet=fn_maliyet,
        )
        satir = en_iyi.to_dict()
        oran_str = f"{fn_maliyet / YANLIS_ALARM_MALIYETI:.1f}".rstrip("0").rstrip(".")
        duyarlilik_satirlari.append({
            "FP_FN_Senaryo": f"{YANLIS_ALARM_MALIYETI}:{fn_maliyet} (1:{oran_str})",
            "Optimal_Esik": satir["Esik"],
            "Recall": satir["Recall"],
            "Precision": satir["Precision"],
            "F1": satir["F1"],
            "FP": satir["FP"],
            "FN": satir["FN"],
            "Toplam_Maliyet": satir["Toplam_Maliyet"],
            "Net_Tasarruf": satir["Net_Tasarruf"],
        })
    duyarlilik_df = pd.DataFrame(duyarlilik_satirlari)
    print(f"--- 4) {en_iyi_auc_ad} Maliyet Duyarlılık Analizi (FP={YANLIS_ALARM_MALIYETI} sabit) ---")
    print(duyarlilik_df.to_string(index=False))
    duyarlilik_df.to_csv(SONUCLAR / "final_maliyet_duyarlilik.csv", index=False)

    # 5. Grafikleri Kaydet
    roc_ciz(y_true, modeller, ozet_df["Model"].tolist())
    metrik_karsilastirma_ciz(ozet_df, optimal_df)
    esik_maliyet_ciz(en_iyi_auc_ad, tarama_df, varsayilan_satir, optimal_satir, taban_maliyet)
    final_cm_ciz(en_iyi_auc_ad, y_true, en_iyi_prob, opt_esik)

    print("\nKaydedilen dosyalar:")
    for ad in (
        "sonuclar/final_model_karsilastirma.csv",
        "sonuclar/final_optimal_esik_karsilastirma.csv",
        "sonuclar/final_esik_analizi.csv",
        "sonuclar/final_maliyet_duyarlilik.csv",
        "grafikler/birlesik_roc_egrisi.png",
        "grafikler/final_metrik_karsilastirma.png",
        "grafikler/esik_maliyet_analizi.png",
        "grafikler/final_en_iyi_model_cm.png",
    ):
        print(f"- {ad}")


if __name__ == "__main__":
    main()