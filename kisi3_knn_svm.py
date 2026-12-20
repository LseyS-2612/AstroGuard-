r"""AstroGuard | 3. üye | KNN (ölçekli/ölçeksiz, k seçimi) ve RBF-SVM.

Proje klasöründe PowerShell komutu:
    .\.venv\Scripts\python.exe .\kisi3_knn_svm.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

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
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from veri_hazirla import on_isleyici_olustur, veriyi_getir


KOK = Path(__file__).resolve().parent
VERI_YOLU = KOK / "veri" / "neo_asteroids.csv"
GRAFIKLER = KOK / "grafikler"
SONUCLAR = KOK / "sonuclar"
TOHUM = 42
ESIK = 0.50


def metrikleri_hesapla(y_true, y_pred, y_prob):
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4),
    }


def olcekleme_grafigi_ciz(deney_df):
    metrikler = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    x = np.arange(len(metrikler))
    genislik = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(
        x - genislik / 2,
        deney_df.loc[0, metrikler].values,
        genislik,
        color="#d9534f",
        label=deney_df.loc[0, "Model"],
    )
    b2 = ax.bar(
        x + genislik / 2,
        deney_df.loc[1, metrikler].values,
        genislik,
        color="#0B7975",
        label=deney_df.loc[1, "Model"],
    )
    ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=8.5)
    ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=8.5)
    ax.set_title("KNN Ölçekleme Etkisi (k=5, Test Kümesi)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrikler)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Skor")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(GRAFIKLER / "knn_olcekleme_karsilastirma.png", dpi=300)
    plt.close(fig)


def k_secim_grafigi_ciz(k_cv_df, en_iyi_k, ham_en_iyi_k):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(
        k_cv_df["k"], k_cv_df["CV_F1"],
        marker="o", linewidth=2, label="CV F1 Skoru",
    )
    ax.plot(
        k_cv_df["k"], k_cv_df["CV_Recall"],
        marker="s", linestyle="--", linewidth=2, label="CV Recall (Duyarlılık)",
    )
    ax.plot(
        k_cv_df["k"], k_cv_df["CV_ROC_AUC"],
        marker="^", linestyle="-.", linewidth=2, label="CV ROC-AUC",
    )
    ax.axvline(
        en_iyi_k, color="#d9534f", linestyle=":", linewidth=2,
        label=f"Seçilen k = {en_iyi_k} (k >= 3)",
    )
    if ham_en_iyi_k == 1:
        ax.axvline(
            1, color="gray", linestyle="--", alpha=0.7,
            label="k = 1 (aşırı uyum / 0-1 olasılık)",
        )
    ax.set_title("KNN Komşu Sayısı (k) Seçimi - 5 Katlı Çapraz Doğrulama")
    ax.set_xlabel("Komşu Sayısı (k)")
    ax.set_ylabel("Ortalama CV Skoru")
    ax.set_xticks(k_cv_df["k"])
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    fig.savefig(GRAFIKLER / "knn_k_secimi.png", dpi=300)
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
    plt.suptitle("3. Üye Modelleri - Karmaşıklık Matrisleri", fontsize=13)
    plt.tight_layout()
    fig.savefig(GRAFIKLER / "kisi3_karmasiklik_matrisleri.png", dpi=300)
    plt.close(fig)


def y_true_kontrol(kayit_df):
    for kisi in (1, 2):
        diger = SONUCLAR / f"kisi{kisi}_olasiliklar.csv"
        if diger.is_file():
            try:
                etiket = pd.read_csv(diger, usecols=["y_true"])["y_true"]
            except (OSError, ValueError):
                print(f"UYARI: {diger.name} dosyasının y_true sütunu okunamadı.")
                continue
            if np.array_equal(etiket.to_numpy(), kayit_df["y_true"].to_numpy()):
                print(f"{diger.name} ile y_true sırası aynı.")
            else:
                print(f"UYARI: {diger.name} ile y_true sırası farklı. Birleştirmeden önce kontrol et.")


def main():
    SONUCLAR.mkdir(exist_ok=True)
    GRAFIKLER.mkdir(exist_ok=True)

    print("1. Ortak veri seti yükleniyor...", flush=True)
    X_train, X_test, y_train, y_test = veriyi_getir(VERI_YOLU)
    print(f"Eğitim satırı: {len(X_train)} | Test satırı: {len(X_test)}", flush=True)

    with TemporaryDirectory(prefix="astroguard_kisi3_") as cache_dir:
        # ---------------------------------------------------------
        # ADIM 1: Ölçekli vs Ölçeksiz KNN Deneyi (k=5)
        # ---------------------------------------------------------
        print("\n2. KNN Ölçekleme Deneyi çalıştırılıyor (k=5)...", flush=True)
        knn_olceksiz = Pipeline([
            ("prep", on_isleyici_olustur(X_train, olcekle=False)),
            ("model", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        ])
        knn_olceksiz.fit(X_train, y_train)
        pred_olceksiz = knn_olceksiz.predict(X_test)
        prob_olceksiz = knn_olceksiz.predict_proba(X_test)[:, 1]

        knn_olcekli = Pipeline([
            ("prep", on_isleyici_olustur(X_train, olcekle=True)),
            ("model", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        ], memory=cache_dir)
        knn_olcekli.fit(X_train, y_train)
        pred_olcekli = knn_olcekli.predict(X_test)
        prob_olcekli = knn_olcekli.predict_proba(X_test)[:, 1]

        deney_df = pd.DataFrame([
            {
                "Model": "KNN (k=5, Ölçeksiz)",
                **metrikleri_hesapla(y_test, pred_olceksiz, prob_olceksiz),
            },
            {
                "Model": "KNN (k=5, StandardScaler)",
                **metrikleri_hesapla(y_test, pred_olcekli, prob_olcekli),
            },
        ])
        print("\n--- KNN Ölçekleme Deneyi Sonuçları ---")
        print(deney_df.to_string(index=False))
        deney_df.to_csv(SONUCLAR / "kisi3_knn_olcekleme_deneyi.csv", index=False)
        olcekleme_grafigi_ciz(deney_df)

        # ---------------------------------------------------------
        # ADIM 2: En İyi k Seçimi (k = 1..31, 5 Katlı Stratified CV - Hızlı)
        # ---------------------------------------------------------
        print("\n3. En iyi k değeri aranıyor (k=1..31, 5-katlı CV)...", flush=True)
        k_degerleri = list(range(1, 32, 2))
        max_k = max(k_degerleri)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=TOHUM)

        f1_mat = np.zeros((cv.n_splits, len(k_degerleri)))
        rec_mat = np.zeros((cv.n_splits, len(k_degerleri)))
        auc_mat = np.zeros((cv.n_splits, len(k_degerleri)))

        for kat, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
            print(f"  Kat {kat}/{cv.n_splits} işleniyor...", flush=True)
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr = y_train.iloc[tr_idx].to_numpy()
            y_val = y_train.iloc[val_idx].to_numpy()

            # Ön işleme (KNNImputer + StandardScaler) kat başına 1 kez çalışır
            prep = on_isleyici_olustur(X_tr, olcekle=True)
            X_tr_p = prep.fit_transform(X_tr)
            X_val_p = prep.transform(X_val)

            # En yakın 31 komşu kat başına yalnızca 1 kez bulunur
            nn = NearestNeighbors(n_neighbors=max_k, n_jobs=-1)
            nn.fit(X_tr_p)
            indeksler = nn.kneighbors(X_val_p, return_distance=False)
            komsu_y = y_tr[indeksler]

            for j, k in enumerate(k_degerleri):
                olasilik = komsu_y[:, :k].mean(axis=1)
                tahmin = (olasilik >= 0.5).astype(int)
                f1_mat[kat - 1, j] = f1_score(y_val, tahmin, zero_division=0)
                rec_mat[kat - 1, j] = recall_score(y_val, tahmin, zero_division=0)
                auc_mat[kat - 1, j] = roc_auc_score(y_val, olasilik)

        k_satirlari = []
        for j, k in enumerate(k_degerleri):
            f1_ort = float(f1_mat[:, j].mean())
            rec_ort = float(rec_mat[:, j].mean())
            auc_ort = float(auc_mat[:, j].mean())
            k_satirlari.append({
                "k": k,
                "CV_F1": round(f1_ort, 4),
                "CV_Recall": round(rec_ort, 4),
                "CV_ROC_AUC": round(auc_ort, 4),
            })
            print(
                f"k={k:2d} -> CV F1: {f1_ort:.4f} | "
                f"CV Recall: {rec_ort:.4f} | CV AUC: {auc_ort:.4f}",
                flush=True,
            )

        k_cv_df = pd.DataFrame(k_satirlari)
        k_cv_df.to_csv(SONUCLAR / "kisi3_knn_cv_sonuclari.csv", index=False)

        ham_en_iyi_k = int(k_cv_df.loc[k_cv_df["CV_F1"].idxmax(), "k"])
        aday_df = k_cv_df[k_cv_df["k"] >= 3]
        en_iyi_k = int(aday_df.loc[aday_df["CV_F1"].idxmax(), "k"])
        en_iyi_auc_k = int(aday_df.loc[aday_df["CV_ROC_AUC"].idxmax(), "k"])

        if ham_en_iyi_k == 1:
            knn_k1 = Pipeline([
                ("prep", on_isleyici_olustur(X_train, olcekle=True)),
                ("model", KNeighborsClassifier(n_neighbors=1, n_jobs=-1)),
            ], memory=cache_dir)
            knn_k1.fit(X_train, y_train)
            k1_egitim_f1 = f1_score(y_train, knn_k1.predict(X_train), zero_division=0)
            k1_benzersiz = np.unique(knn_k1.predict_proba(X_test)[:, 1])
            print(
                f"\n[BİLGİ] Ham en yüksek CV F1 k=1 çıktı ancak seçilmedi: "
                f"Eğitim F1={k1_egitim_f1:.4f} (aşırı uyum) ve "
                f"test olasılıkları yalnızca {k1_benzersiz.tolist()} (ROC/eşik analizine uygun değil)."
            )

        print(
            f"Seçilen komşu sayısı (k >= 3, CV F1'e göre): k = {en_iyi_k} "
            f"(CV ROC-AUC için en iyi k = {en_iyi_auc_k})"
        )
        k_secim_grafigi_ciz(k_cv_df, en_iyi_k, ham_en_iyi_k)

        final_knn = Pipeline([
            ("prep", on_isleyici_olustur(X_train, olcekle=True)),
            ("model", KNeighborsClassifier(n_neighbors=en_iyi_k, n_jobs=-1)),
        ], memory=cache_dir)
        final_knn.fit(X_train, y_train)
        knn_egitim_f1 = f1_score(y_train, final_knn.predict(X_train), zero_division=0)
        knn_test_prob = final_knn.predict_proba(X_test)[:, 1]
        knn_test_pred = (knn_test_prob >= ESIK).astype(int)
        print(
            f"Seçilen KNN (k={en_iyi_k}) Eğitim F1: {knn_egitim_f1:.4f} | "
            f"Test benzersiz olasılık sayısı: {len(np.unique(knn_test_prob))}"
        )

        # ---------------------------------------------------------
        # ADIM 3: RBF-SVM Hiperparametre Optimizasyonu ve Eğitimi
        # ---------------------------------------------------------
        print("\n4. RBF-SVM optimizasyonu ve eğitimi başlatılıyor...", flush=True)
        if len(X_train) > 8000:
            X_sub, _, y_sub, _ = train_test_split(
                X_train, y_train, train_size=8000, stratify=y_train, random_state=TOHUM
            )
            print(f"(Hız için hiperparametre araması {len(X_sub)} katmanlı alt örneklemde yapılıyor.)")
        else:
            X_sub, y_sub = X_train, y_train

        svm_arama_hatti = Pipeline([
            ("prep", on_isleyici_olustur(X_sub, olcekle=True)),
            ("model", SVC(kernel="rbf", class_weight="balanced", random_state=TOHUM)),
        ])
        param_grid = {
            "model__C": [1, 5, 10],
            "model__gamma": ["scale", 0.05, 0.1],
        }
        svm_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=TOHUM)
        grid_svm = GridSearchCV(
            svm_arama_hatti,
            param_grid=param_grid,
            cv=svm_cv,
            scoring="f1",
            return_train_score=True,
            n_jobs=-1,
            error_score="raise",
        )
        grid_svm.fit(X_sub, y_sub)
        en_iyi_c = grid_svm.best_params_["model__C"]
        en_iyi_gamma = grid_svm.best_params_["model__gamma"]
        svm_egitim_f1 = grid_svm.cv_results_["mean_train_score"][grid_svm.best_index_]
        print(
            f"En iyi SVM parametreleri -> C={en_iyi_c}, gamma={en_iyi_gamma} | "
            f"CV Eğitim F1: {svm_egitim_f1:.4f} | CV Doğrulama F1: {grid_svm.best_score_:.4f}"
        )

        svm_cv_sutunlar = [
            "params", "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"
        ]
        pd.DataFrame(grid_svm.cv_results_)[svm_cv_sutunlar].sort_values("rank_test_score").to_csv(
            SONUCLAR / "kisi3_svm_cv_sonuclari.csv", index=False
        )

        print("Final RBF-SVM tüm eğitim seti üzerinde eğitiliyor (1-3 dk sürebilir)...", flush=True)
        final_svm = Pipeline([
            ("prep", on_isleyici_olustur(X_train, olcekle=True)),
            (
                "model",
                CalibratedClassifierCV(
                    SVC(
                        kernel="rbf",
                        C=en_iyi_c,
                        gamma=en_iyi_gamma,
                        class_weight="balanced",
                        random_state=TOHUM,
                    ),
                    method="sigmoid",
                    cv=5,
                    ensemble=False,
                ),
            ),
        ], memory=cache_dir)
        final_svm.fit(X_train, y_train)
        svm_test_prob = final_svm.predict_proba(X_test)[:, 1]
        svm_test_pred = (svm_test_prob >= ESIK).astype(int)

    # ---------------------------------------------------------
    # ADIM 4: Rapor, Grafikler ve Çıktıların Kaydedilmesi
    # ---------------------------------------------------------
    knn_ad = f"KNN (k={en_iyi_k}, Ölçekli)"
    svm_ad = f"SVM-RBF (C={en_iyi_c}, gamma={en_iyi_gamma})"

    print(f"\n=== {knn_ad} (Eşik = {ESIK:.2f}) ===")
    print(confusion_matrix(y_test, knn_test_pred, labels=[0, 1]))
    print(classification_report(
        y_test, knn_test_pred, target_names=["Tehlikesiz", "PHA"], zero_division=0
    ))

    print(f"\n=== {svm_ad} (Eşik = {ESIK:.2f}) ===")
    print(confusion_matrix(y_test, svm_test_pred, labels=[0, 1]))
    print(classification_report(
        y_test, svm_test_pred, target_names=["Tehlikesiz", "PHA"], zero_division=0
    ))
    print("(Not: SVC probability=True dahili 5-katlı Platt kalibrasyonu uygular; "
          "sınıf tahmini final_analiz.py ile tutarlı olması için olasılık eşiğinden üretildi.)")

    ozet_df = pd.DataFrame([
        {"Model": knn_ad, **metrikleri_hesapla(y_test, knn_test_pred, knn_test_prob)},
        {"Model": svm_ad, **metrikleri_hesapla(y_test, svm_test_pred, svm_test_prob)},
    ])
    print("\n--- 3. Üye Final Test Sonuçları (Eşik = 0.50) ---")
    print(ozet_df.to_string(index=False))
    ozet_df.to_csv(SONUCLAR / "kisi3_ozet_metrikler.csv", index=False)

    karmasiklik_matrisleri_ciz(
        y_test, [(knn_ad, knn_test_pred), (svm_ad, svm_test_pred)]
    )

    cikti_df = pd.DataFrame({
        "y_true": y_test.to_numpy(),
        "KNN_prob": knn_test_prob,
        "SVM_RBF_prob": svm_test_prob,
    })
    cikti_df.to_csv(SONUCLAR / "kisi3_olasiliklar.csv", index=False)
    print(f"\nkisi3_olasiliklar.csv kaydedildi ({len(cikti_df)} satır).")
    y_true_kontrol(cikti_df)

    print("\nKaydedilen çıktılar:")
    print("- sonuclar/kisi3_knn_olcekleme_deneyi.csv")
    print("- sonuclar/kisi3_knn_cv_sonuclari.csv")
    print("- sonuclar/kisi3_svm_cv_sonuclari.csv")
    print("- sonuclar/kisi3_ozet_metrikler.csv")
    print("- sonuclar/kisi3_olasiliklar.csv")
    print("- grafikler/knn_olcekleme_karsilastirma.png")
    print("- grafikler/knn_k_secimi.png")
    print("- grafikler/kisi3_karmasiklik_matrisleri.png")


if __name__ == "__main__":
    main()