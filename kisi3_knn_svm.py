import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV, train_test_split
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
    cache_dir = ".on_isleme_cache"

    print("1. Ortak veri seti yukleniyor...")
    X_train, X_test, y_train, y_test = veriyi_getir("veri/neo_asteroids.csv")
    print(f"Egitim satiri: {len(X_train)} | Test satiri: {len(X_test)}")

    # ---------------------------------------------------------
    # ADIM 1: Olcekli vs Olceksiz KNN Deneyi (k=5)
    # ---------------------------------------------------------
    print("\n2. KNN Olcekleme Deneyi calistiriliyor (k=5)...")
    knn_olceksiz = Pipeline([
        ("prep", on_isleyici_olustur(X_train, olcekle=False)),
        ("model", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))
    ])
    knn_olceksiz.fit(X_train, y_train)
    pred_olceksiz = knn_olceksiz.predict(X_test)
    prob_olceksiz = knn_olceksiz.predict_proba(X_test)[:, 1]

    knn_olcekli = Pipeline([
        ("prep", on_isleyici_olustur(X_train, olcekle=True)),
        ("model", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))
    ])
    knn_olcekli.fit(X_train, y_train)
    pred_olcekli = knn_olcekli.predict(X_test)
    prob_olcekli = knn_olcekli.predict_proba(X_test)[:, 1]

    deney_df = pd.DataFrame([
        {"Model": "KNN (k=5, Olceksiz)", **metrikleri_hesapla(y_test, pred_olceksiz, prob_olceksiz)},
        {"Model": "KNN (k=5, StandardScaler)", **metrikleri_hesapla(y_test, pred_olcekli, prob_olcekli)},
    ])
    print("\n--- KNN Olcekleme Deneyi Sonuclari ---")
    print(deney_df.to_string(index=False))

    # ---------------------------------------------------------
    # ADIM 2: En Iyi k Secimi (k = 1, 3, 5, ..., 31 - 5 Katli CV)
    # ---------------------------------------------------------
    print("\n3. En iyi k degeri araniyor (k=1..31, 5-katli CV)...")
    k_degerleri = list(range(1, 32, 2))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1_skorlari = []
    cv_recall_skorlari = []

    for k in k_degerleri:
        boru_hatti = Pipeline([
            ("prep", on_isleyici_olustur(X_train, olcekle=True)),
            ("model", KNeighborsClassifier(n_neighbors=k, n_jobs=-1))
        ], memory=cache_dir)

        f1_ort = cross_val_score(boru_hatti, X_train, y_train, cv=cv, scoring="f1", n_jobs=1).mean()
        rec_ort = cross_val_score(boru_hatti, X_train, y_train, cv=cv, scoring="recall", n_jobs=1).mean()
        cv_f1_skorlari.append(f1_ort)
        cv_recall_skorlari.append(rec_ort)
        print(f"k={k:2d} -> CV F1: {f1_ort:.4f} | CV Recall: {rec_ort:.4f}")

    en_iyi_k = k_degerleri[int(np.argmax(cv_f1_skorlari))]
    print(f"\nEn iyi komsu sayisi (F1'e gore): k = {en_iyi_k}")

    # k degeri CV grafigini ciz ve kaydet
    plt.figure(figsize=(9, 5))
    plt.plot(k_degerleri, cv_f1_skorlari, marker="o", label="CV F1 Skoru", linewidth=2)
    plt.plot(k_degerleri, cv_recall_skorlari, marker="s", linestyle="--", label="CV Recall (Duyarlilik)", linewidth=2)
    plt.axvline(en_iyi_k, color="red", linestyle=":", label=f"Secilen En Iyi k = {en_iyi_k}")
    plt.title("KNN Komsu Sayisi (k) Secimi - 5 Katli Capraz Dogrulama")
    plt.xlabel("Komsu Sayisi (k)")
    plt.ylabel("Ortalama CV Skoru")
    plt.xticks(k_degerleri)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("grafikler/knn_k_secimi.png", dpi=300)
    plt.close()

    # En iyi k ile final KNN modelini egit
    final_knn = Pipeline([
        ("prep", on_isleyici_olustur(X_train, olcekle=True)),
        ("model", KNeighborsClassifier(n_neighbors=en_iyi_k, n_jobs=-1))
    ])
    final_knn.fit(X_train, y_train)
    knn_test_prob = final_knn.predict_proba(X_test)[:, 1]
    knn_test_pred = (knn_test_prob >= 0.5).astype(int)

    # ---------------------------------------------------------
    # ADIM 3: RBF-SVM Hiperparametre Optimizasyonu ve Egitimi
    # ---------------------------------------------------------
    print("\n4. RBF-SVM optimizasyonu ve egitimi baslatiliyor...")
    # 34.600+ satirda GridSearchCV suresini makul tutmak icin katmanli alt orneklemde C ve gamma secimi
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=8000, stratify=y_train, random_state=42
    )

    svm_arama_hatti = Pipeline([
        ("prep", on_isleyici_olustur(X_sub, olcekle=True)),
        ("model", SVC(kernel="rbf", class_weight="balanced", random_state=42))
    ], memory=cache_dir)

    param_grid = {
        "model__C": [1, 10],
        "model__gamma": ["scale", 0.05]
    }
    grid_svm = GridSearchCV(
        svm_arama_hatti, param_grid, cv=3, scoring="f1", n_jobs=-1
    )
    grid_svm.fit(X_sub, y_sub)
    en_iyi_c = grid_svm.best_params_["model__C"]
    en_iyi_gamma = grid_svm.best_params_["model__gamma"]
    print(f"En iyi SVM parametreleri -> C={en_iyi_c}, gamma={en_iyi_gamma}")

    # Secilen en iyi parametrelerle TUM egitim setinde final SVC (probability=True) egitimi
    print("Final RBF-SVM tum egitim seti uzerinde egitiliyor (1-2 dk surebilir)...")
    final_svm = Pipeline([
        ("prep", on_isleyici_olustur(X_train, olcekle=True)),
        ("model", SVC(
            kernel="rbf",
            C=en_iyi_c,
            gamma=en_iyi_gamma,
            class_weight="balanced",
            probability=True,
            random_state=42
        ))
    ])
    final_svm.fit(X_train, y_train)
    svm_test_prob = final_svm.predict_proba(X_test)[:, 1]
    svm_test_pred = (svm_test_prob >= 0.5).astype(int)

    # ---------------------------------------------------------
    # ADIM 4: Ozet Tablo ve Test Olasiliklarini Kaydetme
    # ---------------------------------------------------------
    ozet_df = pd.DataFrame([
        {"Model": f"KNN (k={en_iyi_k}, Olcekli)", **metrikleri_hesapla(y_test, knn_test_pred, knn_test_prob)},
        {"Model": f"SVM-RBF (C={en_iyi_c}, gamma={en_iyi_gamma})", **metrikleri_hesapla(y_test, svm_test_pred, svm_test_prob)},
    ])
    print("\n--- 3. Uye Final Test Sonuclari (Esik = 0.50) ---")
    print(ozet_df.to_string(index=False))

    print("\nSVM Karmasiklik Matrisi (Esik = 0.50):")
    print(confusion_matrix(y_test, svm_test_pred))

    cikti_df = pd.DataFrame({
        "y_true": y_test.values,
        "KNN_prob": knn_test_prob,
        "SVM_RBF_prob": svm_test_prob
    })
    cikti_df.to_csv("sonuclar/kisi3_olasiliklar.csv", index=False)
    print("\nKaydedildi: sonuclar/kisi3_olasiliklar.csv ve grafikler/knn_k_secimi.png")

    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()