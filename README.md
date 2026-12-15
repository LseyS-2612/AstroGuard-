# AstroGuard: Potansiyel Tehlikeli Asteroit (PHA) Sınıflandırması

BİL405 Makine Öğrenmesi Dönem Projesi. NASA JPL Small-Body Database (NEO) verileri kullanılarak gök cisimlerinin Potansiyel Tehlikeli Asteroit (`pha`) sınıfında olup olmadığı dengesiz sınıflandırma yöntemleri ve maliyet odaklı karar eşiği analizi ile tahmin edilmektedir.

## Klasör Yapısı
- `veri/neo_asteroids.csv`: NASA JPL ham veri seti
- `veri_hazirla.py`: Veri sızıntısını önleyen ortak eğitim/test bölme (`random_state=42`) ve ön işleme hattı
- `kisi1_temel.py`: EDA, DummyClassifier, LogisticRegression, GaussianNB
- `kisi2_agaclar.py`: DecisionTree (budama) ve RandomForest + özellik önemi
- `kisi3_knn_svm.py`: Ölçekli/ölçeksiz KNN kıyası ve RBF-SVM optimizasyonu
- `final_analiz.py`: Tüm modellerin metrik tablosu, ortak ROC eğrisi ve maliyet tabanlı eşik analizi
- `sonuclar/`: Modellerin test kümesi tahmin olasılıkları (`.csv`)
- `grafikler/`: Rapor ve sunum görselleri (`.png`)