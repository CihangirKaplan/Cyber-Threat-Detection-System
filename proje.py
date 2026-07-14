import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# ==============================================================================
# 1. ADIM: VERİ SETİNİN YÜKLENMESİ VE YAPILANDIRILMASI
# ==============================================================================
print("1. Veri seti yükleniyor ve yapılandırılıyor...")

columns = (['duration','protocol_type','service','flag','src_bytes','dst_bytes','land','wrong_fragment','urgent','hot',
            'num_failed_logins','logged_in','num_compromised','root_shell','su_attempted','num_root','num_file_creations',
            'num_shells','num_access_files','num_outbound_cmds','is_host_login','is_guest_login','count','srv_count',
            'serror_rate','srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate','diff_srv_rate','srv_diff_host_rate',
            'dst_host_count','dst_host_srv_count','dst_host_same_srv_rate','dst_host_diff_srv_rate','dst_host_same_src_port_rate',
            'dst_host_srv_diff_host_rate','dst_host_serror_rate','dst_host_srv_serror_rate','dst_host_rerror_rate','dst_host_srv_rerror_rate',
            'class', 'difficulty_level'])

train_data = pd.read_csv("KDDTrain+.txt", header=None, names=columns)
train_data.drop('difficulty_level', axis=1, inplace=True)

# ==============================================================================
# 2. ADIM: ETİKET DÜZENLEME VE ONE-HOT ENCODING
# ==============================================================================
print("2. Etiketler düzenleniyor (Normal Trafik: 0, Anomali: 1)...")
train_data['class'] = train_data['class'].apply(lambda x: 0 if x == 'normal' else 1)

print("3. Kategorik veriler sayısallaştırılıyor (Encoding)...")
kategorik_sutunlar = ['protocol_type', 'service', 'flag']
train_data = pd.get_dummies(train_data, columns=kategorik_sutunlar, drop_first=True)

X = train_data.drop('class', axis=1)
y = train_data['class']

# ==============================================================================
# 3. ADIM: ÖZELLİK ÖLÇEKLENDİRME (FEATURE SCALING)
# ==============================================================================
print("4. Özellikler ölçeklendiriliyor (Min-Max Scaling)...")
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# ==============================================================================
# 4. ADIM: SINIF DENGESİZLİĞİNİN GİDERİLMESİ (SMOTE)
# ==============================================================================
print("5. Sınıf dengesizliği SMOTE ile gideriliyor...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_scaled, y)

# Veriyi %80 Eğitim, %20 Test olarak bölüyoruz
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# ==============================================================================
# 5. ADIM: K-FOLD CROSS-VALIDATION (ÇAPRAZ DOĞRULAMA)
# ==============================================================================
print("\n6. K-Fold Cross-Validation süreci başlatılıyor...")
# Modelin kararlılığını test etmek için veri seti 5 farklı parçaya bölünerek test edilir
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

cv_scores = cross_val_score(model, X_resampled, y_resampled, cv=kf, scoring='accuracy')

print("\n--- K-Fold Çapraz Doğrulama Doğruluk Skorları ---")
for i, score in enumerate(cv_scores, 1):
    print(f"Katman {i}: %{score * 100:.2f}")
print(f"Ortalama Çapraz Doğrulama Başarısı: %{cv_scores.mean() * 100:.2f}")

# ==============================================================================
# 6. ADIM: MODEL EĞİTİMİ VE TEST PERFORMANSI
# ==============================================================================
print("\n7. Model ana eğitim seti üzerinde eğitiliyor...")
model.fit(X_train, y_train)

print("8. Test seti üzerinde tahminler gerçekleştiriliyor...")
y_pred = model.predict(X_test)

print("\n========================================================")
print("               MODEL PERFORMANS RAPORU                  ")
print("========================================================")
print(f"Genel Doğruluk (Accuracy) Skoru: %{accuracy_score(y_test, y_pred) * 100:.2f}")
print("\nDetaylı Sınıflandırma Metrikleri (Precision, Recall, F1-Score):")
print(classification_report(y_test, y_pred, target_names=['Normal Trafik (0)', 'Siber Saldırı (1)']))
print("========================================================")



import joblib

# 9. ADIM: MODELİN VE VERİLERİN WEB İÇİN KAYDEDİLMESİ
print("\n9. Yapay zeka modeli ve test verileri web arayüzü için dışa aktarılıyor...")
joblib.dump(model, 'yapay_zeka_modeli.pkl')

# HATA ÇÖZÜMÜ: X_test matrisini tekrar Pandas tablosuna çevirip öyle kaydediyoruz
pd.DataFrame(X_test).to_pickle('test_verileri.pkl')

print("İşlem tamam! Flask web sunucusunu başlatabiliriz.")