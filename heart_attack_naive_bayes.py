import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os
import warnings

# Gereksiz uyarıları kapatıyoruz
warnings.filterwarnings('ignore')

# Grafiklerin düzgün görünmesi ve Türkçe karakter sorunu olmaması için
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

# ==============================================================================
# 1. VERİ SETİ YÜKLEME VE İLK İNCELEME
# ==============================================================================
def load_and_inspect_data(file_path):
    print("=" * 50)
    print("1. VERİ SETİ YÜKLEME VE İLK İNCELEME")
    print("=" * 50)
    
    try:
        df = pd.read_csv(file_path)
        print("Veri seti başarıyla yüklendi!")
        print(f"Veri Seti Boyutu: {df.shape[0]} satır, {df.shape[1]} sütun\n")
        
        print("İlk 5 Satır:")
        print(df.head(), "\n")
        
        return df
    except Exception as e:
        print(f"Hata: Veri seti yüklenemedi. Detay: {e}")
        return None

# ==============================================================================
# 2. VERİ TİPLERİ, EKSİK VERİ KONTROLÜ VE İSTATİSTİKSEL ÖZET
# ==============================================================================
def data_analysis(df):
    print("=" * 50)
    print("2. VERİ ANALİZİ VE EKSİK DEĞER KONTROLÜ")
    print("=" * 50)
    
    print("Eksik Veri Kontrolü:")
    missing_data = df.isnull().sum()
    print(missing_data[missing_data > 0] if missing_data.sum() > 0 else "Veri setinde eksik değer bulunmamaktadır.")
    print("\nVeri Tipleri:")
    print(df.dtypes)
    print("\nİstatistiksel Özet:")
    print(df.describe().T)

# ==============================================================================
# 3. VERİ GÖRSELLEŞTİRME VE KORELASYON ANALİZİ
# ==============================================================================
def data_visualization(df, target_col, plot_dir):
    print("\n" + "=" * 50)
    print("3. VERİ GÖRSELLEŞTİRME VE KORELASYON ANALİZİ")
    print("=" * 50)
    
    create_dir(plot_dir)
    
    # 3.1. Sınıf Dağılım Grafiği
    plt.figure(figsize=(8, 6))
    sns.countplot(x=target_col, data=df, palette='viridis')
    plt.title('Hedef Değişken (Sınıf) Dağılımı', fontsize=14)
    plt.xlabel('Sınıf', fontsize=12)
    plt.ylabel('Frekans', fontsize=12)
    plt.savefig(os.path.join(plot_dir, '1_class_distribution.png'), bbox_inches='tight')
    plt.close()
    print(f" - Sınıf dağılım grafiği kaydedildi: {plot_dir}/1_class_distribution.png")

    # 3.2. Korelasyon Heatmap
    plt.figure(figsize=(12, 8))
    # Sadece sayısal sütunlar için korelasyon hesapla
    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
    plt.title('Özellikler Arası Korelasyon Matrisi', fontsize=15)
    plt.savefig(os.path.join(plot_dir, '2_correlation_heatmap.png'), bbox_inches='tight')
    plt.close()
    print(f" - Korelasyon heatmap kaydedildi: {plot_dir}/2_correlation_heatmap.png")

    # 3.3. Özellik Dağılım Grafikleri
    numeric_cols = numeric_df.columns.drop(target_col, errors='ignore')
    if len(numeric_cols) > 0:
        num_plots = min(len(numeric_cols), 6) # Maksimum 6 özellik çiz
        fig, axes = plt.subplots(int(np.ceil(num_plots/2)), 2, figsize=(15, 4 * np.ceil(num_plots/2)))
        axes = axes.flatten()
        
        for i, col in enumerate(numeric_cols[:num_plots]):
            sns.histplot(df[col], kde=True, ax=axes[i], color='teal')
            axes[i].set_title(f'{col} Dağılımı')
            
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, '3_feature_distributions.png'))
        plt.close()
        print(f" - Özellik dağılım grafikleri kaydedildi: {plot_dir}/3_feature_distributions.png")

# ==============================================================================
# 4. PREPROCESSING (VERİ ÖN İŞLEME)
# ==============================================================================
def preprocess_data(df, target_col):
    print("\n" + "=" * 50)
    print("4. VERİ ÖN İŞLEME (PREPROCESSING)")
    print("=" * 50)
    
    df_processed = df.copy()
    
    # Kullanıcının belirttiği lab föyü işlemlerinin dinamik kontrolü
    # 1. Hedef Değişken (class / stroke vb.) Encoding: positive -> 1, negative -> 0
    if df_processed[target_col].dtype == 'object':
        print(f" - '{target_col}' sütununda kategorik veri tespit edildi. Sayısallaştırılıyor...")
        # Eğer lab yönergesinde belirtilen formattaysa
        unique_vals = df_processed[target_col].str.lower().unique()
        if 'positive' in unique_vals or 'negative' in unique_vals:
            mapping = {'positive': 1, 'negative': 0}
            df_processed[target_col] = df_processed[target_col].str.lower().map(mapping)
        else:
            # Genel label encoding
            df_processed[target_col] = df_processed[target_col].astype('category').cat.codes
            
    # 2. Gender veya kategorik sütunlar için Encoding (pd.get_dummies)
    cat_cols = df_processed.select_dtypes(include=['object', 'category']).columns.drop(target_col, errors='ignore')
    if len(cat_cols) > 0:
        print(f" - Kategorik sütunlar için One-Hot Encoding uygulanıyor: {list(cat_cols)}")
        df_processed = pd.get_dummies(df_processed, columns=cat_cols, drop_first=True)
    else:
        # Eğer veri zaten encode edilmişse (Heart attack.csv'de gender 0.0 ve 0.5 gibi sayısaldır)
        print(" - Kategorik sütun tespit edilmedi veya zaten sayısal formatta. Dummies işlemine gerek duyulmadı.")
        
        # Gender sütunu sayısal ama kullanıcı "pd.get_dummies" istediyse, zaten sayısal olduğu için uygulanmaz.
        if 'gender' in df_processed.columns and df_processed['gender'].nunique() <= 3:
            print(" - Not: 'gender' sütunu halihazırda sayısal (ör. ölçeklenmiş) formatta algılandı.")

    # Eksik değer doldurma (eğer varsa)
    if df_processed.isnull().sum().sum() > 0:
        print(" - Sayısal özelliklerdeki eksik veriler medyan ile dolduruluyor...")
        df_processed = df_processed.fillna(df_processed.median())

    print("\nÖn İşleme Sonrası Veri Seti:")
    print(df_processed.head(3))
    
    return df_processed

# ==============================================================================
# 5. MODEL EĞİTİMİ VE DEĞERLENDİRME
# ==============================================================================
def train_and_evaluate(df, target_col, plot_dir):
    print("\n" + "=" * 50)
    print("5. MODEL EĞİTİMİ VE DEĞERLENDİRME")
    print("=" * 50)
    
    # 5.1. Feature / Target Ayrımı
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # 5.2. Train / Test Ayrımı (%80 Eğitim, %20 Test)
    # Random state 42 for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    print(f" - Train/Test Split Başarılı: %80 Eğitim ({X_train.shape[0]} satır), %20 Test ({X_test.shape[0]} satır)")
    
    # 5.3. Gaussian Naive Bayes Modeli
    gnb = GaussianNB()
    
    # 5.4. Eğitim Süreci
    print(" - Model eğitiliyor (Gaussian Naive Bayes)...")
    gnb.fit(X_train, y_train)
    
    # 5.5. Tahmin Süreci
    print(" - Test verisi üzerinden tahminler yapılıyor...")
    y_pred = gnb.predict(X_test)
    
    # 5.6. Model Başarımı ve Metrikler
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Doğruluğu (Accuracy): {accuracy * 100:.2f}%")
    
    print("\nClassification Report (Sınıflandırma Raporu):")
    print(classification_report(y_test, y_pred))
    
    # 5.7. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Karmaşıklık Matrisi (Confusion Matrix)', fontsize=14)
    plt.xlabel('Tahmin Edilen Sınıf', fontsize=12)
    plt.ylabel('Gerçek Sınıf', fontsize=12)
    plt.savefig(os.path.join(plot_dir, '4_confusion_matrix.png'), bbox_inches='tight')
    plt.close()
    print(f" - Confusion Matrix grafiği kaydedildi: {plot_dir}/4_confusion_matrix.png")
    
    # Tahmin Dağılımı Grafiği
    plt.figure(figsize=(8, 6))
    sns.histplot(y_pred, discrete=True, color='coral', shrink=0.8)
    plt.title('Model Tahmin Dağılımı', fontsize=14)
    plt.xlabel('Tahmin Edilen Sınıf', fontsize=12)
    plt.ylabel('Adet', fontsize=12)
    plt.xticks([0, 1])
    plt.savefig(os.path.join(plot_dir, '5_prediction_distribution.png'), bbox_inches='tight')
    plt.close()
    
    # 5.8. İlk Örnek Tahminler
    print("\nİlk 5 Test Örneği Tahmini:")
    results_df = pd.DataFrame({'Gerçek Değer': y_test.values[:5], 'Tahmin Edilen Değer': y_pred[:5]})
    results_df['Sonuç'] = np.where(results_df['Gerçek Değer'] == results_df['Tahmin Edilen Değer'], 'Doğru', 'Yanlış')
    print(results_df.to_string(index=False))

    return accuracy, classification_report(y_test, y_pred)

# ==============================================================================
# 6. SONUÇ VE MODEL DEĞERLENDİRMESİ
# ==============================================================================
def print_conclusion(accuracy):
    print("\n" + "=" * 50)
    print("GENEL SONUÇ VE MODEL DEĞERLENDİRMESİ")
    print("=" * 50)
    print(f"Gaussian Naive Bayes modeli, veri seti üzerinde %{accuracy*100:.2f} doğrulukla çalışmıştır.")
    print("Modelin Güçlü Yönleri:")
    print(" - Naive Bayes algoritması özellikle birbirinden bağımsız özelliklerin varlığında çok hızlı eğitim sağlar.")
    print(" - Ölçekleme (scaling) işlemlerine ihtiyaç duymaz ve az veriyle de genellenebilir sonuçlar üretebilir.")
    print("Modelin Zayıf Yönleri:")
    print(" - 'Bağımsızlık varsayımı' (Tüm özelliklerin birbirinden bağımsız olduğu) gerçek dünya klinik verilerinde (ör. yaş ve tansiyon) genellikle geçerli değildir.")
    print(" - Doğruluk oranı yüksek görünse de, özellikle dengesiz (imbalanced) veri setlerinde 'Recall' ve 'F1-Score' değerlerinin de incelenmesi hayati önem taşır. Kalp krizi/inme gibi kritik sağlık tahminlerinde False Negative (Yanlış Negatif) oranlarının minimize edilmesi gerekir.")
    print("Tavsiyeler:")
    print(" - Gelecek çalışmalarda Random Forest veya Gradient Boosting gibi non-linear bağıntıları yakalayabilen modellerle karşılaştırma yapılmalıdır.")
    print("=" * 50 + "\n")

# ==============================================================================
# ANA ÇALIŞTIRMA BLOĞU
# ==============================================================================
if __name__ == "__main__":
    base_dir = "/Users/nida/Desktop/YZM0206 Lab08"
    file_name = "Heart attack.csv"
    file_path = os.path.join(base_dir, file_name)
    plot_dir = os.path.join(base_dir, "plots", "heart_attack")
    
    # Hedef sütunu otomatik veya manuel belirleme
    target_column = "class" # Lab yönergesinde istenen ad
    
    # 1. Yükleme
    df = load_and_inspect_data(file_path)
    
    if df is not None:
        # Eğer lab föyündeki class yoksa ama gerçek veride 'stroke' varsa, onu hedef al
        if target_column not in df.columns:
            if 'stroke' in df.columns:
                print(f"\n[UYARI] Yönergedeki '{target_column}' sütunu bulunamadı. Veri setindeki 'stroke' sütunu hedef değişken olarak kullanılacaktır.")
                target_column = 'stroke'
            else:
                target_column = df.columns[-1] # En son sütunu varsayılan olarak al
                print(f"\n[UYARI] Hedef değişken bulunamadı. Varsayılan olarak son sütun '{target_column}' kullanılacak.")

        # 2. Analiz
        data_analysis(df)
        
        # 3. Görselleştirme
        data_visualization(df, target_column, plot_dir)
        
        # 4. Ön İşleme
        df_clean = preprocess_data(df, target_column)
        
        # 5. Eğitim ve Değerlendirme
        acc, report = train_and_evaluate(df_clean, target_column, plot_dir)
        
        # 6. Değerlendirme
        print_conclusion(acc)
