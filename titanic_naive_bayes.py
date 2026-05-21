import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os
import warnings

# Gereksiz uyarıları kapatıyoruz
warnings.filterwarnings('ignore')

# Grafiklerin düzgün görünmesi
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
    
    df = pd.read_csv(file_path)
    print("Titanic veri seti başarıyla yüklendi!")
    print(f"Veri Seti Boyutu: {df.shape[0]} satır, {df.shape[1]} sütun\n")
    print("İlk 5 Satır:")
    print(df.head(), "\n")
    return df

# ==============================================================================
# 2. VERİ TİPLERİ, EKSİK VERİ KONTROLÜ VE İSTATİSTİKSEL ÖZET
# ==============================================================================
def data_analysis(df):
    print("=" * 50)
    print("2. VERİ ANALİZİ VE EKSİK DEĞER KONTROLÜ")
    print("=" * 50)
    
    print("Eksik Veri Kontrolü:")
    missing_data = df.isnull().sum()
    print(missing_data[missing_data > 0])
    
    print("\nİstatistiksel Özet:")
    print(df.describe().T)

# ==============================================================================
# 3. VERİ GÖRSELLEŞTİRME
# ==============================================================================
def data_visualization(df, plot_dir):
    print("\n" + "=" * 50)
    print("3. VERİ GÖRSELLEŞTİRME VE KORELASYON ANALİZİ")
    print("=" * 50)
    
    create_dir(plot_dir)
    
    # Survival distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(x='Survived', data=df, palette='Set2')
    plt.title('Hayatta Kalma (Survival) Dağılımı (0=Öldü, 1=Yaşadı)', fontsize=14)
    plt.savefig(os.path.join(plot_dir, '1_survival_distribution.png'))
    plt.close()

    # Gender effect
    plt.figure(figsize=(7, 5))
    sns.countplot(x='Survived', hue='Sex', data=df, palette='Pastel1')
    plt.title('Cinsiyete Göre Hayatta Kalma Dağılımı', fontsize=14)
    plt.savefig(os.path.join(plot_dir, '2_gender_effect.png'))
    plt.close()

    # Passenger class effect
    plt.figure(figsize=(7, 5))
    sns.countplot(x='Survived', hue='Pclass', data=df, palette='Set3')
    plt.title('Yolcu Sınıfına (Pclass) Göre Hayatta Kalma', fontsize=14)
    plt.savefig(os.path.join(plot_dir, '3_pclass_effect.png'))
    plt.close()

    # Age distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df['Age'].dropna(), kde=True, bins=30, color='purple')
    plt.title('Yaş Dağılımı', fontsize=14)
    plt.savefig(os.path.join(plot_dir, '4_age_distribution.png'))
    plt.close()
    
    print(f" - Veri seti analiz grafikleri klasöre kaydedildi: {plot_dir}/")

# ==============================================================================
# 4. PREPROCESSING (EKSİK VERİ YÖNETİMİ, ENCODING, FEATURE ENGINEERING)
# ==============================================================================
def preprocess_data(df):
    print("\n" + "=" * 50)
    print("4. VERİ ÖN İŞLEME (PREPROCESSING)")
    print("=" * 50)
    
    df_processed = df.copy()
    
    # Eksik veri yönetimi
    print(" - 'Age' sütunundaki eksik veriler medyan ile dolduruluyor...")
    df_processed['Age'] = df_processed['Age'].fillna(df_processed['Age'].median())
    
    print(" - 'Embarked' sütunundaki eksik veriler mod ile dolduruluyor...")
    df_processed['Embarked'] = df_processed['Embarked'].fillna(df_processed['Embarked'].mode()[0])
    
    # Drop columns that are not useful for Naive Bayes directly
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    print(f" - Analize uygun olmayan gereksiz sütunlar çıkarılıyor: {drop_cols}")
    df_processed = df_processed.drop(columns=drop_cols, errors='ignore')
    
    # Categorical Encoding
    print(" - Kategorik veriler (Sex, Embarked) One-Hot Encoding ile dönüştürülüyor...")
    df_processed = pd.get_dummies(df_processed, columns=['Sex', 'Embarked'], drop_first=True)
    
    print("\nÖn İşleme Sonrası Sütunlar:")
    print(df_processed.columns.tolist())
    
    return df_processed

# ==============================================================================
# 5. KORELASYON ANALİZİ
# ==============================================================================
def correlation_analysis(df, plot_dir):
    plt.figure(figsize=(10, 8))
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
    plt.title('Korelasyon Heatmap (Ön İşleme Sonrası)', fontsize=15)
    plt.savefig(os.path.join(plot_dir, '5_correlation_heatmap.png'), bbox_inches='tight')
    plt.close()
    print(f" - İşlenmiş veri korelasyon matrisi kaydedildi: {plot_dir}/5_correlation_heatmap.png")

# ==============================================================================
# 6. MODEL EĞİTİMİ VE DEĞERLENDİRME
# ==============================================================================
def train_and_evaluate(df, plot_dir):
    print("\n" + "=" * 50)
    print("5. MODEL EĞİTİMİ VE DEĞERLENDİRME")
    print("=" * 50)
    
    X = df.drop(columns=['Survived'])
    y = df['Survived']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    print(f" - Train/Test Split Başarılı: %80 Eğitim ({X_train.shape[0]}), %20 Test ({X_test.shape[0]})")
    
    gnb = GaussianNB()
    print(" - Gaussian Naive Bayes modeli eğitiliyor...")
    gnb.fit(X_train, y_train)
    
    print(" - Test verisi üzerinden tahminler yapılıyor...")
    y_pred = gnb.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Doğruluğu (Accuracy): {accuracy * 100:.2f}%")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Karmaşıklık Matrisi (Confusion Matrix)', fontsize=14)
    plt.xlabel('Tahmin', fontsize=12)
    plt.ylabel('Gerçek', fontsize=12)
    plt.savefig(os.path.join(plot_dir, '6_confusion_matrix.png'))
    plt.close()
    print(f" - Confusion Matrix grafiği kaydedildi: {plot_dir}/6_confusion_matrix.png")
    
    # İlk Örnek Tahminler
    print("\nİlk 5 Test Örneği Tahmini:")
    results_df = pd.DataFrame({'Gerçek Değer': y_test.values[:5], 'Tahmin Edilen Değer': y_pred[:5]})
    results_df['Durum'] = np.where(results_df['Gerçek Değer'] == results_df['Tahmin Edilen Değer'], 'Doğru', 'Yanlış')
    print(results_df.to_string(index=False))

    return accuracy

# ==============================================================================
# 7. SONUÇ VE DEĞERLENDİRME
# ==============================================================================
def print_conclusion(accuracy):
    print("\n" + "=" * 50)
    print("GENEL SONUÇ VE MODEL DEĞERLENDİRMESİ")
    print("=" * 50)
    print(f"Titanic veri setinde Gaussian Naive Bayes ile %{accuracy*100:.2f} oranında doğru tahmin yapılmıştır.")
    print("Grafik ve Veri Yorumları:")
    print(" - Kadın yolcuların (Sex_male=0) hayatta kalma oranının erkeklere göre çok daha yüksek olduğu görülmüştür.")
    print(" - 1. sınıf (Pclass=1) yolcuların hayatta kalma şansı, 3. sınıfa göre belirgin oranda fazladır.")
    print(" - Naive Bayes modeli, Pclass, Fare ve Sex gibi özellikleri birbirlerinden bağımsız kabul ederek gayet tatmin edici bir baseline skoru sunmuştur.")
    print("=" * 50 + "\n")

if __name__ == "__main__":
    base_dir = "/Users/nida/Desktop/YZM0206 Lab08"
    file_path = os.path.join(base_dir, "titanic.csv")
    plot_dir = os.path.join(base_dir, "plots", "titanic")
    
    df = load_and_inspect_data(file_path)
    data_analysis(df)
    data_visualization(df, plot_dir)
    df_clean = preprocess_data(df)
    correlation_analysis(df_clean, plot_dir)
    acc = train_and_evaluate(df_clean, plot_dir)
    print_conclusion(acc)
