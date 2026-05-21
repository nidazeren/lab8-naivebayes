import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, recall_score, f1_score
import string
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
    
    try:
        df = pd.read_csv(file_path)
        print("Spam veri seti başarıyla yüklendi!")
        print(f"Veri Seti Boyutu: {df.shape[0]} satır, {df.shape[1]} sütun\n")
        print("İlk 5 Satır:")
        print(df.head(), "\n")
        return df
    except Exception as e:
        print(f"Hata: {e}")
        return None

# ==============================================================================
# 2. VERİ GÖRSELLEŞTİRME VE İSTATİSTİK
# ==============================================================================
def data_visualization(df, plot_dir):
    print("=" * 50)
    print("2. VERİ GÖRSELLEŞTİRME")
    print("=" * 50)
    
    create_dir(plot_dir)
    
    # Sınıf Dağılımı
    plt.figure(figsize=(7, 5))
    sns.countplot(x='Category', data=df, palette='Set1')
    plt.title('Spam / Normal (Ham) Dağılımı', fontsize=14)
    plt.savefig(os.path.join(plot_dir, '1_spam_distribution.png'))
    plt.close()
    
    print(f" - Sınıf dağılım grafiği kaydedildi: {plot_dir}/1_spam_distribution.png")
    
    # Kategori bazlı mesaj uzunlukları
    df['Message_Length'] = df['Message'].apply(len)
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x='Message_Length', hue='Category', kde=True, bins=50, palette='Set1')
    plt.title('Kategoriye Göre Mesaj Uzunluğu Dağılımı', fontsize=14)
    plt.xlim(0, 300)
    plt.savefig(os.path.join(plot_dir, '2_message_length_distribution.png'))
    plt.close()
    print(f" - Mesaj uzunluğu dağılım grafiği kaydedildi: {plot_dir}/2_message_length_distribution.png")

# ==============================================================================
# 3. TEXT PREPROCESSING (METİN ÖN İŞLEME)
# ==============================================================================
def text_preprocessing(text):
    # 1. Lowercase (Küçük harfe çevirme)
    text = text.lower()
    
    # 2. Noktalama işaretlerini temizleme
    text = "".join([char for char in text if char not in string.punctuation])
    
    return text

def preprocess_and_vectorize(df):
    print("\n" + "=" * 50)
    print("3. METİN ÖN İŞLEME (NLP PIPELINE)")
    print("=" * 50)
    
    print(" - Metinler küçük harfe çevriliyor ve noktalama işaretleri temizleniyor...")
    df['Clean_Message'] = df['Message'].apply(text_preprocessing)
    
    # Hedef Değişkeni Sayısallaştırma (Spam=1, Ham=0)
    df['Label'] = df['Category'].map({'spam': 1, 'ham': 0})
    
    print(" - TF-IDF Vectorizer uygulanıyor (Maksimum özellik: 2000)...")
    tfidf = TfidfVectorizer(max_features=2000, stop_words='english')
    
    # Sparse Matrix oluşturma
    X_sparse = tfidf.fit_transform(df['Clean_Message'])
    
    # GaussianNB dense matrix (yoğun matris) gerektirir!
    # Bu dönüşüm işlemi bellek kullanır, bu yüzden max_features 2000 olarak sınırlandırıldı.
    print(" - Gaussian Naive Bayes için Sparse Matris -> Dense Matris dönüşümü yapılıyor...")
    X_dense = X_sparse.toarray()
    
    y = df['Label']
    
    # En sık geçen kelimeleri bulma
    feature_names = tfidf.get_feature_names_out()
    sum_tfidf = X_dense.sum(axis=0)
    word_freq = pd.DataFrame({'Kelime': feature_names, 'Frekans Skoru': sum_tfidf})
    word_freq = word_freq.sort_values(by='Frekans Skoru', ascending=False)
    
    print("\nEn Sık Geçen (TF-IDF Skoru En Yüksek) 10 Kelime:")
    print(word_freq.head(10).to_string(index=False))
    
    return X_dense, y, df, tfidf

# ==============================================================================
# 4. MODEL EĞİTİMİ VE DEĞERLENDİRME
# ==============================================================================
def train_and_evaluate(X, y, df, plot_dir):
    print("\n" + "=" * 50)
    print("4. MODEL EĞİTİMİ VE DEĞERLENDİRME")
    print("=" * 50)
    
    # Train/Test Ayrımı
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(X, y, df.index, test_size=0.20, random_state=42, stratify=y)
    print(f" - Train/Test Split: %80 Eğitim ({X_train.shape[0]}), %20 Test ({X_test.shape[0]})")
    
    # Gaussian Naive Bayes
    gnb = GaussianNB()
    print(" - Gaussian Naive Bayes modeli eğitiliyor...")
    gnb.fit(X_train, y_train)
    
    print(" - Tahminler yapılıyor...")
    y_pred = gnb.predict(X_test)
    
    # Metrikler
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\nModel Performans Metrikleri:")
    print(f" - Accuracy (Doğruluk) : {accuracy * 100:.2f}%")
    print(f" - Precision (Kesinlik): {precision * 100:.2f}%")
    print(f" - Recall (Duyarlılık) : {recall * 100:.2f}%")
    print(f" - F1-Score            : {f1 * 100:.2f}%")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', cbar=False)
    plt.title('Karmaşıklık Matrisi (Spam = 1, Ham = 0)', fontsize=14)
    plt.xlabel('Tahmin', fontsize=12)
    plt.ylabel('Gerçek', fontsize=12)
    plt.savefig(os.path.join(plot_dir, '3_confusion_matrix.png'))
    plt.close()
    
    # Yanlış Sınıflandırılan Örnekler
    print("\nYanlış Sınıflandırılan Bazı Örnekler:")
    misclassified_idx = idx_test[y_test != y_pred]
    if len(misclassified_idx) > 0:
        misclassified_samples = df.loc[misclassified_idx, ['Category', 'Message']].head(3)
        for idx, row in misclassified_samples.iterrows():
            print(f"Gerçek: {row['Category']} | Tahmin Edilen: {'spam' if row['Category']=='ham' else 'ham'}")
            print(f"Mesaj: {row['Message'][:100]}...\n")
    else:
        print("Yanlış sınıflandırma bulunamadı.")
        
    return accuracy

# ==============================================================================
# 5. SONUÇ VE DEĞERLENDİRME
# ==============================================================================
def print_conclusion(accuracy):
    print("\n" + "=" * 50)
    print("GENEL SONUÇ VE MODEL DEĞERLENDİRMESİ")
    print("=" * 50)
    print(f"Spam filtreleme işleminde Gaussian Naive Bayes modeli %{accuracy*100:.2f} doğruluk üretmiştir.")
    print("Metin İşleme Yorumları:")
    print(" - Metin (Text) sınıflandırma problemleri için normalde Multinomial Naive Bayes (MultinomialNB) tercih edilir, çünkü sparse matrislerle çok daha hızlı çalışır.")
    print(" - GaussianNB kullanılması istendiği için TF-IDF çıktısı '.toarray()' ile yoğun(dense) matrise çevrilmiştir. Bu işlem yüksek boyutlu metinlerde bellek kullanımını dramatik şekilde artırır.")
    print("Performans Yorumu:")
    print(" - Naive Bayes kelimelerin geçiş sırasını (cümle yapısını) önemsemez ('Bag of Words' mantığı). Sadece belirli kelimelerin spam içinde geçme olasılığına bakar.")
    print(" - Precision değeri Spam filtrelerinde kritik önemdedir. Çünkü normal bir e-postanın spam'e düşmesini (False Positive) istemeyiz.")
    print("=" * 50 + "\n")

if __name__ == "__main__":
    base_dir = "/Users/nida/Desktop/YZM0206 Lab08"
    file_path = os.path.join(base_dir, "spam.csv")
    plot_dir = os.path.join(base_dir, "plots", "spam_detection")
    
    df = load_and_inspect_data(file_path)
    
    if df is not None:
        data_visualization(df, plot_dir)
        X_dense, y, df_processed, tfidf_model = preprocess_and_vectorize(df)
        acc = train_and_evaluate(X_dense, y, df_processed, plot_dir)
        print_conclusion(acc)
