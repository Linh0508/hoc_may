import pandas as pd
import numpy as np
import re
import joblib
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(filepath='spam.csv'):
    """Tải và tiền xử lý dữ liệu."""
    try:
        df = pd.read_csv(filepath, encoding='latin-1', header=0)
        df = df.rename(columns={'sms': 'text', 'label': 'label'})
        df = df.dropna()
        df['label'] = df['label'].map({0: 'ham', 1: 'spam'})
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file '{filepath}'. Vui lòng tải file và đặt vào cùng thư mục.")
        return None
    return df

def preprocess_text(text):
    """Làm sạch văn bản."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def evaluate_vectorization_methods(df):
    """
    So sánh các phương pháp vector hóa và trả về phương pháp tốt nhất.
    """
    cleaned_texts = df['cleaned_text'].tolist()
    y = df['label'].map({'ham': 0, 'spam': 1})
    
    vectorization_methods = {
        'BoW': CountVectorizer(),
        'TF-IDF': TfidfVectorizer(),
        'Sentence Embeddings': SentenceTransformer('all-MiniLM-L6-v2')
    }

    results = []
    best_method = None
    best_accuracy = 0
    best_vectorizer = None

    print("\n--- Bắt đầu so sánh các phương pháp vector hóa ---")
    for name, vectorizer in vectorization_methods.items():
        print(f"\nĐang đánh giá phương pháp: {name}")
        
        try:
            if name == 'Sentence Embeddings':
                X = vectorizer.encode(cleaned_texts)
            else:
                X = vectorizer.fit_transform(cleaned_texts).toarray()

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            model = GaussianNB()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            accuracy = accuracy_score(y_test, y_pred)
            
            results.append({
                'Phương pháp': name,
                'Accuracy': accuracy
            })

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_method = name
                best_vectorizer = vectorizer
        
        except Exception as e:
            print(f"Lỗi khi đánh giá phương pháp {name}: {e}")
            continue

    results_df = pd.DataFrame(results)
    print("\n--- Bảng Tổng hợp Độ chính xác Phương pháp Vector Hóa ---")
    print(results_df)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Phương pháp', y='Accuracy', data=results_df)
    plt.title('So sánh Độ chính xác giữa các Phương pháp Vector Hóa')
    plt.ylabel('Độ chính xác')
    plt.xlabel('Phương pháp')
    plt.ylim(0.0, 1.0) # Thay đổi giới hạn trục y
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

    return best_method, best_vectorizer

def train_and_evaluate_models(X, y):
    """
    Huấn luyện và đánh giá 3 mô hình phân loại, sau đó trực quan hóa.
    """
    y_mapped = y.map({'ham': 0, 'spam': 1})
    X_train, X_test, y_train, y_test = train_test_split(X, y_mapped, test_size=0.2, random_state=42, stratify=y_mapped)

    models = {
        'Naive Bayes': GaussianNB(),
        'KNN': KNeighborsClassifier(),
        'Decision Tree': DecisionTreeClassifier(random_state=42)
    }

    results = []
    best_model_name = None
    best_accuracy = 0
    best_model = None

    print("\n--- Bắt đầu huấn luyện và đánh giá các mô hình phân loại ---")
    for name, model in models.items():
        print(f"\nĐang đánh giá mô hình: {name}")
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        results.append({
            'Mô hình': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-score': f1,
            'model_object': model
        })

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = name
            best_model = model

    results_df = pd.DataFrame(results)
    print("\n--- Bảng Tổng hợp Kết quả Mô hình ---")
    print(results_df[['Mô hình', 'Accuracy', 'Precision', 'Recall', 'F1-score']])

    results_melt = results_df.melt(id_vars='Mô hình', value_vars=['Accuracy', 'Precision', 'Recall', 'F1-score'],
                                   var_name='Metric', value_name='Score')

    plt.figure(figsize=(12, 7))
    sns.barplot(x='Mô hình', y='Score', hue='Metric', data=results_melt)
    plt.title('So sánh Hiệu suất Các Mô hình Phân loại')
    plt.ylabel('Điểm số')
    plt.xlabel('Mô hình')
    plt.ylim(0.0, 1.0) # Thay đổi giới hạn trục y
    plt.legend(title='Chỉ số')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()
    
    return best_model, best_model_name, X_test, y_test

def main():
    """Hàm điều phối chính của chương trình."""
    df = load_data()
    if df is None:
        return
        
    df['cleaned_text'] = df['text'].apply(preprocess_text)
    
    # Hiển thị dữ liệu làm sạch
    print("--- Dữ liệu đã được làm sạch ---")
    print(df[['text', 'cleaned_text', 'label']].head())
    
    # BƯỚC 1: LỰA CHỌN PHƯƠNG PHÁP VECTOR HÓA TỐT NHẤT VÀ TRỰC QUAN HÓA
    best_vectorizer_method, best_vectorizer = evaluate_vectorization_methods(df)
    
    if best_vectorizer_method:
        print(f"\nPhương pháp vector hóa tốt nhất là: **{best_vectorizer_method}**")
    else:
        print("Không thể xác định phương pháp vector hóa tốt nhất. Chương trình kết thúc.")
        return

    # BƯỚC 2: HUẤN LUYỆN VÀ ĐÁNH GIÁ CÁC MÔ HÌNH VỚI PHƯƠNG PHÁP TỐT NHẤT VÀ TRỰC QUAN HÓA
    print(f"\n--- Đang vector hóa dữ liệu bằng phương pháp tốt nhất ({best_vectorizer_method}) ---")
    
    cleaned_texts = df['cleaned_text'].tolist()
    if best_vectorizer_method == 'Sentence Embeddings':
        X = best_vectorizer.encode(cleaned_texts)
    else:
        X = best_vectorizer.fit_transform(cleaned_texts).toarray()
    
    best_model, best_model_name, X_test, y_test = train_and_evaluate_models(X, df['label'])

    # BƯỚC 3: LƯU MÔ HÌNH VÀ VECTORIZER TỐI ƯU NHẤT
    if best_model_name:
        final_accuracy = accuracy_score(best_model.predict(X_test), y_test)
        print(f"\n Mô hình tối ưu nhất cho bài toán của bạn là: **{best_model_name}** với độ chính xác **{final_accuracy:.4f}**")
        
        try:
            joblib.dump(best_model, 'best_model.pkl')
            joblib.dump(best_vectorizer, 'best_vectorizer.pkl')
            print(f"Đã lưu mô hình tối ưu ({best_model_name}) và vectorizer tốt nhất ({best_vectorizer_method}) vào file.")
        except Exception as e:
            print(f"Lỗi khi lưu mô hình: {e}")

if __name__ == '__main__':
    main()