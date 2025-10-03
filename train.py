import pandas as pd
import numpy as np
import re
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import time
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
import seaborn as sns

# --- PHẦN 1: XÂY DỰNG MÔ HÌNH VÀ CÁC CHỨC NĂNG TÙY CHỈNH ---
class CustomKNN:
    """
    Một triển khai đơn giản của K-Nearest Neighbors từ đầu.
    """
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        self.classes_ = np.unique(y)

    def _euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2)**2))

    def _predict(self, x_test_sample):
        distances = [self._euclidean_distance(x_test_sample, x_train_sample) for x_train_sample in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        # Sửa lỗi KeyError bằng cách sử dụng .iloc để truy cập theo vị trí
        k_nearest_labels = [self.y_train.iloc[i] for i in k_indices]
        
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]

    def predict(self, X_test):
        y_pred = [self._predict(x) for x in X_test]
        return np.array(y_pred)

class CustomSentenceTransformer:
    """
    Lớp giả lập cho SentenceTransformer để có thể lưu và tải.
    """
    def __init__(self, model_name_or_path='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name_or_path)

    def encode(self, sentences):
        return self.model.encode(sentences)
        
# --- PHẦN 2: CÁC HÀM XỬ LÝ CHÍNH ---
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

def vectorize_data(df, encoder):
    """Vector hóa cột văn bản của DataFrame bằng Sentence-Transformers."""
    print("Đang vector hóa văn bản...")
    sentence_embeddings = encoder.encode(df['cleaned_text'].tolist())
    print("Đã vector hóa xong.")
    return sentence_embeddings

def visualize_evaluation(report_dict, cm, target_names):
    """Trực quan hóa báo cáo phân loại và ma trận nhầm lẫn."""
    print("\nĐang tạo biểu đồ trực quan...")

    # Biểu đồ Báo cáo Phân loại
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # 1. Biểu đồ cột cho Báo cáo Phân loại
    # Chuyển đổi báo cáo thành DataFrame và chỉ lấy các hàng cần thiết
    report_df = pd.DataFrame(report_dict).T.iloc[:-1, :] 
    report_df.drop('support', axis=1, inplace=True) 

    report_df.plot(kind='bar', ax=axes[0], rot=0)
    axes[0].set_title('Báo cáo Phân loại')
    axes[0].set_ylabel('Điểm số')
    axes[0].set_ylim(0, 1.1)
    for p in axes[0].patches:
        axes[0].annotate(f'{p.get_height():.2f}', (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='center', xytext=(0, 10), textcoords='offset points')
    axes[0].legend(title='Metrics')
    axes[0].grid(axis='y', linestyle='--', alpha=0.7)

    # 2. Biểu đồ nhiệt cho Ma trận Nhầm lẫn
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=['Dự đoán Ham', 'Dự đoán Spam'],
                yticklabels=['Thực tế Ham', 'Thực tế Spam'])
    axes[1].set_title('Ma trận Nhầm lẫn')
    axes[1].set_ylabel('Nhãn Thực tế')
    axes[1].set_xlabel('Nhãn Dự đoán')
    
    plt.tight_layout()
    plt.show()

def train_and_evaluate(X, y):
    """
    Tách dữ liệu, huấn luyện mô hình KNN và đánh giá.
    """
    y_mapped = y.map({'ham': 0, 'spam': 1})
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_mapped, test_size=0.2, random_state=42, stratify=y_mapped)

    print("\nĐang huấn luyện mô hình KNN tùy chỉnh...")
    model_knn = CustomKNN(k=5)
    model_knn.fit(X_train, y_train)
    print("Đã huấn luyện xong.")

    # Đánh giá mô hình
    y_pred = model_knn.predict(X_test)
    
    print("\n--- Báo cáo Đánh giá Mô hình KNN Tùy chỉnh ---")
    
    # In ra độ chính xác của mô hình
    print(f"Độ chính xác của mô hình là: {accuracy_score(y_test, y_pred):.4f}")
    
    # In báo cáo phân loại đầy đủ ra console (có đủ các chỉ số)
    print("\nBáo cáo Phân loại:")
    print(classification_report(y_test, y_pred, target_names=['ham', 'spam']))
    
    # Ma trận nhầm lẫn
    print("\nMa trận Nhầm lẫn:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=['Thực tế Ham', 'Thực tế Spam'], columns=['Dự đoán Ham', 'Dự đoán Spam'])
    print(cm_df)

    # Lấy báo cáo dạng từ điển để vẽ biểu đồ
    report_dict = classification_report(y_test, y_pred, target_names=['ham', 'spam'], output_dict=True)
    
    # Trực quan hóa kết quả
    visualize_evaluation(report_dict, cm, target_names=['ham', 'spam'])
    
    return model_knn

def main():
    """Hàm điều phối chính của chương trình."""
    # 1. Tải và làm sạch dữ liệu
    df = load_data()
    if df is None:
        return
        
    df['cleaned_text'] = df['text'].apply(preprocess_text)

    # 2. Vector hóa
    print(f"\nĐang tải mô hình Sentence-Transformers...")
    encoder = CustomSentenceTransformer()
    print("Đã tải xong.")
    
    X = vectorize_data(df, encoder)
    if X is None:
        return

    # 3. Huấn luyện và đánh giá mô hình
    y = df['label']
    model_knn = train_and_evaluate(X, y)

    # 4. Lưu mô hình và encoder
    try:
        joblib.dump(model_knn, 'custom_knn_model.pkl')
        joblib.dump(encoder, 'sentence_encoder.pkl')
        print("\nĐã lưu mô hình KNN tùy chỉnh và encoder vào file.")
    except Exception as e:
        print(f"\nLỗi khi lưu mô hình: {e}")

if __name__ == '__main__':
    main()