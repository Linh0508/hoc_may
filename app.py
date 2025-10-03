from flask import Flask, request, jsonify, render_template
import joblib
import re
import numpy as np
import os
from collections import Counter
from sentence_transformers import SentenceTransformer

# --- ĐỊNH NGHĨA LẠI CÁC LỚP MÔ HÌNH TÙY CHỈNH ---
# Điều này cần thiết để joblib.load() có thể nhận diện các lớp đã lưu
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

# --- THIẾT LẬP ỨNG DỤNG FLASK ---
app = Flask(__name__)

# Tải mô hình và encoder đã được huấn luyện
try:
    model_knn = joblib.load(os.path.join(os.getcwd(), 'custom_knn_model.pkl'))
    model_encoder = joblib.load(os.path.join(os.getcwd(), 'sentence_encoder.pkl'))
    print("Mô hình được tải thành công") 
except FileNotFoundError as e:
    print(f"Lỗi: Không tìm thấy file mô hình. Vui lòng đảm bảo các file 'custom_knn_model.pkl' và 'sentence_encoder.pkl' tồn tại trong cùng thư mục với file app.py.")
    print(e)
    # Thoát ứng dụng nếu không tìm thấy file
    exit()

# Hàm tiền xử lý văn bản
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Route cho trang chủ, trả về giao diện HTML
@app.route('/')
def index():
    return render_template('index.html')

# Route API để dự đoán
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        message = data.get('message', '')

        if not message or not isinstance(message, str):
            return jsonify({'error': 'Vui lòng nhập một chuỗi tin nhắn hợp lệ!'}), 400

        # Tiền xử lý tin nhắn
        cleaned_message = preprocess_text(message)

        # Vector hóa tin nhắn mới bằng encoder đã lưu
        message_embedding = model_encoder.encode([cleaned_message])

        # Dự đoán bằng mô hình KNN đã lưu
        prediction = model_knn.predict(message_embedding)
        
        # Ánh xạ dự đoán số (0, 1) sang nhãn ('ham', 'spam')
        prediction_label = "ham" if prediction[0] == 0 else "spam"

        return jsonify({'prediction': prediction_label})

    except Exception as e:
        # Ghi log lỗi để dễ gỡ lỗi hơn
        print(f"Lỗi xảy ra trong quá trình dự đoán: {e}")
        return jsonify({'error': 'Đã xảy ra lỗi trong quá trình xử lý. Vui lòng thử lại.'}), 500

if __name__ == '__main__':
    app.run(debug=True)