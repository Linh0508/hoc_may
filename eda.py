import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re

# Khắc phục lỗi hiển thị phông chữ Unicode (đối với môi trường Windows/Linux)
# Thêm dòng này để matplotlib sử dụng phông chữ hỗ trợ Unicode
plt.rcParams['font.family'] = 'DejaVu Sans'

# Tải dữ liệu từ file CSV
try:
    # Sửa lại để phù hợp với cấu trúc file dữ liệu mới
    # header=0 để chỉ định hàng đầu tiên là tiêu đề cột
    df = pd.read_csv('spam.csv', encoding='latin-1', header=0)
    
    # Đổi tên cột cho dễ đọc hơn
    df = df.rename(columns={'sms': 'text', 'label': 'label'})
    
    # Chuyển đổi nhãn từ số (0, 1) sang chuỗi ('ham', 'spam')
    df['label'] = df['label'].map({0: 'ham', 1: 'spam'})
    
except FileNotFoundError:
    print("Lỗi: Không tìm thấy file 'spam.csv'. Vui lòng tải file và đặt vào cùng thư mục.")
    exit()

# Bổ sung: Chuyển đổi tất cả các giá trị trong cột 'text' sang chuỗi để tránh lỗi TypeError
df['text'] = df['text'].astype(str)

# Làm sạch dữ liệu để loại bỏ các ký tự đặc biệt không mong muốn
def clean_text(text):
    # Loại bỏ các ký tự không phải chữ cái, số, hoặc khoảng trắng
    text = re.sub(r'[^\x00-\x7F]+', '', text) 
    return text

df['text'] = df['text'].apply(clean_text)


# 1. Phân tích phân bố nhãn
print("Đang tạo biểu đồ phân bố nhãn...")
label_counts = df['label'].value_counts()

# Tạo một figure với hai subplot để hiển thị cả biểu đồ cột và biểu đồ tròn
plt.figure(figsize=(12, 5))

# Biểu đồ cột
plt.subplot(1, 2, 1)
sns.countplot(x='label', data=df)
plt.title('Phân bố nhãn (Biểu đồ cột)')
plt.ylabel('Số lượng')
plt.xlabel('Nhãn')

# Biểu đồ tròn
plt.subplot(1, 2, 2)
plt.pie(label_counts, labels=label_counts.index, autopct='%1.1f%%', startangle=90, colors=['#66b3ff', '#ff9999'])
plt.title('Phân bố nhãn (Biểu đồ tròn)')
plt.axis('equal') # Đảm bảo biểu đồ tròn không bị méo

plt.tight_layout()
plt.show()

# 2. Phân tích độ dài tin nhắn
print("Đang tạo biểu đồ phân bố độ dài tin nhắn...")
df['length'] = df['text'].apply(len)
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='length', hue='label', multiple='stack', bins=50)
plt.title('Phân bố độ dài tin nhắn')
plt.xlabel('Độ dài tin nhắn')
plt.ylabel('Số lượng')
plt.show()

# 3. Phân tích từ khóa phổ biến
print("Đang tạo Word Cloud cho tin nhắn Spam và Ham...")
# Tiền xử lý văn bản cho Word Cloud
def preprocess_for_wordcloud(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

spam_text = " ".join(df[df.label == 'spam']['text'].apply(preprocess_for_wordcloud))
ham_text = " ".join(df[df.label == 'ham']['text'].apply(preprocess_for_wordcloud))

# Tạo Word Cloud cho Spam
spam_wordcloud = WordCloud(width=800, height=400, background_color='white').generate(spam_text)
plt.figure(figsize=(10, 5))
plt.imshow(spam_wordcloud, interpolation='bilinear')
plt.title('Word Cloud - Tin nhắn Rác (Spam)')
plt.axis('off')
plt.show()

# Tạo Word Cloud cho Ham
ham_wordcloud = WordCloud(width=800, height=400, background_color='white').generate(ham_text)
plt.figure(figsize=(10, 5))
plt.imshow(ham_wordcloud, interpolation='bilinear')
plt.title('Word Cloud - Tin nhắn Hợp lệ (Ham)')
plt.axis('off')
plt.show()
