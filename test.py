import torch

# Bước 1: Kiểm tra xem PyTorch có phát hiện CUDA không
print(torch.__version__)
print(torch.cuda.is_available())

# Bước 2: Kiểm tra phiên bản CUDA mà PyTorch đã được compile với
print(torch.version.cuda)

# Bước 3: Kiểm tra xem cuDNN có được bật không
print(torch.backends.cudnn.enabled)