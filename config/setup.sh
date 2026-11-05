#!/bin/bash
set -e  # herhangi bir hata olursa scripti durdur

echo "=== 1. Repo klonlanıyor ==="
git clone https://github.com/gkw0010/EndoChat
cd EndoChat

echo "=== 2. Python sanal ortamı oluşturuluyor ==="
python3 -m venv endochat_env
source endochat_env/bin/activate

echo "=== 3. Torch, GPU'ya uygun şekilde kuruluyor (requirements.txt'teki eski versiyon yerine) ==="
pip install torch torchvision torchaudio

echo "=== 4. Torch/torchvision/torchaudio satırları hariç, geri kalan bağımlılıklar kuruluyor ==="
grep -v -E "^--extra-index-url|^torch==|^torchvision==|^torchaudio==" requirements.txt > requirements_fixed.txt
pip install -r requirements_fixed.txt

echo "=== 5. LLaMA2-Accessory paketi kuruluyor ==="
pip install -e .

echo "=== 6. Hugging Face Hub kuruluyor ve checkpoint indiriliyor ==="
pip install huggingface_hub
python3 -c "
from huggingface_hub import snapshot_download
path = snapshot_download(repo_id='jwang01/endochat', local_dir='./endochat_checkpoint')
print('Checkpoint indirildi:', path)
"

echo "=== 7. OpenCV ve diğer video işleme kütüphaneleri kuruluyor ==="
pip install opencv-python

echo "=== KURULUM TAMAMLANDI ==="
