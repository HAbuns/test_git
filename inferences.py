import torch
from PIL import Image
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
import matplotlib.pyplot as plt
import requests

# Sử dụng GPU MPS nếu có
device = torch.device("cpu")
print(f"Using device: {device}")

# Constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def load_image(image_file, input_size=448):
    image = Image.open(image_file).convert('RGB')
    transform = build_transform(input_size)
    image = image.resize((input_size, input_size))
    pixel_value = transform(image).unsqueeze(0)
    return pixel_value

# Bước tải ảnh
img_url = "https://quynhontourist.com/wp-content/uploads/2021/03/ho-so-nang-luc-quy-nhon-tourist-quynhontourist-1.jpg"
img_path = "test.jpg"
with open(img_path, 'wb') as f:
    f.write(requests.get(img_url).content)

# Load model
model_name = "5CD-AI/Vintern-1B-v3_5"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
model = AutoModel.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    trust_remote_code=True,
    low_cpu_mem_usage=True,
    use_flash_attn=False
).to(device).eval()

# Load image
plt.imshow(Image.open(img_path))
plt.axis("off")
plt.show()

pixel_values = load_image(img_path).to(torch.float32).to(device)

# Prompt
question = "<image>\nMô tả hình ảnh một cách chi tiết trả về dạng markdown."
generation_config = dict(max_new_tokens=512, do_sample=False, num_beams=3, repetition_penalty=3.5)

response = model.chat(tokenizer, pixel_values, question, generation_config)
print(f'User: {question}\nAssistant: {response}')
