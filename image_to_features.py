import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import os
from sklearn.neural_network import MLPClassifier

# --- 1. 定义设备 ---
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- 2. 加载 ResNet-101 模型，从本地加载预训练权重 ---
def load_model_from_local():
    # 初始化模型
    model = models.resnet18(pretrained=True)
    model.fc = torch.nn.Identity()  # 去除全连接层
    # 处理多GPU训练保存的权重（移除'module.'前缀）
    if all(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict)
    return model

resnet101 = load_model_from_local().to(device)
resnet101.eval()

# --- 3. 定义图片预处理 ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- 4. 定义提取特征的函数 ---
def extract_features(data_path, batch_size=5):
    dataset = ImageFolder(data_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    features = []
    labels = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            outputs = resnet101(inputs)
            features.append(outputs.cpu())  # 保留为张量
            labels.append(targets)
    features = torch.cat(features)  # 将特征堆叠成张量
    labels = torch.cat(labels)  # 将标签拼接成张量
    return features, labels

# --- 5. 提取训练集和测试集特征 ---
set = 'CUB'
train_path = './data/'+str(set)+'/train'
test_path = './data/'+str(set)+'/test'

# 确保特征目录存在
os.makedirs('./features/'+str(set), exist_ok=True)

# 提取训练集特征和标签
train_features, train_labels = extract_features(train_path)
# 提取测试集特征
test_features, test_labels = extract_features(test_path)

# --- 6. 保存为 .pt 文件 ---
torch.save(train_features, './features/'+str(set)+'/train_features.pt')
torch.save(train_labels, './features/'+str(set)+'/train_labels.pt')
torch.save(test_features, './features/'+str(set)+'/test_features.pt')
torch.save(test_labels, './features/'+str(set)+'/test_labels.pt')

print(train_features.shape)
print(train_labels.shape)
print(test_features.shape)
print(test_labels.shape)

# --- 7. 训练分类器并评估 ---
mlp = MLPClassifier(max_iter=500, hidden_layer_sizes=(), random_state=42)
mlp.fit(train_features.detach().numpy(), train_labels.numpy())

print('testing...')
accuracy = mlp.score(test_features.detach().numpy(), test_labels.numpy())
print("Test set accuracy: {:.2f}%".format(accuracy * 100))
print("Feature extraction completed. Files saved in './features/"+str(set)+"' directory.")