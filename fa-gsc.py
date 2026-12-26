from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
import torch
from utils import *
from tqdm import tqdm
from scipy.stats import truncnorm
import os

def set_all_seeds(seed: int = 42, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多个GPU
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"All random seeds set to {seed}, deterministic={deterministic}")
set_all_seeds(42, deterministic=True)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
Fla = torch.nn.Flatten(0,1) 
num_classes = 20

train_features = torch.load('./features/train_features.pt')
train_labels = torch.load('./features/train_labels.pt').reshape(150,-1)
print(train_features.shape)
print(train_labels.shape) 
test_features = torch.load('./features/test_features.pt')
test_labels = torch.load('./features/test_labels.pt')
print(test_features.shape)
print(test_labels.shape) 

a  = test_labels.unique()
que = torch.where(test_labels<a[num_classes-1])[0]
test_features = test_features[que]
test_labels = test_labels[que]

print(f"训练特征尺寸: {train_features.shape}")
print(f"训练标签尺寸: {train_labels.shape}")
print(f"测试特征尺寸: {test_features.shape}")                                                                                      
print(f"测试标签尺寸: {test_labels.shape}")
print("数据加载完成...")
#########################################################################
# 特征生成
train_feature_expand = []
train_label_expand = []

for i in tqdm(range(num_classes), desc="生成增强特征"): 
    feature = train_features[i][:4]  # 使用每个类别的前n个样本
    feature = project(feature)
    feature_e = gene_multi(feature, times=10, f=0.5, loop=10)                             
    feature = torch.cat((feature, feature_e), 0)
    train_feature_expand.append(feature)  
    train_label_expand.extend([train_labels[i][0]] * feature.shape[0])
# 展平特征和标签
train_features = Fla(torch.stack(train_feature_expand))
train_labels = torch.tensor(train_label_expand)
print(f"增强后训练特征尺寸: {train_features.shape}")
print(f"增强后训练标签尺寸: {train_labels.shape}") 
##########################################################################   
# 处理测试特征
test_features = project(test_features)
clf = RandomForestClassifier()
print("训练分类器...")
clf.fit(train_features.cpu().numpy(), train_labels.cpu().numpy())
# 测试分类器
print("测试分类器...")
accuracy = clf.score(test_features.cpu().numpy(), test_labels.cpu().numpy())
print(f"测试集准确率: {accuracy:.2%}")