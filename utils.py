import shapeSpace_1
import torch
import random                             
import numpy as np
from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from scipy import stats
import math
Fla = torch.nn.Flatten(0,1) 
import os
from torch.distributions import Normal,Uniform
from scipy.stats import truncnorm
def project(gen_logits):
    gen_logits = gen_logits.unsqueeze(2).repeat_interleave(2, dim=2)
    mean = torch.mean(gen_logits, dim=1)
    mean = mean.repeat_interleave(gen_logits.shape[1], dim=0).reshape(gen_logits.shape[0], gen_logits.shape[1], gen_logits.shape[2])
    gen_logits = gen_logits - mean
    gen_logits = gen_logits.reshape(gen_logits.shape[0], -1)
    norm = torch.linalg.norm(gen_logits, dim=1, keepdim=True)
    gen_logits = gen_logits / (norm)
    return gen_logits

def getShapeSpaceDistance(FirP, SecP):
    InnProd = torch.matmul(FirP, SecP.T)
    InnProd = torch.clamp(InnProd, -1, 1)
    dist = torch.arccos(InnProd)
    return dist

def get_init1_tensor(data):
    # 计算数据点之间的欧几里得距离
    dist_matrix = torch.cdist(data, data, p=2)  # 使用 PyTorch 的 cdist
    avg_distances = dist_matrix.mean(dim=1)  # 计算每个点的平均距离
    max_avg_distance_index = torch.argmax(avg_distances)  # 选择最大平均距离的点
    return [int(max_avg_distance_index)]
    
def greedy_diverse_selection(data, num_samples):
    n_classes, n_samples_per_class, feature_dim = data.shape
    selected_data = []
    for i in range(n_classes):
        class_data = data[i] 
        distance_matrix = torch.cdist(class_data, class_data, p=2)
        selected_indices = get_init1_tensor(class_data)
        while len(selected_indices) < num_samples:
            remaining_indices = list(set(range(n_samples_per_class)) - set(selected_indices))
            max_dist = -1
            next_index = -1
            for index in remaining_indices:
                min_dist_to_selected = distance_matrix[index, selected_indices].min().item()
                if min_dist_to_selected > max_dist:
                    max_dist = min_dist_to_selected
                    next_index = index
            selected_indices.append(next_index)
        selected_data.append(class_data[selected_indices])
    return torch.stack(selected_data)

def gene_multi(feas,times,f,loop):
    aa = []
    for j in range(loop):
        features_e = gene(feas,times,f)
        aa.append(features_e)
    aa = Fla(torch.stack(aa))
    aa = greedy_diverse_selection(aa.unsqueeze(0),200
                                #   int(feas.shape[0]*20)
                                  )
    return aa.squeeze(0)

def gene(feas,times,f):
    feas = feas.float()
    feas_multi = aug(feas, feas.shape[0],times)
    dists = []
    for i in range(feas_multi.shape[0]):
        d = 0
        for j in range(feas.shape[0]):
            d+=getShapeSpaceDistance(feas_multi[i], feas[j])
        dists.append(d) 
    dists = torch.stack(dists)
    _,ind = torch.sort(dists,descending=True)
    ind = ind[int(len(ind) * f):]
    # ind = ind[int(len(ind) * f):int(len(ind) * (f+0.1)):]
    dists = torch.index_select(feas_multi,0,ind)
    return dists

def generate_divergence_factors(size, sigma=5.0, seed=None):
    """生成发散因子 gamma = 1 + sigma*z。

    size: 因子数量 N，或输出形状 (T, N)。
    sigma: 非负扰动尺度；为 0 时返回全 1。
    seed: 随机种子，也可传入 NumPy Generator。
    返回范围：[1-sigma, 1+sigma]。
    """
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma 必须是有限的非负数。")

    if sigma == 0:
        return np.ones(size, dtype=float)

    rng = np.random.default_rng(seed)
    z = truncnorm.rvs(
        a=-1.0, b=1.0, loc=0.0, scale=1.0,
        size=size, random_state=rng,
    )
    return 1.0 + sigma * z

def aug(feat_init, batchs, times):
    dir_div = 1.
    batch = batchs
    distr = torch.distributions.dirichlet.Dirichlet(torch.ones(batch) / dir_div, validate_args=None)
    alpha = distr.sample((batch*times,)) #[4, 4]
    a = generate_divergence_factors(size=(batch*times,feat_init.shape[0]), sigma=20, seed=42)
    a = torch.tensor(a)
    inner_embeddings = []
    feat_s = feat_init
    for i in range(batch*times):
        alpha[i] = alpha[i] / (torch.cumsum(alpha[i], dim=0) + 1e-8)
        alpha[i] = a[i]*alpha[i]
        shapeInterp = shapeSpace_1.ShapeInterpolator(feat_s, alpha[i])
        inner_pts = shapeInterp.generate()
        inner_pts = inner_pts.reshape(-1)
        inner_embeddings.append(inner_pts)
    feat_s = torch.stack(inner_embeddings)
    return feat_s
