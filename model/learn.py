# 导入必要的库
from transformers import BertModel, BertTokenizer # Hugging Face Transformers 库，用于加载预训练的 BERT 模型
import numpy as np # NumPy 用于数值计算，特别是数组操作
import torch # PyTorch 深度学习框架
from torch.utils.data import Dataset, DataLoader # PyTorch 工具，用于创建自定义数据集和数据加载器
from sklearn.model_selection import train_test_split # Scikit-learn 用于划分训练集和测试集
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer # Scikit-learn 用于标签编码
import os # 操作系统接口，用于文件路径等操作
from sklearn.metrics import f1_score #,accuracy_score # Scikit-learn 用于评估模型性能（F1分数）
import torch.nn as nn # PyTorch 神经网络模块，包含各种层（如线性层、LSTM层等）
from tqdm import tqdm # 一个快速、可扩展的 Python 进度条库
from Bio import SeqIO # Biopython 库，用于处理生物序列数据（如 FASTA 文件）
import pandas as pd # Pandas 库，用于数据处理和分析，特别是 DataFrame

# -------------------- 数据读取与加载 --------------------
# 读取 fasta 序列
def load_fasta(fasta_file):
    """
    从 FASTA 文件中加载蛋白质序列。
    FASTA 格式是一种常见的存储生物序列的文本格式。
    """
    sequences = {} # 初始化一个空字典来存储序列
    # SeqIO.parse 用于逐条解析 FASTA 文件中的记录
    # "fasta" 参数指定了文件格式
    for record in SeqIO.parse(fasta_file, "fasta"):
        # record.id 是序列的标识符，例如 "sp|P12345|ProteinName"
        # .split('|')[1] 通常用于提取 UniProt ID，如 "P12345"
        # str(record.seq) 将序列对象转换为字符串形式
        sequences[record.id.split('|')[1]] = str(record.seq)
    return sequences # 返回包含 ID->序列 映射的字典

# 读取注释表 (tsv 格式: ID, function)
def load_annotations(annotation_file):
    """
    从 TSV (Tab-Separated Values) 文件加载蛋白质功能注释。
    假设 TSV 文件有两列：'Entry' (蛋白质ID) 和 'GO' (Gene Ontology 术语或其他功能标签)。
    """
    # 使用 Pandas 读取 TSV 文件，指定分隔符为制表符 '\t'
    df = pd.read_csv(annotation_file, sep='\t')
    # 一个蛋白质可能有多个功能注释，这里使用 groupby 将相同 'Entry' 的 'GO' 术语合并成一个列表
    annotations = df.groupby('Entry')['GO'].apply(list).to_dict()
    return annotations # 返回包含 ID->[功能列表] 映射的字典

# 标签注释编码
def encode_annotations(annotations):
    """
    将注释字典编码成 one-hot 矩阵 (更准确地说是多标签二值化矩阵)。
    这对于多标签分类任务是必需的，模型通常需要数值形式的标签。

    参数：
        annotations (dict):
            形如 {"P12345": ["GO:00001", "GO:00002"], ...} 的字典。

    返回：
        ids (list): 蛋白质 ID 列表。
        labels_encoded (ndarray): one-hot 编码后的标签数组 (形状为 N_samples x N_classes)。
        mlb (MultiLabelBinarizer): 训练好的 MultiLabelBinarizer 对象，用于反解码或新样本编码。
    """
    ids = list(annotations.keys()) # 获取所有蛋白质 ID
    labels = list(annotations.values()) # 获取所有功能标签列表的列表

    mlb = MultiLabelBinarizer() # 初始化多标签二值化器
    # fit_transform 会学习所有出现过的标签，并将其转换为二值矩阵
    # 例如，如果总共有3个唯一标签 ["A", "B", "C"]
    # 样本1有标签 ["A", "C"] -> [1, 0, 1]
    # 样本2有标签 ["B"]      -> [0, 1, 0]
    labels_encoded = mlb.fit_transform(labels)

    return ids, labels_encoded, mlb # 返回 ID、编码后的标签和二值化器对象

# -------------------- 数据预处理部分 --------------------
# 蛋白质编码
# 加载 ProtBERT (一个在大量蛋白质序列上预训练的 BERT 模型)
# tokenizer：分词器，将蛋白质序列（氨基酸字符串）转换为模型可以理解的 token ID
tokenizer = BertTokenizer.from_pretrained("Rostlab/prot_bert", do_lower_case=False)
# tokmodel：ProtBERT 模型本身，用于从 token ID 生成特征嵌入
tokmodel = BertModel.from_pretrained("Rostlab/prot_bert")

class ProteinDataset(Dataset):
    """
    自定义的 PyTorch 数据集类，用于处理蛋白质序列数据。
    Dataset 类需要实现 __init__, __len__, 和 __getitem__ 方法。
    """
    def __init__(self, sequences, labels, feature_extractor, max_length=1024):
        """
        构造函数。

        参数：
            sequences: 蛋白质序列列表，每个元素为字符串（如 "MKYLL...")
            labels: 标签列表，多分类时为1D数组，多标签时为二维数组 (如 one-hot 编码后的)
            feature_extractor: 特征提取函数（如此处定义的 extract_protbert_features）
            max_length: 序列最大长度（ProtBERT 本身有约 4000 的限制，但这里设为 1024，可能是为了减少计算量或符合特定任务需求）
                        注意：原始注释提到 ProtBERT 限制为 512，这通常指的是 BERT base 模型的标准输入长度，
                        但 ProtBERT 使用的是 BertModel，理论上可以处理更长的序列，但显存和计算时间会增加。
                        这里的 1024 可能是截断长度。
        """
        self.sequences = sequences
        self.labels = labels
        self.feature_extractor = feature_extractor
        self.max_length = max_length
        # 创建一个名为 "features" 的文件夹，如果它还不存在的话，用于缓存提取的特征
        if not os.path.exists("features"):
            os.makedirs("features")

    def __len__(self):
        """返回数据集中的样本数量。"""
        return len(self.sequences)

    def __getitem__(self, idx):
        """
        根据索引 idx 获取一个样本（特征和标签）。
        这是 DataLoader 从数据集中获取数据时调用的方法。
        """
        sequence = self.sequences[idx] # 获取原始蛋白质序列
        label = self.labels[idx] # 获取对应的标签

        # 缓存逻辑：检查特征是否已经计算并保存
        # idx.npy 是一个示例文件名，实际应用中可能需要更鲁棒的命名方式（例如基于序列哈希值）
        feature_file_path = f"features/{idx}.npy"
        if not os.path.exists(feature_file_path):
            # 如果特征文件不存在，则提取特征
            # 截断长序列到 max_length
            features = self.feature_extractor(sequence[:self.max_length])
            np.save(feature_file_path, features) # 保存特征到 .npy 文件
        else:
            # 如果特征文件已存在，则直接加载
            features = np.load(feature_file_path)

        # 将特征转换为 PyTorch FloatTensor
        # 将标签转换为 PyTorch Tensor，根据是否为多标签选择 float 或 long 类型
        # 多标签通常用 BCEWithLogitsLoss，需要 float 类型的标签 (0.0 或 1.0)
        # 多分类（单标签）通常用 CrossEntropyLoss，需要 long 类型的标签 (0, 1, 2...)
        return torch.FloatTensor(features), torch.tensor(label, dtype=torch.float if self.is_multilabel else torch.long)

    @property # @property 装饰器将一个方法变成一个属性来访问
    def is_multilabel(self):
        """
        判断任务是否为多标签分类。
        检查第一个标签是否是列表或 NumPy 数组，并且其长度大于1。
        """
        # (list, np.ndarray) 检查标签是否是序列类型
        # len(self.labels[0]) > 1 确保它不是单元素列表（这可能仍然是单标签但用列表包装）
        # 严格来说，对于 one-hot 编码的单标签，这个判断也可能为 True。
        # 更准确的判断可能依赖于标签编码方式，或在 prepare_dataloaders 中确定的 multilabel 标志。
        # 不过，如果标签是多标签二值化后的结果 (0/1 数组)，这个判断是合理的。
        return isinstance(self.labels[0], (list, np.ndarray)) and len(self.labels[0]) > 1

# ProtBERT 用法定义
def extract_protbert_features(sequence):
    """
    使用 ProtBERT 模型处理单个蛋白质序列，提取其特征表示。
    """
    # ProtBERT 的 tokenizer 需要氨基酸之间有空格
    sequence = " ".join(list(sequence))
    # 使用 tokenizer 将序列转换为模型输入格式
    # return_tensors="pt" 表示返回 PyTorch tensors
    # padding=True 表示将序列填充到批次中的最大长度
    # truncation=True 表示如果序列超过模型最大长度，则截断它
    inputs = tokenizer(sequence, return_tensors="pt", padding=True, truncation=True, max_length=1024) # 显式设置max_length与Dataset一致
    # tokmodel(**inputs) 将解包后的输入传递给模型
    # torch.no_grad() 表示在此代码块中不计算梯度，因为我们只是在做前向传播提取特征，不是在训练 ProtBERT
    with torch.no_grad():
        outputs = tokmodel(**inputs)
    # outputs.last_hidden_state 是 BERT 模型最后一层的隐藏状态输出
    # 它的形状是 (batch_size, sequence_length, hidden_size)，这里 batch_size=1
    # .mean(dim=1) 在序列长度维度上取平均值（平均池化），得到整个序列的固定大小表示
    # .squeeze() 移除大小为1的维度 (batch_size 维度)
    # .numpy() 将 PyTorch tensor 转换为 NumPy 数组
    return outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    #[CLS] 向量（位置0的嵌入）
    # return outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    # return outputs.last_hidden_state.squeeze(0).numpy() 

# 到此为止 protein 的原始序列通过 ProtBERT 被转译成 AI 可以理解的数学形式（保留特征）
# ProtBERT 的输出是一个 1024 维的向量 (embedding)，代表了整个蛋白质序列的语义信息。

# -------------------- 模型 --------------------

# 定义 BiLSTM+Attention 模型
class BiLSTMAttention(nn.Module):
    """
    一个包含双向 LSTM (BiLSTM) 和 Attention 机制的分类模型。
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, multi_label=False):
        """
        构造函数。
        参数：
            input_dim: 输入特征的维度 (例如 ProtBERT 输出的 1024)。
            hidden_dim: LSTM 隐藏层的维度。
            output_dim: 输出层的维度 (类别数量)。
            num_layers: LSTM 的层数。
            multi_label: 是否为多标签分类，决定最后激活函数的选择。
        """
        super(BiLSTMAttention, self).__init__() # 调用父类 nn.Module 的构造函数
        self.multi_label = multi_label
        # 定义 BiLSTM 层
        # batch_first=True 表示输入和输出张量的第一维是 batch_size (batch, seq_len, feature)
        # bidirectional=True 表示使用双向 LSTM
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, bidirectional=True, batch_first=True)
        # 定义 Attention 机制中的线性层
        # BiLSTM 的输出维度是 hidden_dim * 2 (因为是双向)
        # 这个线性层将 LSTM 的输出映射到一个标量，作为注意力权重的基础
        self.attention = nn.Linear(hidden_dim * 2, 1)
        # 定义全连接层 (分类层)
        # 输入维度是 hidden_dim * 2 (经过 attention 加权平均后的上下文向量维度)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        # 定义激活函数
        # 多标签分类通常使用 Sigmoid (每个类别独立预测概率)
        # 多分类（单标签）通常使用 Softmax (所有类别概率和为1)
        self.activation = nn.Sigmoid() if multi_label else nn.Softmax(dim=1)

    def forward(self, x):
        """
        模型的前向传播过程。
        参数:
            x: 输入张量，形状应为 (batch_size, seq_len, input_dim)。
               对于 ProtBERT 平均池化后的特征，seq_len 可能是 1。
               如果 x 是 (batch_size, input_dim)，需要调整为 (batch_size, 1, input_dim) 以适应 LSTM。
               这里假设 x 已经是 (batch_size, 1, 1024) 或者模型能处理 (batch_size, 1024) 的情况。
               如果 x 是 (batch_size, feature_dim), LSTM期望 (batch, seq_len, feature_dim).
               所以如果输入是 ProtBERT 的 mean pooling 结果 (batch_size, 1024),
               需要 unsqueeze(1) 变成 (batch_size, 1, 1024) 才能给 LSTM。
        """
        # 如果输入 x 的形状是 (batch_size, input_dim)，需要增加一个序列长度维度
        if x.ndim == 2:
            x = x.unsqueeze(1) # (batch_size, input_dim) -> (batch_size, 1, input_dim)

        # LSTM 层
        # lstm_out 形状: (batch, seq_len, hidden_dim*2)
        # _ (h_n, c_n) 是最后一个时间步的隐藏状态和细胞状态，这里我们不用它
        lstm_out, _ = self.lstm(x)

        # Attention 机制
        # self.attention(lstm_out) 形状: (batch, seq_len, 1)
        # torch.softmax 在 seq_len 维度上计算权重，使得权重和为1
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)

        # 计算上下文向量 (context vector)
        # attn_weights * lstm_out 是逐元素相乘 (broadcasting)
        # torch.sum 在 seq_len 维度上求和，得到加权平均的上下文向量
        # context 形状: (batch, hidden_dim*2)
        context = torch.sum(attn_weights * lstm_out, dim=1)

        # 全连接层
        logits = self.fc(context)  # (batch, output_dim)

        # 应用激活函数
        return self.activation(logits)

# 定义 CNN + BiLSTM 模型
class CNN_BiLSTM(nn.Module):
    """
    一个包含一维卷积层 (CNN) 和双向 LSTM (BiLSTM) 的分类模型。
    CNN 用于提取局部特征，LSTM 用于捕捉序列依赖关系。
    """
    def __init__(self, input_dim, hidden_dim, output_dim, kernel_size=3, num_layers=1, multi_label=False):
        """
        构造函数。
        参数：
            input_dim: 输入特征的维度 (例如 ProtBERT 输出的 1024)。
            hidden_dim: CNN 输出通道数和 LSTM 隐藏层的维度。
            output_dim: 输出层的维度 (类别数量)。
            kernel_size: CNN 卷积核大小。
            num_layers: LSTM 的层数。
            multi_label: 是否为多标签分类。
        """
        super(CNN_BiLSTM, self).__init__()
        self.multi_label = multi_label
        # 定义一维卷积层
        # in_channels: 输入通道数 (特征维度)
        # out_channels: 输出通道数 (卷积核数量，也即 hidden_dim)
        # kernel_size: 卷积核大小
        # padding=1: 填充，以保持序列长度 (对于 kernel_size=3)
        self.conv1d = nn.Conv1d(in_channels=input_dim, out_channels=hidden_dim, kernel_size=kernel_size, padding=1)
        # 定义 BiLSTM 层
        # 输入维度是 CNN 的输出通道数 (hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers, bidirectional=True, batch_first=True)
        # 定义全连接层 (分类层)
        # 输入维度是 BiLSTM 输出维度 (hidden_dim * 2)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        # 定义激活函数
        self.activation = nn.Sigmoid() if multi_label else nn.Softmax(dim=1)

    def forward(self, x):
        """
        模型的前向传播过程。
        参数:
            x: 输入张量，形状应为 (batch_size, seq_len, input_dim)。
               同样，如果 x 是 (batch_size, input_dim)，需要调整。
        """
        # 如果输入 x 的形状是 (batch_size, input_dim)，需要增加一个序列长度维度
        if x.ndim == 2:
            x = x.unsqueeze(1) # (batch_size, input_dim) -> (batch_size, 1, input_dim)

        # CNN 层期望的输入形状是 (batch, channels, seq_len)
        # 当前 x 形状是 (batch, seq_len, input_dim)，需要 permute
        x = x.permute(0, 2, 1)  # (batch, input_dim, seq_len)

        # 通过卷积层和 ReLU 激活函数
        cnn_out = torch.relu(self.conv1d(x))  # (batch, hidden_dim, seq_len)

        # 将 CNN 输出调整为 LSTM 期望的输入形状 (batch, seq_len, channels)
        cnn_out = cnn_out.permute(0, 2, 1)  # (batch, seq_len, hidden_dim)

        # 通过 BiLSTM 层
        # lstm_out 形状: (batch, seq_len, hidden_dim*2)
        lstm_out, _ = self.lstm(cnn_out)

        # 取 LSTM 最后一个时间步的输出作为序列的表示
        # lstm_out[:, -1, :] 选择所有 batch 中，最后一个时间步 (seq_len-1) 的所有隐藏状态特征
        logits = self.fc(lstm_out[:, -1, :])  # (batch, output_dim)

        # 应用激活函数
        return self.activation(logits)


# -------------------- 集成模型定义 --------------------
class EnsembleModel(nn.Module):
    """
    集成模型：通过加权投票（软投票）机制结合两个模型的预测结果。
    """
    def __init__(self, modelA, modelB, weightA=0.5, multi_label=False):
        """
        构造函数。
        参数：
            modelA: 第一个模型。
            modelB: 第二个模型。
            weightA: 模型 A 的权重 (模型 B 的权重将是 1 - weightA)。
            multi_label: 是否为多标签分类。
        """
        super(EnsembleModel, self).__init__()
        self.modelA = modelA
        self.modelB = modelB
        self.weightA = weightA
        self.multi_label = multi_label # 这个 multi_label 主要是为了在 forward 中决定是否对多分类结果再做 softmax

    def forward(self, x):
        """
        集成模型的前向传播。
        """
        outA = self.modelA(x) # 获取模型 A 的输出 (概率或 logits)
        outB = self.modelB(x) # 获取模型 B 的输出

        # 加权平均（软投票）
        # 将两个模型的输出按权重加权平均
        combined = self.weightA * outA + (1 - self.weightA) * outB

        # 对于多分类（单标签）任务，如果模型输出的是 logits 或者权重组合后不再是标准概率分布，
        # 可能需要再次应用 softmax 来确保概率和为1。
        # 如果子模型的输出已经是概率 (经过 softmax/sigmoid)，并且是多分类任务，
        # 简单加权平均后的结果可能不再是有效的概率分布（和不为1）。
        # 因此，如果不是多标签任务（即是多分类任务），则对组合结果应用 softmax。
        # 对于多标签任务，每个标签的概率是独立的，所以不需要再做 softmax。
        if not self.multi_label:
            combined = torch.softmax(combined, dim=1)
        return combined


# 到上面为止模型定义好了三种（2个基础模型 + 1个集成模型），然后要去输入数据对模型进行训练了，下面如何实现训练过程

# -------------------- 训练准备 --------------------
def prepare_dataloaders(sequences, labels_raw, batch_size=32, test_size=0.2, val_size=0.1, max_length=1024): # Renamed labels to labels_raw
    """
    准备数据加载器 (DataLoader)。
    包括标签编码、数据集划分 (训练集、验证集、测试集) 和创建 DataLoader 对象。

    返回：train_loader, val_loader, test_loader, num_classes, multilabel
    """
    # 确定是多标签还是单标签，并进行相应编码
    # 这里的 labels_raw 是原始标签，可能是字符串列表的列表 (多标签) 或单个标签的列表 (单标签)
    if isinstance(labels_raw[0], (list, np.ndarray)): # 假设多标签的输入是 list of lists of strings
        mlb = MultiLabelBinarizer()
        labels = mlb.fit_transform(labels_raw) # labels 变成二值化矩阵
        num_classes = len(mlb.classes_) # 类别数量是唯一标签的数量
        multilabel = True
        # 注意：如果想在后续使用 mlb 进行反向转换 (ID 转回标签名)，需要保存 mlb
    else: # 假设单标签的输入是 list of strings/integers
        le = LabelEncoder()
        labels = le.fit_transform(labels_raw) # labels 变成整数编码 (0, 1, 2...)
        num_classes = len(le.classes_) # 类别数量是唯一标签的数量
        multilabel = False
        # 注意：如果想在后续使用 le 进行反向转换，需要保存 le

    # 准备用于 stratify 的标签。对于多标签，stratify 通常比较复杂，可能需要选择一个代表性标签或不使用。
    # sklearn train_test_split 的 stratify 参数在多标签情况下，如果 labels 是多维数组会报错。
    # 一个常见的处理方式是，如果不进行复杂的多标签分层，就设 stratify=None。
    # 或者，如果标签是平衡的，或者数据集足够大，也可以不使用 stratify。
    # 这里代码中直接使用了 labels，如果 labels 是多标签二值化后的二维数组，stratify=labels 会报错。
    # 解决方法：
    # 1. stratify=None
    # 2. 如果单标签，stratify=labels 是可以的。
    # 3. 如果多标签，尝试使用 labels.sum(axis=1) (样本的标签数量) 或其他转换作为分层依据，但这不完美。
    # 假设这里我们处理的是单标签，或者多标签但不使用严格分层，或者 labels 已经被处理成适合分层的形式。
    # 为了代码能跑通，对于多标签，我们暂时假设 stratify=None 或使用一种简化策略。
    # 如果是多标签，下面 stratify=y_temp 和 stratify=labels 会有问题。
    # 我们先假设这是单标签，或者用户会提供适合分层的标签。
    # 一个简单的处理方法是，如果 multilabel=True, 那么 y_stratify=None，否则 y_stratify=labels/y_temp
    y_stratify_temp = labels if not multilabel else None # 用于第一次划分
    
    # 划分数据集：先划分为 训练+验证集 (temp) 和 测试集 (test)
    X_temp, X_test, y_temp, y_test = train_test_split(
        sequences, labels, test_size=test_size, random_state=42, # random_state 保证可复现性
        stratify=y_stratify_temp
    )
    
    # 再从 temp 集中划分为 训练集 (train) 和 验证集 (val)
    # val_size 是相对于原始数据集的比例，所以这里要调整 test_size
    # val_size_in_temp = val_size / (1 - test_size)
    y_stratify_train_val = y_temp if not multilabel else None # 用于第二次划分

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size/(1-test_size), random_state=42,
        stratify=y_stratify_train_val
    )

    # 创建 ProteinDataset 对象
    # 注意：这里的 extract_protbert_features 是作为函数引用传递进去的
    train_dataset = ProteinDataset(X_train, y_train, extract_protbert_features, max_length)
    val_dataset = ProteinDataset(X_val, y_val, extract_protbert_features, max_length)
    test_dataset = ProteinDataset(X_test, y_test, extract_protbert_features, max_length)

    # 创建 DataLoader 对象
    # DataLoader 会自动处理批处理 (batching) 和数据打乱 (shuffling)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True) # 训练时打乱数据
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False) # 验证和测试时不需要打乱
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, num_classes, multilabel


# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=10, device='cpu', multilabel=False): # Added multilabel
    """
    模型训练函数。
    参数:
        model: 要训练的模型。
        train_loader: 训练数据加载器。
        val_loader: 验证数据加载器。
        criterion: 损失函数 (e.g., nn.CrossEntropyLoss, nn.BCEWithLogitsLoss)。
        optimizer: 优化器 (e.g., torch.optim.Adam)。
        num_epochs: 训练轮数。
        device: 训练设备 ('cpu' or 'cuda')。
        multilabel: 是否为多标签任务，影响准确率计算。
    返回:
        train_losses: 训练损失记录。
        val_losses: 验证损失记录。
        val_f1_scores: 验证F1分数记录 (替换了准确率)。
    """
    model.to(device) # 将模型移动到指定设备
    train_losses = []
    val_losses = []
    # val_accuracies = [] # 改为 F1 score
    val_f1_scores = []

    for epoch in range(num_epochs):
        model.train() # 设置模型为训练模式 (启用 dropout, batch normalization 等)
        running_loss = 0.0

        # 训练阶段
        # tqdm 用于显示进度条
        for inputs, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]'):
            inputs, labels = inputs.to(device), labels.to(device)
            # 对于像 CrossEntropyLoss 这样的损失函数，如果标签是 (batch_size, 1)，可能需要 squeeze()
            # 但如果标签已经是 (batch_size) 或 (batch_size, num_classes) for BCE, 则不需要
            # labels = labels.squeeze() # 假设单标签时标签维度可能需要调整，多标签不需要

            optimizer.zero_grad() # 清除之前的梯度
            outputs = model(inputs) # 模型前向传播

            # 计算损失
            # 对于 BCEWithLogitsLoss，outputs 应该是 logits (未经 sigmoid)，labels 是 multi-hot 编码的 float tensor
            # 对于 CrossEntropyLoss，outputs 应该是 logits (未经 softmax)，labels 是 long tensor (类别索引)
            loss = criterion(outputs, labels)
            loss.backward() # 反向传播计算梯度
            optimizer.step() # 更新模型参数

            running_loss += loss.item() * inputs.size(0) #累加loss, loss.item()是当前batch的平均loss

        epoch_loss = running_loss / len(train_loader.dataset) # 计算整个 epoch 的平均损失
        train_losses.append(epoch_loss)

        # 验证阶段
        model.eval() # 设置模型为评估模式 (禁用 dropout, batch normalization 等)
        val_loss = 0.0
        # correct = 0 # 用于计算准确率
        # total = 0   # 用于计算准确率
        all_val_labels = []
        all_val_preds = []


        with torch.no_grad(): # 在评估阶段不计算梯度，节省内存和计算
            for inputs, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]'):
                inputs, labels = inputs.to(device), labels.to(device)
                # labels = labels.squeeze() # 同上

                outputs = model(inputs) # 模型前向传播
                loss = criterion(outputs, labels) # 计算验证损失
                val_loss += loss.item() * inputs.size(0)

                # 计算 F1 score (更适合不平衡或多标签任务)
                if multilabel:
                    # 对于多标签，outputs 通常是经过 Sigmoid 的概率
                    # 需要设定一个阈值（例如0.5）来转换为二值预测
                    preds = (outputs > 0.5).float()
                else:
                    # 对于多分类，outputs 通常是经过 Softmax 的概率或直接是 logits
                    # torch.max 返回最大值和对应的索引
                    _, preds = torch.max(outputs, 1)

                all_val_labels.extend(labels.cpu().numpy())
                all_val_preds.extend(preds.cpu().numpy())

        val_epoch_loss = val_loss / len(val_loader.dataset) # 平均验证损失
        # val_accuracy = correct / total # 平均验证准确率
        # 使用 micro F1 比较接近整体准确率，weighted F1 考虑类别不平衡
        val_f1 = f1_score(np.array(all_val_labels), np.array(all_val_preds), average='weighted', zero_division=0)


        val_losses.append(val_epoch_loss)
        val_f1_scores.append(val_f1)

        print(f'Epoch {epoch+1}/{num_epochs} - '
              f'Train Loss: {epoch_loss:.4f} - '
              f'Val Loss: {val_epoch_loss:.4f} - '
              f'Val F1: {val_f1:.4f}') # 更新打印信息

    return train_losses, val_losses, val_f1_scores # 返回记录

# -------------------- 集成训练函数 --------------------
def train_ensemble_models(
    modelA, modelB, train_loader, val_loader,
    criterion, optimizerA, optimizerB, num_epochs=10, device='cpu', multilabel=False
): # Added multilabel
    """
    同时训练两个模型（modelA 和 modelB），它们有各自独立的优化器。
    这里是交替训练：每个 epoch 内，先完整训练 modelA 一遍数据，再完整训练 modelB 一遍数据。
    注意：这种方式下，每个模型在一个 epoch 内都会看到所有训练数据。
    """
    models = [modelA.to(device), modelB.to(device)]
    optimizers = [optimizerA, optimizerB]
    all_model_histories = [] # To store history for each model

    for epoch in range(num_epochs):
        print(f"--- Epoch {epoch+1}/{num_epochs} ---")
        epoch_histories = []
        # 交替训练两个模型
        for model_idx in range(len(models)):
            current_model = models[model_idx]
            current_optimizer = optimizers[model_idx]

            current_model.train() # 训练模式
            running_loss = 0.0

            for inputs, labels in tqdm(train_loader, desc=f'Epoch {epoch+1} Model {model_idx+1} [Train]'):
                inputs, labels = inputs.to(device), labels.to(device)
                # labels = labels.squeeze()

                current_optimizer.zero_grad()
                outputs = current_model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                current_optimizer.step()

                running_loss += loss.item() * inputs.size(0)

            epoch_train_loss = running_loss / len(train_loader.dataset)
            print(f'Model {model_idx+1} Epoch {epoch+1} Train Loss: {epoch_train_loss:.4f}')

            # 验证当前模型
            current_model.eval() # 评估模式
            val_loss = 0.0
            all_val_labels = []
            all_val_preds = []
            with torch.no_grad():
                for inputs, labels in tqdm(val_loader, desc=f'Epoch {epoch+1} Model {model_idx+1} [Val]'):
                    inputs, labels = inputs.to(device), labels.to(device)
                    # labels = labels.squeeze()
                    outputs = current_model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * inputs.size(0)

                    if multilabel:
                        preds = (outputs > 0.5).float()
                    else:
                        _, preds = torch.max(outputs, 1)
                    all_val_labels.extend(labels.cpu().numpy())
                    all_val_preds.extend(preds.cpu().numpy())

            epoch_val_loss = val_loss / len(val_loader.dataset)
            val_f1 = f1_score(np.array(all_val_labels), np.array(all_val_preds), average='weighted', zero_division=0)
            print(f'Model {model_idx+1} Epoch {epoch+1} Val Loss: {epoch_val_loss:.4f} - Val F1: {val_f1:.4f}')
            epoch_histories.append({'train_loss': epoch_train_loss, 'val_loss': epoch_val_loss, 'val_f1': val_f1})
        all_model_histories.append(epoch_histories)
    # all_model_histories will be a list of lists of dicts.
    # Outer list is epochs, inner list is for modelA then modelB, dict contains metrics.
    return all_model_histories


# 评估函数
def evaluate_model(model, test_loader, device='cpu', multilabel=False, criterion=None): # Added multilabel and criterion
    """
    模型评估函数。
    参数:
        model: 要评估的模型。
        test_loader: 测试数据加载器。
        device: 评估设备。
        multilabel: 是否为多标签任务。
        criterion: 损失函数，可选，用于计算测试损失。
    返回:
        test_loss (float or None): 测试集上的平均损失，如果criterion未提供则为None.
        f1 (float): F1分数。
    """
    model.eval() # 评估模式
    # correct = 0 # 用于准确率
    # total = 0   # 用于准确率
    all_labels_list = [] # 存储所有真实标签
    all_predicted_list = [] # 存储所有预测标签
    running_test_loss = 0.0

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Evaluating"):
            inputs, device_labels = inputs.to(device), labels.to(device) # device_labels for loss calculation
            # labels_for_metric = labels.squeeze().cpu().numpy() # Original labels for metrics
            labels_for_metric = labels.cpu().numpy() # Keep original labels on CPU for metric calculation

            outputs = model(inputs) # 模型预测

            if criterion:
                loss = criterion(outputs, device_labels)
                running_test_loss += loss.item() * inputs.size(0)

            # 根据是否多标签来确定预测结果
            if multilabel:
                # 多标签：输出是每个类别的概率 (经过 sigmoid)，用0.5作为阈值
                predicted = (outputs > 0.5).cpu().numpy() # (batch_size, num_classes)
            else:
                # 多分类：输出是每个类别的概率或 logits (经过 softmax)，取概率最大的类别
                _, predicted_indices = torch.max(outputs.data, 1)
                predicted = predicted_indices.cpu().numpy() # (batch_size)

            # total += device_labels.size(0) # 更新总样本数
            # correct += (predicted_indices == device_labels.squeeze()).sum().item() # 更新正确预测数 (仅单标签)

            all_labels_list.extend(labels_for_metric)
            all_predicted_list.extend(predicted)

    # accuracy = correct / total if not multilabel else None # 多标签一般不用整体 accuracy
    # 对于多标签，all_labels_list 和 all_predicted_list 都是 (N_samples, N_classes) 的二维数组
    # 对于单标签，它们都是 (N_samples,) 的一维数组
    # f1_score 可以处理这两种情况
    f1 = f1_score(np.array(all_labels_list), np.array(all_predicted_list), average='weighted', zero_division=0)
    
    test_loss_avg = running_test_loss / len(test_loader.dataset) if criterion else None

    return test_loss_avg, f1


# -------------------- 预测函数 --------------------
def predict_function(sequence, model_path, ModelClass, model_params, multilabel, max_length=1024, device='cpu'):
    """
    使用单个已训练模型进行蛋白质功能预测。
    参数：
        sequence (str): 蛋白质序列字符串。
        model_path (str): 已保存的模型权重文件路径 (.pth)。
        ModelClass (nn.Module): 模型的类定义 (例如 BiLSTMAttention, CNN_BiLSTM)。
        model_params (dict): 初始化 ModelClass 所需的参数 (例如 {'input_dim': ..., 'hidden_dim': ..., 'output_dim': ..., 'multi_label': ...})。
        multilabel (bool): 是否为多标签，用于后处理。
        max_length (int): 序列最大截断长度。
        device (str): 'cpu' or 'cuda'.
    返回：
        preds (ndarray): 预测结果。如果是多标签，则是各标签的概率；如果是多分类，则是各类的概率。
                         或者可以直接返回阈值化/最大概率索引后的结果。
    """
    # 初始化模型结构
    # **model_params 会将字典解包为关键字参数传递给构造函数
    model = ModelClass(**model_params)
    model.load_state_dict(torch.load(model_path, map_location=device)) # 加载训练好的权重
    model.to(device)
    model.eval() # 设置为评估模式

    # 特征提取
    # ProtBERT 特征提取本身是在 CPU 上用 NumPy 完成的，所以不需要 device 参数
    # 但如果 extract_protbert_features 内部用了 PyTorch 且涉及 GPU，则需注意
    features = extract_protbert_features(sequence[:max_length]) # 截断序列
    # unsqueeze(0) 增加一个 batch 维度，因为模型通常期望批处理输入 (batch_size, ...)
    features_tensor = torch.FloatTensor(features).unsqueeze(0).to(device)

    # 预测
    with torch.no_grad():
        outputs = model(features_tensor) # (1, num_classes)

    # 根据任务类型处理输出
    if multilabel:
        # 对于多标签，输出已经是 sigmoid 后的概率，可以直接返回
        # 或者根据需要进行阈值处理： (outputs > 0.5).float()
        preds = outputs.squeeze().cpu().numpy() # (num_classes,)
    else:
        # 对于多分类，输出已经是 softmax 后的概率，可以直接返回
        # 或者返回概率最高的类别索引： torch.argmax(outputs, dim=1)
        preds = outputs.squeeze().cpu().numpy() # (num_classes,)

    return preds

# -------------------- 集成预测函数 --------------------
def ensemble_predict(sequence, ensemble_model_path, modelA_class, modelA_params, modelB_class, modelB_params, ensemble_params, max_length=1024, device='cpu', multilabel=False):
    """
    使用已训练的集成模型进行预测。
    参数：
        sequence (str): 蛋白质序列。
        ensemble_model_path (str): 保存了多个模型状态字典的 .pth 文件路径。
        modelA_class, modelB_class: 构成集成模型的两个子模型的类。
        modelA_params, modelB_params: 初始化子模型的参数字典。
        ensemble_params (dict): 初始化 EnsembleModel 的参数 (例如 {'weightA': 0.6, 'multi_label': ...})。
        max_length (int): 序列最大长度。
        device (str): 'cpu' or 'cuda'.
        multilabel (bool): 是否为多标签任务。
    返回：
        preds (ndarray): 集成模型的预测结果 (概率)。
    """
    # 加载模型权重
    checkpoint = torch.load(ensemble_model_path, map_location=device)

    # 初始化各个模型
    model_a = modelA_class(**modelA_params)
    model_b = modelB_class(**modelB_params)

    # 加载子模型权重
    model_a.load_state_dict(checkpoint['bilstm_attention_state_dict']) # 假设 checkpoint 中 key 如此命名
    model_b.load_state_dict(checkpoint['cnn_bilstm_state_dict'])     # 假设 checkpoint 中 key 如此命名

    # 初始化并加载集成模型权重 (如果也保存了集成模型本身的 state_dict)
    # ensemble_params 应该包含 modelA, modelB, weightA, multi_label
    # 但 modelA 和 modelB 应该是已经加载了权重的实例
    actual_ensemble_params = {
        'modelA': model_a,
        'modelB': model_b,
        'weightA': ensemble_params.get('weightA', 0.5), # 从参数获取，或使用默认值
        'multi_label': multilabel # 确保这个和子模型以及训练时一致
    }
    ensemble_model = EnsembleModel(**actual_ensemble_params)
    if 'ensemble_state_dict' in checkpoint: # 如果保存了集成模型的权重
         ensemble_model.load_state_dict(checkpoint['ensemble_state_dict'])
    # 注意：如果 EnsembleModel 只是一个包装器，没有自己的可训练参数（除了权重weightA，但它不是通过优化器学的），
    # 那么 ensemble_model.load_state_dict() 可能不是必需的，只要子模型权重加载正确即可。
    # 但如果 EnsembleModel 本身有可学习参数或保存了特定配置，则需要加载。
    # 从代码看，EnsembleModel 的 weightA 是在初始化时固定的，所以主要依赖子模型权重。

    ensemble_model.to(device)
    ensemble_model.eval()

    # 特征提取
    features = extract_protbert_features(sequence[:max_length])
    features_tensor = torch.FloatTensor(features).unsqueeze(0).to(device)

    # 预测
    with torch.no_grad():
        outputs = ensemble_model(features_tensor) # (1, num_classes)

    preds = outputs.squeeze().cpu().numpy() # (num_classes,)
    return preds


# -------------------- 训练配置 (示例) --------------------
# main 函数被注释掉了，但它展示了如何使用单个模型进行训练
'''
def main():
    # 示例数据（需替换为真实数据）
    # 假设 sequences_data 是从 load_fasta 和 load_annotations 结合处理得到的序列列表
    # 假设 labels_data 是从 encode_annotations 得到的编码后标签
    # 例如:
    # all_sequences_dict = load_fasta("your_sequences.fasta")
    # all_annotations_dict = load_annotations("your_annotations.tsv")
    # ids, encoded_labels, mlb = encode_annotations(all_annotations_dict)
    # sequences_data = [all_sequences_dict[pid] for pid in ids if pid in all_sequences_dict]
    # labels_data = [encoded_labels[i] for i, pid in enumerate(ids) if pid in all_sequences_dict] #确保序列和标签对应

    sequences_for_demo = [
        "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG", # seq1
        "KALTARQQEVFDLIRDHISQTGMPPTRAEIAQRLGFRSPNAAEEHLKALARKGVIEIVSGASRGIRLLQEE", # seq2
        "MASPDSAQGVALIDIGNPFDLTRLAVLMEGAANALRKVADEAGFELVAADEAGVPVEKPVAPS", # seq3
        "MSVLSAAVLMLLLAGAVAATEPESLRELAEELRRLETELHDARALVADLTSALLGAGPAALTSA" # seq4
    ]
    # 单标签示例: labels = [0, 1, 0, 1] (假设有两个类别)
    # 多标签示例: labels = [[1,0,1], [0,1,0], [1,1,0], [0,0,1]] (假设有三个GO term)
    # 为了演示，我们用一个简单的多标签例子
    labels_for_demo = [[1,0], [0,1], [1,1], [0,1]] # 2个蛋白质，2个可能的标签

    # 准备数据加载器
    # 注意：对于小数据集，test_size 和 val_size 可能需要调整，否则训练集太小
    train_loader, val_loader, test_loader, num_classes, multilabel_flag = prepare_dataloaders(
        sequences_for_demo, labels_for_demo, batch_size=2, test_size=0.25, val_size=0.25 # 调整比例以确保有数据
    )

    # 模型参数
    input_dim = 1024  # ProtBERT输出维度
    hidden_dim = 256
    output_dim = num_classes # 由 prepare_dataloaders 返回

    # 初始化模型（选择其中一个）
    # model = BiLSTMAttention(input_dim, hidden_dim, output_dim, multi_label=multilabel_flag)
    model = CNN_BiLSTM(input_dim, hidden_dim, output_dim, multi_label=multilabel_flag)

    # 损失函数
    # BCEWithLogitsLoss 期望模型的原始输出 (logits)，它内部会做 sigmoid
    # CrossEntropyLoss 期望模型的原始输出 (logits)，它内部会做 softmax
    # 如果模型最后有 Sigmoid/Softmax，那么损失函数应选择 nn.BCELoss 或 nn.NLLLoss
    # 当前模型定义中，最后有 activation (Sigmoid/Softmax)，所以：
    # 如果 multilabel_flag: nn.BCELoss (Binary Cross Entropy)
    # 如果 not multilabel_flag: nn.NLLLoss (Negative Log Likelihood Loss)
    # 或者，去掉模型最后的 activation，然后用:
    # 如果 multilabel_flag: nn.BCEWithLogitsLoss
    # 如果 not multilabel_flag: nn.CrossEntropyLoss (更常用和稳定)
    # 我们假设去掉模型最后的 activation，使用 BCEWithLogitsLoss 或 CrossEntropyLoss
    # 为了这样做，你需要在模型定义中移除 self.activation(logits) 并直接返回 logits
    # 如果保留了模型中的激活函数：
    criterion = nn.BCELoss() if multilabel_flag else nn.NLLLoss()
    # 如果模型输出 logits (推荐做法):
    # criterion = nn.BCEWithLogitsLoss() if multilabel_flag else nn.CrossEntropyLoss()


    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 训练
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Number of classes: {num_classes}, Multilabel: {multilabel_flag}")


    train_losses, val_losses, val_f1s = train_model( # Changed val_accs to val_f1s
        model, train_loader, val_loader, criterion, optimizer,
        num_epochs=3, device=device, multilabel=multilabel_flag # 示例 epochs
    )

    # 测试
    # (test_loss, test_f1)
    test_loss, test_f1 = evaluate_model(model, test_loader, device, multilabel_flag, criterion) # Pass criterion
    print(f"\nTest Loss: {test_loss:.4f}, Test F1: {test_f1:.4f}")


    # 保存模型
    torch.save(model.state_dict(), "protein_function_model.pth")

    # 预测示例
    # sample_sequence = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
    # model_params_for_pred = {'input_dim': input_dim, 'hidden_dim': hidden_dim, 'output_dim': output_dim, 'multi_label': multilabel_flag}
    # predictions = predict_function(sample_sequence, "protein_function_model.pth",
    #                               type(model), model_params_for_pred, multilabel_flag, device=device)
    # print(f"\nPredictions for sample sequence: {predictions}")
    # if multilabel_flag:
    #     print(f"Predicted labels (threshold 0.5): {(predictions > 0.5).astype(int)}")
    # else:
    #     print(f"Predicted class index: {np.argmax(predictions)}")

# if __name__ == '__main__':
#    main() # 运行单模型训练主函数
'''

# main1 函数演示了集成模型的训练流程
def main1():
    # --- 和 main() 函数中类似的数据准备 ---
    # 实际使用时，请取消下面真实数据加载的注释，并替换文件名
    # print("Loading FASTA data...")
    # all_sequences_dict = load_fasta("your_large_protein_set.fasta")
    # print("Loading annotations...")
    # all_annotations_dict = load_annotations("your_function_annotations.tsv")
    #
    # print("Encoding annotations...")
    # ids, encoded_labels, mlb = encode_annotations(all_annotations_dict) # mlb 可以保存下来用于后续解码
    #
    # # 筛选，确保序列和标签对应，并且ID存在于序列字典中
    # sequences_data = []
    # labels_data = []
    # for i, pid in enumerate(ids):
    #     if pid in all_sequences_dict:
    #         sequences_data.append(all_sequences_dict[pid])
    #         labels_data.append(encoded_labels[i])
    # print(f"Prepared {len(sequences_data)} sequences with labels.")
    #
    # if not sequences_data:
    #     print("No sequences found after matching IDs. Exiting.")
    #     return

    # 为了演示，使用少量硬编码数据
    sequences_for_demo = [
        "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG", "KALTARQQEVFDLIRDHISQTGMPPTRAEIAQRLGFRSPNAAEEHLKALARKGVIEIVSGASRGIRLLQEE",
        "MASPDSAQGVALIDIGNPFDLTRLAVLMEGAANALRKVADEAGFELVAADEAGVPVEKPVAPS", "MSVLSAAVLMLLLAGAVAATEPESLRELAEELRRLETELHDARALVADLTSALLGAGPAALTSA",
        "MKSAPSMNKLWRLAWLALALSLSPAAGAVLDASQQRFEAIVQDIYNKARSGFNVTPSGYVLGGG", "KALTAREQEVFDLIREHISQTGMPPSRAEIAQRLGFMSPNAGEEHLKALARKGVMEIVSGASRGIRLLQEF",
        "MPDASPDSAQGVALIDIGNPFDPTRLAVLMEGAANAPRKVADEAGFELVAADEAGVPVEKPVAA", "MSALSAAVLMLLLAGAVAATEPESPRELAEELRRLETELHEARALVADLTSALLGPGPAALASA"
    ] # 8 sequences
    # 假设是多标签分类，3个可能的标签
    labels_for_demo = [[1,0,0], [0,1,0], [1,1,0], [0,0,1], [1,0,1], [0,1,1], [1,1,1], [0,0,0]]

    print("Preparing dataloaders...")
    # 注意 batch_size, test_size, val_size 的设置，确保每个集合都有数据
    # 例如，8个样本，batch_size=2, test_size=0.25 (2个测试), (1-0.25)*val_size_prop = 6 * val_size_prop
    # val_size_prop = val_size / (1-test_size) = 0.25 / 0.75 = 1/3
    # 6 * (1/3) = 2 个验证样本。剩下 8-2-2 = 4 个训练样本。
    train_loader, val_loader, test_loader, num_classes, multilabel_flag = prepare_dataloaders(
        sequences_for_demo, labels_for_demo, batch_size=2, test_size=0.25, val_size=0.25
    )
    print(f"DataLoaders ready. Num classes: {num_classes}, Multilabel: {multilabel_flag}")
    print(f"Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}, Test samples: {len(test_loader.dataset)}")

    if len(train_loader.dataset) == 0 or len(val_loader.dataset) == 0:
        print("Warning: Training or Validation set is empty. Adjust data splits or dataset size.")
        return

    # 模型参数
    input_dim = 1024
    hidden_dim = 128 # 减小 hidden_dim 以适应小数据和快速演示
    output_dim = num_classes

    # 初始化两个独立模型
    # 注意：multi_label 参数要与数据和损失函数匹配
    model_bilstm_attention = BiLSTMAttention(input_dim, hidden_dim, output_dim, num_layers=1, multi_label=multilabel_flag)
    model_cnn_bilstm = CNN_BiLSTM(input_dim, hidden_dim, output_dim, kernel_size=3, num_layers=1, multi_label=multilabel_flag)

    # 损失函数 (与 main 函数中的逻辑相同)
    # 假设模型输出 logits (即模型定义中去掉了最后的 self.activation)
    criterion = nn.BCEWithLogitsLoss() if multilabel_flag else nn.CrossEntropyLoss()
    # 如果模型定义中保留了 self.activation:
    # criterion = nn.BCELoss() if multilabel_flag else nn.NLLLoss()

    # 定义独立优化器
    optimizer_bilstm_attention = torch.optim.Adam(model_bilstm_attention.parameters(), lr=1e-3) # 提高学习率以快速演示
    optimizer_cnn_bilstm = torch.optim.Adam(model_cnn_bilstm.parameters(), lr=1e-3)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 同时训练两个模型
    print("Training ensemble base models...")
    train_ensemble_models(
        model_bilstm_attention, model_cnn_bilstm, train_loader, val_loader,
        criterion, optimizer_bilstm_attention, optimizer_cnn_bilstm,
        num_epochs=3, device=device, multilabel=multilabel_flag # 示例 epochs
    )

    # 创建集成模型
    # weightA 是 model_bilstm_attention 的权重
    ensemble_model = EnsembleModel(model_bilstm_attention, model_cnn_bilstm, weightA=0.6, multi_label=multilabel_flag)
    ensemble_model.to(device) # 不要忘记将集成模型也移到设备上

    # 评估集成模型
    print("Evaluating ensemble model...")
    # (test_loss, test_f1)
    ensemble_test_loss, ensemble_test_f1 = evaluate_model(ensemble_model, test_loader, device, multilabel_flag, criterion)
    if ensemble_test_loss is not None:
        print(f"\nEnsemble Test Loss: {ensemble_test_loss:.4f}, Ensemble Test F1: {ensemble_test_f1:.4f}")
    else:
        print(f"\nEnsemble Test F1: {ensemble_test_f1:.4f}")


    # 保存所有模型状态
    # 将每个模型的 state_dict 保存到一个字典中，然后保存这个字典
    print("Saving models...")
    torch.save({
        'bilstm_attention_state_dict': model_bilstm_attention.state_dict(),
        'cnn_bilstm_state_dict': model_cnn_bilstm.state_dict(),
        'ensemble_model_config': {'weightA': 0.6, 'multi_label': multilabel_flag}, # 保存集成模型的配置，因为它的参数不是通过 state_dict 设置的
        # 如果 EnsembleModel 本身也有可训练参数并希望保存其状态，则：
        # 'ensemble_state_dict': ensemble_model.state_dict(),
        'model_params': {'input_dim': input_dim, 'hidden_dim': hidden_dim, 'output_dim': output_dim, 'num_classes': num_classes},
        'multilabel_flag': multilabel_flag
    }, "ensemble_protein_models.pth")
    print("Models saved to ensemble_protein_models.pth")

    # 集成预测示例
    # sample_sequence = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
    # model_A_params_pred = {'input_dim': input_dim, 'hidden_dim': hidden_dim, 'output_dim': output_dim, 'num_layers':1, 'multi_label': multilabel_flag}
    # model_B_params_pred = {'input_dim': input_dim, 'hidden_dim': hidden_dim, 'output_dim': output_dim, 'kernel_size':3, 'num_layers':1, 'multi_label': multilabel_flag}
    # ensemble_params_pred = {'weightA': 0.6, 'multi_label': multilabel_flag} #  这里的 multi_label 必须和 ensemble_model 初始化时一致

    # predictions = ensemble_predict(sample_sequence, "ensemble_protein_models.pth",
    #                                BiLSTMAttention, model_A_params_pred,
    #                                CNN_BiLSTM, model_B_params_pred,
    #                                ensemble_params_pred,
    #                                device=device, multilabel=multilabel_flag)
    # print(f"\nEnsemble predictions for sample sequence: {predictions}")
    # if multilabel_flag:
    #     print(f"Predicted labels (threshold 0.5): {(predictions > 0.5).astype(int)}")
    # else:
    #     print(f"Predicted class index: {np.argmax(predictions)}")


if __name__ == '__main__':
    # 确保 features 文件夹存在
    if not os.path.exists("features"):
        os.makedirs("features")
    main1() # 运行集成模型训练的主函数