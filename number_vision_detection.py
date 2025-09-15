import numpy as np
import torch
from dask.optimization import inline
from sympy.physics.control.control_plots import matplotlib

# 导入pytorch内置mnist数据
from torchvision.datasets import MNIST

# 导入预处理模块
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# 导入nn及优化器
import torch.nn.functional as F
import torch.optim as optim
from torch import nn

# 定义一些超参数
train_batch_size = 64
test_batch_size = 128
learning_rate = 0.01
num_epoches = 20
lr = 0.01
momentum = 0.5

# 加载并预处理数据
transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize([0.5],[0.5])])
train_dataset = MNIST('.\data',train=True,transform=transform,download=True)
test_dataset = MNIST('.\data',train=False,transform=transform,download=True)
# dataloader是一个可迭代对象，可以像使用迭代器一样使用它
train_loader = DataLoader(train_dataset,batch_size=train_batch_size,shuffle=True)
test_loader = DataLoader(test_dataset,batch_size=test_batch_size,shuffle=False)

# 可视化数据源
import matplotlib.pyplot as plt
# %matplotlib inline

examples = enumerate(test_loader)
batch_idx,(examples_data,examples_targets) = next(examples)

# 随机取4张手写数字图片
fig = plt.figure()
for i in range(4):
    plt.subplot(2,2,i+1)
    plt.imshow(examples_data[i][0],cmap='gray',interpolation='none')
    plt.xticks([])
    plt.yticks([])
    # plt.show() 显示图片

# 构建模型
class Net(nn.Module):
    """
    使用sequential构建网络，sequential()网络的功能是将网络的层组合在一起
    """
    def __init__(self,in_dim,n_hidden_1,out_dim):
        super(Net,self).__init__()
        self.layer1 = nn.Sequential(nn.Linear(in_dim,n_hidden_1),nn.BatchNorm1d(n_hidden_1))
        self.layer2 = nn.Sequential(nn.Linear(n_hidden_1,out_dim))

    def forward(self,x):
        x = torch.relu(self.layer1(x))
        x = torch.sigmoid(self.layer2(x))
        return x

#定义损失函数
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# 实例化网络
model = Net(28*28,300,10)
model.to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(),lr=lr,momentum=momentum)


# 开始训练
losses = []
acces = []
eval_losses = []
eval_acces = []


for epoch in range(num_epoches):
    train_loss = 0
    train_acc = 0
    model.train()

    # 动态修改参数学习率
    if epoch%5 == 0:
        optimizer.param_groups[0]['lr']*=0.9
    for img,label in train_loader:
        img = img.to(device)
        label = label.to(device)
        img = img.view(img.size(0),-1)
        # 正向传播
        out = model(img)
        loss = criterion(out,label)
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # 记录误差
        train_loss += loss.item()
        # 计算分类的准确率
        _,pred = out.max(1)
        num_correct = (pred == label).sum().item()
        acc = num_correct/img.shape[0]
        train_acc += acc

    losses.append(train_loss/len(train_loader))
    acces.append(train_acc/len(train_loader))
    # 在测试集上检验效果
    eval_loss = 0
    eval_acc = 0
    # 将模型改为预测模式
    model.eval()

    for img,label in test_loader:
        img = img.to(device)
        label = label.to(device)
        img = img.view(img.size(0),-1)
        out = model(img)
        loss = criterion(out,label)
        # 记录误差
        _,pred = out.max(1)
        num_correct = (pred == label).sum().item()
        acc = num_correct/img.shape[0]
        eval_acc += acc

    eval_losses.append(eval_loss/len(test_loader))
    eval_acces.append(eval_acc/len(test_loader))
    print('epoch:{},Train Loss:{:.4f},Train Acc:{:.4f},Test Loss:{:.4f},Test Acc:{:.4f}'.format(epoch,train_loss/len(train_loader),train_acc/len(train_loader),eval_loss/len(test_loader),eval_acc/len(test_loader)))
