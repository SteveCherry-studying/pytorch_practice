import torch
import torchvision
import torchvision.transforms as transforms

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.python.ops.numpy_ops import outer

# 下载数据集，预处理
transform = transforms.Compose([transforms.ToTensor(),transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])

trainset = torchvision.datasets.CIFAR10(root=r'.\data',train=True,download=True,transform=transform)

trainloader = torch.utils.data.DataLoader(trainset,batch_size=4,shuffle=True,num_workers=2)

testset = torchvision.datasets.CIFAR10(root='.\data',train=False,download=True,transform=transform)

testloader = torch.utils.data.DataLoader(testset,batch_size=4,shuffle=True,num_workers=2)

classes = ('plane','car','bird','cat','deer','dog','frog','horse','ship','truck')

def imshow(img):
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg,(1,2,0)))
    plt.show()

dataiter = iter(trainloader)
images,labels = dataiter.next()

# 显示图像
imshow(torchvision.utils.make_grid(images))

# 打印标签
print(' '.join('%5s'%classes[labels[j]] for j in range(4)))

import torch.nn as nn
import torch.nn.functional as F
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 创建网络
class Net(nn.Module):
    def __init__(self):
        super(Net,self).__init__()
        self.conv1 = nn.Conv2d(3,16,5) #出入为3，输出位16，卷积核大小为5,第一个卷积层
        self.pool1 = nn.MaxPool2d(2,2)#最大池化层，步长为2
        self.conv2 = nn.Conv2d(16,36,5)
        self.pool2 = nn.MaxPool2d(2,2)
        self.aap = nn.AdaptiveAvgPool2d(1)
        self.fcl = nn.Linear(36.10)

        def forward(self,x):
            x = self.pool1(F.relu(self.conv1(x)))
            x = self.pool2(F.relu(self.conv2(x)))
            x = self.aap(x)
            x = x.view(x.shape[0],-1)
            x = self.fcl(x)
            return x

net = Net()#实例化网络
net = net.to(device)

# 查看网络定义层
print(net)

# 取模型中前几层查看
nn.Sequential(*list(net.children())[:6])

# 初始化参数
for m in net.modules():
    if isinstance(m,nn.Conv2d):
        nn.init.normal_(m.weight)
        nn.init.xavier_normal_(m.weight)
        nn.init.kaiming_normal_(m.weight)#卷积层参数初始化
        nn.init.constant_(m.bias,0)

    elif isinstance(m,nn.Linear):
        nn.init.normal_(m.weight)

#开始训练
# 选择优化器
import torch.optim as optim
lr = 0.01
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(),lr=lr,momentum=0.8)

# 动态调整学习率
def adjust_learning_rate(optimizer,lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

# 训练模型
for epoch in range(10):

    running_loss = 0.0
    if epoch%2 ==0:
        lr = lr*0.9
        adjust_learning_rate(optimizer,lr)
    for i,data in enumerate(trainloader,0):
        #获取训练数据
        inputs,labels = data
        inputs,labels = inputs.to(device),labels.to(device)

        #权重参数梯度清零
        optimizer.zero_grad()

        #正向及反向传播
        outputs = net(inputs)
        loss = criterion(outputs,labels)
        loss.backward()

        #更新参数
        optimizer.step()

        #显示损失值
        running_loss += loss.item()
        if i % 2000 == 1999 :
            print('[%d,%5d] loss:%3.f'% (epoch + 1,i+1,running_loss/2000))
            running_loss = 0.0

print("Finished Training")

#获取图片真实标签
dataiter = iter(testloader)
images,labels = dataiter.next()

imshow(torchvision.utils.make_grid(images))
print('GroundTruth:',' '.join('%5s'%classes[labels[j]] for j in range(4)))

#获取对应图片的预测标签
images,labels = images.to(device),labels.to(device)
outputs = net(images)
_,predicted = torch.max(outputs,1)

print('Predicted:',' '.join('%5s'%classes[labels[j]] for j in range(4)))

#测试模型
correct = 0
total = 0

with torch.no_grad():
    for data in testloader:
        images,labels = data
        images,labels = images.to(device),labels.to(device)
        outputs = net(images)
        _,predicted = torch.max(outputs.data,1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print('Accuracy of the network on the 10000 test images:%d %%'%(100*correct/total))







