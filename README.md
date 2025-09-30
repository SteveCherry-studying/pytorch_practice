利用神经网络完成对手写数字进行识别的实例，使用PyTorch的nn工具箱来实现一个神经网络，用torch.utils、torch.torchvision实现对MNIST数据的导入、预处理任务。环境使用PyTorch 1.0+、GPU
主要步骤如下：
   （1）利用PyTorch内置函数MNIST下载数据
   （2）利用torchvision对数据进行预处理，调用torch.utils建立一个数据迭代器
   （3）利用nn工具箱构建神经网络模型
   （4）实例化模型，并定义损失函数及优化器
   （5）训练模型

模型一共有2层：
    （1）隐含层，激活函数为ReLU
    （2）输出层，激活函数为Sigmoid

最后输出层用max()找出每列最大索引值实现预测
