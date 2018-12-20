# XDL: 面向高维稀疏场景的工业级深度学习框架

![Travis (.org)](https://img.shields.io/badge/build-passing-green.svg)
![Travis (.org)](https://img.shields.io/badge/docs-latest-green.svg)
[![Hex.pm](https://img.shields.io/hexpm/l/plug.svg)](https://github.com/alibaba/x-deeplearning/blob/master/LICENSE)

# 概述
* 为稀疏场景而生。支持千亿参数，万亿样本的深度模型训练，无论使用CPU训练还是GPU训练，都可以极致的压榨硬件的使用率
* 工业级分布式训练。原生支持大规模分布式训练，具备完整的分布式容灾语义，系统的水平扩展能力优秀，可以轻松做到上千并发的训练。同时内置了完整的在线学习解决方案，可以自动的进行特征选择和过期淘汰，保证在线服务的模型控制在合理的规模
* 混合多后端支持。单机内部的稠密计算复用了开源深度学习框架的能力，只需要少量的驱动代码修改，就可以把TensorFlow/MxNet的单机代码运行在XDL上，获得XDL分布式训练与高性能稀疏计算的能力
* 高效的结构化压缩训练。针对互联网样本的数据特点，提出了结构化压缩训练模式。在多个场景下，相比传统的平铺样本训练模式，样本存储空间、样本IO效率、训练绝对计算量等方面都大幅下降，训练效率可以最大可提升10倍以上
* 内置阿里妈妈广告推荐场景优秀的[算法解决方案](https://github.com/alibaba/x-deeplearning/blob/master/xdl-algorithm-solution)

# XDL引擎内核

## 1. 编译安装
* XDL提供docker镜像和源码编译两种方式进行安装，具体请参考[编译安装](https://github.com/alibaba/x-deeplearning/wiki/%E7%BC%96%E8%AF%91%E5%AE%89%E8%A3%85)

## 2. 集群部署
* XDL提供了基于yarn+docker的分布式调度工具，完成集群部署后即可提交XDL分布式训练任务，具体请参考[集群部署](https://github.com/alibaba/x-deeplearning/wiki/%E9%9B%86%E7%BE%A4%E9%83%A8%E7%BD%B2)

## 3. 快速开始
* 本节描述如何使用XDL进行DeepCtr(Deep+Embeddings)模型训练，具体请参考[快速开始](https://github.com/alibaba/x-deeplearning/wiki/%E5%BF%AB%E9%80%9F%E5%BC%80%E5%A7%8B)

## 4. 用户指南
* 数据准备
  * [样本格式](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#sample_format)
  * [读取数据](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#data_io)
  * [python reader](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#python_reader)
* 定义模型
  * [稀疏部分](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#sparse_define)
  * [稠密部分](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#dense_define)
  * [优化器](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#optimizer)
* 训练模型
  * [单机训练](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#single_train)
  * [分布式训练](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#multi_train)
  * [同步及半同步训练](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#sync_train)
  * [保存恢复模型变量](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#checkpoint)
* 模型评估
  * [模型评估](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#evaluation)
* 高层训练API
  * [Estimator](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#estimator)
* 调试工具
 * [Timeline](https://github.com/alibaba/x-deeplearning/wiki/%E7%94%A8%E6%88%B7%E6%96%87%E6%A1%A3#trace)

# XDL算法解决方案

* 点击率预估领域的最新算法，包括深度兴趣网络[Deep Interest Network, DIN](https://github.com/alibaba/x-deeplearning/tree/master/xdl-algorithm-solution/DIN)
* 用户兴趣演化模型[Deep Interest Evolution Network, DIEN](https://github.com/alibaba/x-deeplearning/tree/master/xdl-algorithm-solution/DIEN)
* 点击率&转化率联合建模的全空间多任务模型[Entire Space Multi-task Model， ESMM](https://github.com/alibaba/x-deeplearning/tree/master/xdl-algorithm-solution/ESMM)
* 匹配召回领域的最新算法——深度树匹配模型[Tree-based Deep Match，TDM](https://github.com/alibaba/x-deeplearning/tree/master/xdl-algorithm-solution/TDM)
* 轻量级通用模型压缩算法[Rocket Training](https://github.com/alibaba/x-deeplearning/tree/master/xdl-algorithm-solution/Rocket)
* 图像联合训练算法[CrossMedia](https://github.com/alibaba/x-deeplearning/tree/master/xdl-algorithm-solution/CrossMedia)

# Contribution
欢迎对机器学习有兴趣的同仁一起贡献代码，提交Issues或者Pull Requests，请先查阅: [XDL Contribution Guide](https://github.com/alibaba/x-deeplearning/wiki/Contributing)

# FAQ
* [常见问题](https://github.com/alibaba/x-deeplearning/wiki/FAQ)

# License
XDL使用[Apache-2.0](https://github.com/alibaba/x-deeplearning/blob/master/xdl/LICENSE)许可
