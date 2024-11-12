# SIG

## 配环境
（先创建一个python3.10的conda环境，然后按顺序安装下面的包）
1. 先搞定open3d和faiss（务必按顺序，用conda install）
> conda install open3d
> 
> conda install faiss-cpu

2. **按照pytorch官方方式用conda安装pytorch**

3. 安装pytorch3d
> pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"

4. 其他的直接用pip安装就行
> pip install openai==1.42.0  zhipuai==2.1.5.20230904 hydra-core==1.3.2 scipy==1.13.1 scikit-learn==1.5.1 opencv-python==4.10.0.84 networkx natsort
> 
> pip install git+https://github.com/openai/CLIP.git

5. 安装Detic
> cd /wrappers/detectors/detectron2
> 
> pip install -e .

6. 试着跑一下nodes_generation和reasoning，提示缺啥再装啥包就行

## 使用说明

### 项目结构
* config文件夹下面放置配置yaml文件
* datasets文件下是数据集。每跑完一个generate_nodes实验后，会在对应数据集下面新建exp文件，里面保存nodes.json和跑实验时候对应的配置文件。
* prompts文件夹下面放置了不同阶段问大模型问题时的提示词
* wrappers里面把CLIP，detector（包括识别和分割），以及LLM进行统一封装
* core_datatype.py 定义了核心的几种数据类
* nodes_generation.py 生成nodes.json的实现方式
* reasoning.py 在nodes.json生成之后，用SIG进行query的实现方式
* sig.py SIG的核心代码
* utils.py 工具性质的代码，包括处理3D点云和Detection的方法。其中包括了如何通过两个BOX来判断前后左右上下关系的代码（未用到）

### 做实验
1. 运行nodes_generation.py生成nodes.json，指定对应的config文件，生成的json会保存在数据集/exp/实验名字 下面，也会同时保存一份实验配置在此处。
2. 运行reasoning.py，通过事先生成的nodes.json构造SIG，然后提问题。最终会将robot的反问打印出来。

## 其他
1. 这个版本的代码仅封装了一种CLIP，一种检测器（Detic，识别和分割一起的）。后续需要其他规模的CLIP，和其他检测器（YOLO-World，SAM）等，需要按照示例代码的接口再封装一个wrapper
2. Association部分可以进行调整，比如对空间相似度和视觉相似度分别设置不同的阈值，放置过远的物品被关联在一起。
3. Prompt可以调整，给LLM提供更多贴合实验场景的例子
4. 目前的LLM对物体做caption是选择了首次识别结果，这会导致物体可能没拍全。可以提出一种策略，选择一个最好的识别结果让LLM描述
5. 地标性的判断，目前全赋值为True
6. 如果不用自定义词汇表，会导致一个物体被识别成多个实例。建议自己规定词表。
6. 其他可能无关紧要的调整，参见代码中的其他TODO
7. 注意poses.txt结尾不要有额外的回车