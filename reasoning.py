# 利用SIG进行推理。该文件读取对应数据集下先前生成的nodes.json，然后按照距离筛选规则生成SIG，接受问题并进行推理。
from sig import SIG
if __name__ == "__main__":
    # 传入事先生成nodes.json的文件夹，当时的实验配置也一并包括在文件夹内，会自动加载当时的配置。第二个参数是k近邻的k
    sig = SIG("datasets/dataset_20241106_220125/exps/exp1 2024-11-07 15:45:34", 5)
    sig.query("a scissors to cut the rope")  # 自动读取数据集下面的questions文件，逐个提问。


