from __future__ import annotations

import numpy as np
from torch import tensor
from numpy import ndarray
import torch

class Detection2D:
    def __init__(self, pred_box:ndarray, pred_class:str, pred_mask:ndarray, pred_score:float):
        self.bbox2d = pred_box  # (4,) array, 左上角x，左上角y，右下角x，右下角y
        self.mask = pred_mask  # 和原图一样大的array HxW，每个值是个bool
        self.class_name = pred_class  # 类别名
        self.confidence = pred_score  # 置信度
        self.clip_feat:tensor = None  # clip特征

        self.image_patch = None  # PIL图像 ,部分，用来提取CLIP特征

def get_masks_stack(det2d_list: list[Detection2D]):
    # 处理互相重叠的mask
    N = len(det2d_list)
    H = det2d_list[0].mask.shape[0]
    W = det2d_list[0].mask.shape[1]
    masks = np.zeros((N, H, W))
    for i, det in enumerate(det2d_list):
        masks[i] = det.mask
    return np.array(masks,dtype='bool')

def get_xyxys_stack(det2d_list: list[Detection2D]):
    N = len(det2d_list)
    xyxys = np.zeros((N, 4))
    for i, det in enumerate(det2d_list):
        xyxys[i] = det.bbox2d
    return np.array(xyxys,dtype='float32')

class Detection3D:  # 一帧的一个识别结果
    def __init__(self, bbox3d, pcd, name, clip_feature:tensor):
        self.bbox3d = bbox3d  # open3d box
        self.pcd = pcd  # open3d pcd 点云
        self.name = name  # str
        self.clip_feature = clip_feature  # 张量

        self.is_new = True  # 是全新的识别，不关联到现有物体
        self.associate_to = 0  # 要关联到哪个现有物体上


def get_clipfeats_stacked(det3d_list: list[Detection3D]):
    return torch.stack([det.clip_feature for det in det3d_list])


def get_bbox3ds_stacked_torch(det3d_list: list[Detection3D]):
    values = []
    for det3d in det3d_list:
        v = det3d.bbox3d
        v = np.asarray(v.get_box_points())
        v = torch.from_numpy(v)
        values.append(v)
    return torch.stack(values, dim=0)



class Object(Detection3D):
    def __init__(self, det2d: Detection2D, det3d: Detection3D):
        super().__init__(det3d.bbox3d, det3d.pcd, det3d.name, det3d.clip_feature)
        self.caption: list[str] = []
        self.det2d_record = [det2d]
        self.is_landmark = True





class Node:  # 物品节点
    def __init__(self, id_, class_name: str, bbox3d_center, bbox3d_extent,feature: tensor, keywords: list[str],
                 abstract = None):
        self.id = id_  # 物品的唯一id
        self.class_name: str = class_name  # 物品的类别名，经过了LLM的校准
        self.bbox3d_center = bbox3d_center  # ndarray
        self.bbox3d_extent = bbox3d_extent  # ndarray

        self.feature: tensor = feature  # CLIP特征 (1, 512)
        self.keywords: list[str] = keywords  # VLM对该物品的描述
        self.abstract = abstract  # 这个物品的抽象信息，例如这个物品是属于某人的，是某人喜欢的等。这个信息是后期在交互过程中更新的。

        self.is_landmark = True  # 由VLM判断该物品是不是地标

    def __mul__(self, other):
        # clip feature cosine similarity
        assert isinstance(other, Node)
        return self.feature @ other.feature.T

    def __repr__(self):
        node_dict = {
            'id': self.id,
            'class_name': self.class_name,
            # 'bbox': self.bbox,
            # 'feature': self.feature,
            'keywords': self.keywords,
            'abstract': self.abstract
        }
        return str(node_dict)

    def __str__(self):
        node_dict = {
            "name": self.class_name + "#" + str(self.id),
            "feature_keywords": self.keywords,
            "abstract_information": self.abstract
        }
        return str(node_dict)

    def to_llm_keeper(self):
        node_dict = {
            "name": self.class_name,
            "feature_keywords": self.keywords,
            "abstract_information": self.abstract
        }
        return str(node_dict)

    def to_visual_description(self):
        visual_str = 'a '
        for k in self.keywords:
            visual_str += '<' + k + '>' + ' '
        visual_str += self.class_name
        return str(visual_str)

    def to_llm_asker(self, nearby_nodes):
        description = {
            "category": self.class_name,
            "visual_keywords": self.keywords,
            "close to": str([n.to_visual_description() for n in nearby_nodes]),
            "abstract_information": self.abstract
        }
        return str(description)


class Edge:  # 物品与物品之间的边
    def __init__(self, a: Node, b: Node, distance: float, description: list[str]):
        self.a: Node = a
        self.b: Node = b
        self.distance: float = distance  # metric distance

        self.description: list[str] = description  # spatial relationship, A <left> B means A is on the left side of B
        self.is_special = False

    def __repr__(self):
        edge_dict = {
            'a': self.a,
            'b': self.b,
            'distance': self.distance,
            'description': self.description
        }
        return str(edge_dict)

    def __str__(self):
        a_str = self.a.class_name + "#" + str(self.a.id)
        b_str = self.b.class_name + "#" + str(self.b.id)
        description_str = a_str + str(self.description) + b_str + ", distance: " + "{:.1f}".format(self.distance)
        return description_str

    def __eq__(self, other):
        assert isinstance(other, Edge)
        return (self.a == other.a and self.b == other.b) or (self.a == other.b and self.b == other.a)

    def __lt__(self, other):
        if isinstance(other, Edge):
            return self.distance < other.distance
        if isinstance(other, float):
            return self.distance < other

    def __gt__(self, other):
        if isinstance(other, Edge):
            return self.distance > other.distance
        if isinstance(other, float):
            return self.distance > other

    def __le__(self, other):
        if isinstance(other, Edge):
            return self.distance <= other.distance
        if isinstance(other, float):
            return self.distance <= other

    def __ge__(self, other):
        if isinstance(other, Edge):
            return self.distance >= other.distance
        if isinstance(other, float):
            return self.distance >= other

    def __mul__(self, other):
        assert isinstance(other, float)
        return other * self.distance

    def __rmul__(self, other):
        return self.__mul__(other)

    def to_llm_spatial_judge(self):
        description_str = self.a.class_name + "#" + str(self.a.id) + " " + str(
            self.description) + " to " + self.b.class_name + "#" + str(self.b.id)
        return description_str
