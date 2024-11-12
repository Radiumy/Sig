from math import sqrt
import hydra
from tqdm import tqdm
import utils
import ast
import re
from omegaconf import DictConfig
from wrappers.detectors.DetectorWrapper import Detector
from wrappers.CLIPs.CLIPWrapper import CLIP
from wrappers.LLMs.LLMWrapper import LLM
import os
import glob
from datetime import datetime
import PIL.Image
import json
from omegaconf import OmegaConf
from core_datatype import *
import torch.nn.functional as F
import open3d as o3d
import networkx as nx
import csv
from natsort import natsorted
import copy
class SIG:
    def __init__(self, config,*args):
        if isinstance(config, DictConfig):  # 生成nodes的构造方法
            self.config = config
            self.dataset = config.dataset
            if os.path.exists(os.path.join(self.dataset, "exps", config.exp_name)):
                # 获取当前时间
                current_time = datetime.now()
                # 转换为字符串，格式为 "YYYY-MM-DD HH:MM:SS"
                time_str = current_time.strftime(" %Y-%m-%d %H:%M:%S")
                config.exp_name += time_str
            self.exp_path = os.path.join(self.dataset, "exps", config.exp_name)
            os.makedirs(self.exp_path, exist_ok=True)
            self.single_frame = config.single_frame
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"{self.device=}")
            self.detector = Detector(config.DETECTOR, self.device)  # 识别+分割器
            self.clip = CLIP(config.CLIP, self.device)
            self.llm = LLM(config.LLM)
            self.processor3D = utils.Processor3D(config.PROCESSOR3D, self.device)
            self.objects_map: list[Object] = []
            self.generate_nodes_by_rgbd()
            self.save_nodes()
            self.save_config()

        elif isinstance(config, str):  # 用事先构造的nodes生成SIG，然后提问
            config_path = config
            nodes_json_path = os.path.join(config_path, "nodes.json")
            hydra.initialize(config_path=config_path, version_base=None)
            self.config = hydra.compose(config_name="saved_config.yaml")
            # Initialize other components if necessary, e.g., detector, clip, llm, processor3D, etc.
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.clip = CLIP(self.config.CLIP, self.device)
            self.llm = LLM(self.config.LLM)

            # SIG
            self.graph = nx.DiGraph()
            self.edges = []
            self.nodes:list[Node] = []
            # query graph
            self.query_graph = nx.Graph()
            self.query_nodes = []  # index0 is always the target
            self.query_edges = []
            self.query_str = ""
            # candidate star sub-graphs
            self.candidate_graphs = []
            print("Generating Nodes...")
            self.generate_nodes_by_json(nodes_json_path)
            print("Generating Edges...")
            self.__generate_edges(args[0])
            print("SIG generated !")

    def __generate_edges(self,k):
        for i, a in enumerate(self.nodes):
            id_distance = []
            for j, b in enumerate(self.nodes):
                if i == j:
                    continue

                xc_a,yc_a,zc_a = a.bbox3d_center
                xc_b,yc_b,zc_b = b.bbox3d_center
                distance = sqrt((xc_a - xc_b) ** 2 + (yc_a - yc_b) ** 2 + (zc_a - zc_b) ** 2)
                id_distance.append((j, distance))
            id_distance.sort(key=lambda x: x[1])
            id_distance = id_distance[:int(k)]
            for j in id_distance:
                description = ["near"]
                self.edges.append(Edge(a, self.nodes[j[0]], j[1], description))
        for e in self.edges:
            self.graph.add_edge(e.a.id, e.b.id, weight=e)

    def detect_one_frame(self, rgb: PIL.Image, depth: np.array, pose=(0, 0, 0, 0, 0, 0, 1)):
        """
        对单帧进行识别，包括识别，分割，CLIP特征提取
        :param rgb: PIL的8比特jpg图像
        :param depth: np.array, 已经变换到以米为单位
        :param pose: 此时的相机位姿，7个数字组成的元组 (x,y,z,Rx,Ry,Rz,w)
        :return: detection3d_list: 由DetectionResult组成的列表
        """

        # 识别+分割, 得到Detection2D组成的列表
        detection2d_list: list[Detection2D] = self.detector(rgb)
        if len(detection2d_list) == 0:
            return [], []

        # 对Detection2D依次提取clip特征
        for det in detection2d_list:
            det.image_patch = utils.get_image_patch(rgb, det.bbox2d)
            det.clip_feat = self.clip(det.image_patch)

        # 按照concept graphs的代码获取2d检测结果对应的3d结果,以及在此期间筛选过后的2d结果
        detection2d_list, detection3d_list = self.processor3D.from_detection2d_to_3d(detection2d_list, rgb, depth, pose)

        return detection2d_list, detection3d_list

    def generate_nodes_by_rgbd(self):
        """
        得到self.nodes_list，保存到json
        :return:
        """
        if self.single_frame:  # 单帧
            rgb_paths = [self.dataset + "/rgb.jpg"]
            depth_paths = [self.dataset + "/depth.png"]
            poses = [(0, 0, 0, 0, 0, 0, 1.0)]
        else:  # 多帧
            rgb_paths = natsorted(glob.glob(f"{self.dataset}/rgb/rgb_*.png"))
            depth_paths = natsorted(glob.glob(f"{self.dataset}/depth/depth_*.png"))
            poses = []
            # 打开txt文件进行读取
            with open(self.dataset + "/poses.txt", "r") as file:
                reader = csv.reader(file)
                for row in reader:
                    # 将每行的数据解包
                    (index, x, y, z, qx, qy, qz, qw, t1, t2, t3) = map(float, row)
                    poses.append((x,y,z,qx,qy,qz,qw))


            assert len(rgb_paths) == len(depth_paths) == len(poses), "rbg图像，深度图像和相机位姿的数量不相等"
        index = 0
        size = len(rgb_paths)
        for rgb_path, depth_path, pose in tqdm(zip(rgb_paths, depth_paths, poses), total=len(rgb_paths),
                                               desc="Processing frames"):
            index+=1
            rgb_image = PIL.Image.open(rgb_path)
            # 读取RGB图，保证以RGB模式读入
            if rgb_image.mode != "RGB":
                rgb_image = rgb_image.convert("RGB")
            # 读取16bit PNG深度图，然后转换成float32的numpy数组，除以scale之后，单位变成米
            depth_image: ndarray = np.array(PIL.Image.open(depth_path),
                                            dtype='float32') / self.config.depth_scale  # 读取原始png，变换到以米为单位的np数组
            # 进行一帧识别，获得两个列表，分别是2D识别结果，和对应的3D实例
            detection2d_list, detection3d_list = self.detect_one_frame(rgb_image, depth_image, pose)
            if len(detection2d_list) == 0:
                continue
            # 识别到的结果和已经在地图上的物体做匹配，每个det3d的is_new和associate_to会被更新
            self.processor3D.associate(detection3d_list, self.objects_map)
            # 遍历识别结果

            for det2d, det3d in zip(detection2d_list, detection3d_list):
                if det3d.is_new:  # 是一个崭新的物体，没有配对到已有物体上
                    new_object = Object(det2d, det3d)
                    self.objects_map.append(new_object)
                else:  # 需要和已有的某个物体做融合
                    # 合并点云，更新bbox3d
                    obj_id = det3d.associate_to
                    self.objects_map[obj_id].pcd, self.objects_map[obj_id].bbox3d \
                        = self.processor3D.merge_pcd_and_bbox3d(self.objects_map[obj_id].pcd, det3d.pcd)
                    # 合并CLIP特征,简单的加权平均。
                    # 0 TODO: 别的工作（好像是BBQ）提出，给新的CLIP分配更大的权重可以有利于后续帧的association，可以试试
                    clip_ft = (self.objects_map[obj_id].clip_feature * len(self.objects_map[obj_id].det2d_record)
                               + det3d.clip_feature) / (len(self.objects_map[obj_id].det2d_record) + 1)
                    self.objects_map[obj_id].clip_feature = F.normalize(clip_ft, dim=0)
                    self.objects_map[obj_id].det2d_record.append(det2d)

            pcd_path = os.path.join(self.exp_path, "final_pcd.ply")
            if index == size:
                if self.config.debug:
                    shows = []
                    pcds = []
                    for det in self.objects_map:
                        pcds.append(det.pcd)
                        shows.append(det.bbox3d)
                # o3d.visualization.draw_geometries(shows)
                    merged_pcd = o3d.geometry.PointCloud()
                    for p in pcds:
                        merged_pcd += p
                    o3d.io.write_point_cloud(pcd_path,merged_pcd)
                        
                    
                    
                    
                    
                    
                    # o3d.visualization.draw_geometries(shows)

            # 0 TODO: 可以适时地clean一下objects_map, 包括去噪，扔掉太小的，合并重叠的。
            # for obj in self.objects_map:
            # obj.pcd = self.processor3D.pcd_denoise_dbscan(obj.pcd)
            # 可以引入一些filter机制，比如扔掉太小的之类的

        # 0 TODO: 可以对objects_map做一下后处理，筛掉一些过于小的，重叠过多的，或者det2d_record太少的。

        for obj in self.objects_map:
            # 用LLM描述物体，做caption
            # 0 TODO：这里是取第一次识别的结果做描述，可以引入一种策略来选择描述哪一次识别结果。因为第一次识别的结果可能在画面边缘，物体没有照全。
            desc = self.__generate_object_keywords(obj.det2d_record[0])
            obj.caption = desc[:-1]
            obj.name = desc[-1][1:-1]
            print(desc)
            # 0 TODO：用LLM判断地标性。目前的代码直接给每个obj的is_landmark赋了True

        # self.save_nodes()

    def generate_nodes_by_json(self, json_file):
        # 从json读取nodes
        print("generating nodes by json")
        with open(json_file, 'r') as file:
            data = json.load(file)  # Load JSON data as a dictionary
        for d in data:
            node = Node(d['id'], d['class_name'], np.array(d['bbox3d_center']), np.array(d['bbox3d_extent']),
                                   torch.tensor(d['clip_feat'], device=self.device), d['caption'], [])
            self.nodes.append(node)
            self.graph.add_node(d['id'])
            print(node)

    def save_config(self):
        # 保存配置文件
        config_save_path = os.path.join(self.exp_path, "saved_config.yaml")
        with open(config_save_path, "w") as f:
            OmegaConf.save(self.config, f)

    def save_nodes(self):
        data = []
        index = 0
        for obj in self.objects_map:
            # 构造字典，每个 node 对象的属性转换为字典项
            node_data = {
                "id": index,
                "class_name": obj.name,
                "caption": obj.caption,
                "clip_feat": obj.clip_feature.tolist(),  # 假设为长度512的列表
                "bbox3d_extent": obj.bbox3d.extent.tolist(),  # 假设为8x3的列表
                "bbox3d_center": obj.bbox3d.center.tolist(),
                "is_landmark": obj.is_landmark,
            }
            data.append(node_data)
            index += 1
        # 保存为 JSON 文件
        filename = os.path.join(self.exp_path, "nodes.json")

        with open(filename, "w") as f:
            json.dump(data, f, indent=2)

    def __generate_object_keywords(self, det2d: Detection2D):

        image_encoded = utils.encode_image_from_pil(det2d.image_patch)
        with open('prompts/keywords.txt', 'r', encoding='utf-8') as file:
            keywords_prompt_str = file.read()

        question = "It's a picture of " + det2d.class_name + ", describe it."

        match = re.search(r'\[.*?]', self.llm(keywords_prompt_str, question, image_encoded))
        assert match is not None, "No list found in the string"
        list_str = match.group(0)  # 提取匹配到的列表部分
        # 使用 ast.literal_eval 将其转换为真正的列表
        parsed_list = ast.literal_eval(list_str)

        return parsed_list

    def __parse_instruction(self, instruction: str) -> dict:
        # 对指令做parse
        with open('prompts/parse.txt', 'r', encoding='utf-8') as file:
            parse_prompt = file.read()

        res = self.llm(parse_prompt, instruction)

        # 使用正则表达式提取JSON部分
        json_string = re.search(r'\{.*}', res, re.DOTALL).group(0)
        # 解析JSON
        data = json.loads(json_string)
        return data

    def __generate_query_graph(self, instruction_parse: dict[str, str]):
        def extract_feature_keywords(text):
            # 使用正则表达式提取所有用 <> 包含的内容
            features = re.findall(r'<(.*?)>', text)
            return features

        def extract_relationship(text):
            # 使用正则表达式提取数据
            pattern = r'([\w\s]+)#(\d+) <([^<>]+)> ([\w\s]+)#(\d+)'
            match = re.search(pattern, text)

            assert match is not None, "No match found"
            # 提取各部分数据
            a_id = int(match.group(2))  # 第一个 # 后面的整数
            description = match.group(3).split()  # <> 中间的字符串
            b_id = int(match.group(5))  # 第二个 # 后面的整数

            return a_id, description, b_id

        """
        {
            "objects": ["laptop#a", "book#b"],
            "target": "laptop#a",
            "visual": ["laptop#a <silver>", "book#b <blue>"],
            "spatial": ["laptop#a <near left> book#b"],
            "abstract": ["laptop#a <owned by> Hefeng"],
        }
        """
        # make nodes
        for obj in instruction_parse["objects"]:
            keywords = []
            abstract = []
            for visual_keywords in instruction_parse["visual"]:
                if obj in visual_keywords:
                    keywords = extract_feature_keywords(visual_keywords)

            for abst in instruction_parse["abstract"]:
                if obj in abst:
                    index = abst.find('<')
                    abstract.append(abst[index:])

            index = obj.find('#')
            class_name = obj[:index]
            id_ = int(obj[index + 1:])

            # visual text features
            text_input = 'a '
            for keyword in keywords:
                text_input += keyword + ' '
            text_input += class_name
            clip_feat = self.clip(text_input).float()
            


            node = Node(id_=id_,
                        class_name=class_name,
                        bbox3d_center=None,
                        bbox3d_extent=None,
                        feature=clip_feat,
                        keywords=keywords,
                        abstract=abstract
                        )
            self.query_graph.add_node(node.id)
            self.query_nodes.append(node)

        # make edges
        for r in instruction_parse['spatial']:
            a_id, description, b_id = extract_relationship(r)
            edge = Edge(a=self.query_nodes[a_id],
                        b=self.query_nodes[b_id],
                        distance=-1,
                        description=description,
                        )
            self.query_edges.append(edge)
            self.query_graph.add_edge(a_id, b_id, weight=edge)

    def __llm_keeper(self, node: Node) -> bool:
        # 用LLM，根据节点的类别、视觉keywords，abstract信息做矛盾检测
        with open('prompts/llm_keeper.txt', 'r', encoding='utf-8') as file:
            keeper_prompt = file.read()
        keeper_str = 'OBSERVATION:\n' + node.to_llm_keeper()
        keeper_str += '\nTARGET:\n' + self.query_nodes[0].to_llm_keeper()

        return 'True' in self.llm(keeper_prompt, keeper_str)


    def __search_candidate_nodes(self):
        # 只保留可能的节点。
        # 先根据visual特征与query的相似对，对所有node进行排序
        # 然后用llm keeper保留视觉特征符合query视觉要求的节点

        # 0 TODO: 这里按照CLIP相似性排序，有可能把类别不正确但是CLIP更像的排前面，导致llm keeper提前截断。
        # 0 TODO：所以这里加了一个trick，当LLM连续多次判断节点不符合视觉特征，才停止
        candidate_nodes_visual = []
        nodes_sorted = sorted(self.nodes, key=lambda item: (item * self.query_nodes[0]), reverse=True)
        no_count = 0
        for node in nodes_sorted:
            if not self.__llm_keeper(node):
                if no_count < 6:
                    no_count += 1
                else:
                    break
            else:
                no_count = 0
                candidate_nodes_visual.append(node)


        return candidate_nodes_visual

    def __generate_candidate_subgraphs(self, candidate_nodes:list[Node]):
        """
        根据candidate nodes生成对应的子星图。
        """

        # 1. 生成子星图
        print('Generating Sub-Graphs...')
        subgraphs_unfiltered = []
        for n in candidate_nodes:
            subgraph = nx.DiGraph()
            out_edges = self.graph.out_edges(n.id, data=True)
            subgraph.add_edges_from(out_edges)
            subgraphs_unfiltered.append(subgraph)
        if len(subgraphs_unfiltered) == 1:
            return subgraphs_unfiltered, candidate_nodes[:]
        # 2. 切断候选节点彼此之间的边
        for i, sg in enumerate(subgraphs_unfiltered):
            for j, n in enumerate(candidate_nodes):
                if i == j: continue
                if sg.has_edge(candidate_nodes[i].id, candidate_nodes[j].id):
                    sg.remove_node(candidate_nodes[j].id)

        # 3. 删除所有子星图中共同存在的边缘节点
        # 统计所有子星图中包含的节点
        print('Filtering common boundary nodes...')
        all_nodes_in_subgraphs = [set(sg.nodes) for sg in subgraphs_unfiltered]
        common_nodes = set.intersection(*all_nodes_in_subgraphs)

        # 删除所有子星图中的共同节点
        for sg in subgraphs_unfiltered:
            sg.remove_nodes_from(common_nodes)

        # 计算所有中心节点的共同关键词
        print('Filtering common keywords from each center node...')
        all_keywords = [set(node.keywords) for node in candidate_nodes]
        common_keywords = set.intersection(*all_keywords)

        candidate_nodes = candidate_nodes[:]  # 深拷贝一份，防止修改原来的nodes
        # 删除每个中心节点的共同关键词
        for node in candidate_nodes:
            node.keywords = [kw for kw in node.keywords if kw not in common_keywords]


        return subgraphs_unfiltered, candidate_nodes

    def __ask_human(self, candidate_graphs, candidate_nodes):
        stri = "User Query:\n"+self.query_str+"\n"
        stri+= "Your Observation:\n"
        idx = 0
        for node, graph in zip(candidate_nodes, candidate_graphs):
            idx += 1
            stri += "Candidate " + str(idx) +":\n"
            nearby_nodes = [self.nodes[i] for i in list(graph.successors(node.id))]
            stri += node.to_llm_asker(nearby_nodes)
            stri += "\n"

        with open('prompts/ask_human.txt', 'r', encoding='utf-8') as file:
            prompt = file.read()
        print(self.llm(prompt, stri))

    def query(self, instruction):
        self.query_str = "give me " + instruction
        self.query_graph = nx.Graph()
        self.query_nodes = []
        self.query_edges = []
        # candidate star sub-graphs
        print("Parsing instruction ...")
        instruction_parse = self.__parse_instruction(instruction)  # return json.
        print(instruction_parse)
        print("Done")
        print("Generating query graph ...")
        # 由parse出来的字典，生成查询图
        self.__generate_query_graph(instruction_parse)
        print("Done")
        print("Searching for candidate nodes ...")
        candidate_nodes:list[Node] = self.__search_candidate_nodes()  # 候选节点

        # 剪枝后的候选子图，删除公共keywords之后的候选节点
        candidate_graphs, candidate_nodes = self.__generate_candidate_subgraphs(candidate_nodes)
        # for l in candidate_nodes:
        #     print(l)

        self.__ask_human(candidate_graphs, candidate_nodes)
        return
