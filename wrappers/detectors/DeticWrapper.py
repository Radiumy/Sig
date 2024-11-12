import multiprocessing as mp
import cv2
import sys
from detectron2.config import get_cfg
from detectron2.data.detection_utils import read_image
sys.path.insert(0, 'wrappers/detectors/Detic/third_party/CenterNet2')
sys.path.insert(0, 'wrappers/detectors/Detic')
from centernet.config import add_centernet_config
from detic.config import add_detic_config
from detic.predictor import VisualizationDemo
import numpy as np
import os


from wrappers.detectors.DetectorWrapper import Detection2D

# constants
WINDOW_NAME = "Detic"

# 获取当前文件的完整路径
file_path = os.path.abspath(__file__)
# 获取当前文件所在的目录
directory_path = os.path.dirname(file_path)

class DeticDetector:
    def __init__(self, device, use_custom_classes, classes, confidence_threshold):

        config_file = os.path.join(directory_path, 'Detic/configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml')
        pred_all_class = False,
        opts = ['MODEL.WEIGHTS', os.path.join(directory_path, 'Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth')]

        vocabulary = 'custom' if use_custom_classes else 'lvis'
        custom_vocabulary = ''
        for class_name in classes:
            custom_vocabulary += class_name
            custom_vocabulary += ','
        self.class_list = classes

        use_cpu = True if str(device) == 'cpu' else False


        mp.set_start_method("spawn", force=True)
        self.__setup_cfg(use_cpu, config_file, pred_all_class, confidence_threshold, opts)
        self.runner = VisualizationDemo(self.cfg, vocabulary, custom_vocabulary)

    def __call__(self, img, ifshow) -> list[Detection2D]:
        # 将 PIL 图片转换为 NumPy 数组
        opencv_image = np.array(img)

        # 如果是 RGB 格式，需要转换为 BGR（OpenCV 默认使用 BGR）
        if opencv_image.shape[2] == 3:  # 检查是否为彩色图片
            opencv_image = cv2.cvtColor(opencv_image, cv2.COLOR_RGB2BGR)

        predictions, visualized_output = self.runner.run_on_image(opencv_image)
        # print(predictions)  # detectron2.structures.instances.Instances
        if ifshow:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.imshow(WINDOW_NAME, visualized_output.get_image()[:, :, ::-1])
            cv2.waitKey(1)  # esc to quit
            cv2.destroyAllWindows()

        detection2d_list = []  # 由Detection组成的列表

        for i in range(len(predictions['instances'])):
            pred_box=predictions['instances'][i].get('pred_boxes').tensor[0].detach().cpu().numpy()  # (4,) ndarray
            pred_class=self.runner.metadata.thing_classes[predictions['instances'][i].get('pred_classes')]  # str
            pred_mask=predictions['instances'][i].get('pred_masks').squeeze(0).detach().cpu().numpy()  # (H, W) ndarray
            pred_score=predictions['instances'][i].get('scores').detach().cpu().item()  # float

            detection2d_list.append(Detection2D(pred_box, pred_class, pred_mask, pred_score))

        return detection2d_list

    def __setup_cfg(self, use_cpu, config_file, pred_all_class, confidence_threshold, opts):
        cfg = get_cfg()
        if use_cpu:
            cfg.MODEL.DEVICE = "cpu"
        add_centernet_config(cfg)
        add_detic_config(cfg)
        cfg.merge_from_file(config_file)
        cfg.merge_from_list(opts)
        # Set score_threshold for builtin models
        cfg.MODEL.RETINANET.SCORE_THRESH_TEST = confidence_threshold
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = confidence_threshold
        cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = confidence_threshold
        cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = 'rand'  # load later
        if not pred_all_class:
            cfg.MODEL.ROI_HEADS.ONE_CLASS_PER_PROPOSAL = True
        cfg.freeze()
        self.cfg = cfg


