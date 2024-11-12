import multiprocessing as mp
import cv2
import sys
from detectron2.config import get_cfg
from detectron2.data.detection_utils import read_image

sys.path.insert(0, 'third_party/CenterNet2/')
from centernet.config import add_centernet_config
from detic.config import add_detic_config
from detic.predictor import VisualizationDemo

# constants
WINDOW_NAME = "Detic"


class DeticDetector:
    def __init__(self, config_file='configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml',
                 use_cpu=True,
                 vocabulary='custom',
                 custom_vocabulary='green',
                 pred_all_class=False,
                 confidence_threshold=0.5,
                 opts=['MODEL.WEIGHTS', 'models/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth']):
        mp.set_start_method("spawn", force=True)
        self.__setup_cfg(use_cpu, config_file, pred_all_class, confidence_threshold, opts)
        self.runner = VisualizationDemo(self.cfg, vocabulary, custom_vocabulary)

    def detect(self, image_path, ifshow=True):
        img = read_image(image_path, format="BGR")
        predictions, visualized_output = self.runner.run_on_image(img)
        print(predictions)  # detectron2.structures.instances.Instances
        if ifshow:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.imshow(WINDOW_NAME, visualized_output.get_image()[:, :, ::-1])
            # cv2.waitKey(0)  # esc to quit
            cv2.waitKey(10)  # wait for 10ms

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



if __name__ == '__main__':
    det = DeticDetector()
    det.detect('../data/4.jpeg')
