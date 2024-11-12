from core_datatype import Detection2D

class Detector:
    def __init__(self, cfg, device):
        self.detector_type = cfg.detector
        self.segmentation_type = cfg.SAM
        self.device = device
        self.debug = cfg.debug



        if self.detector_type == 'detic':
            from wrappers.detectors.DeticWrapper import DeticDetector
            self.detector = DeticDetector(device, cfg.custom_classes, cfg.classes, cfg.confidence_threshold)

        # 0 TODO: 对yoloworld, dino和sam做包装

    def __call__(self, image)-> list[Detection2D]:
        """
        识别+分割, 务必确保检测器wrapper返回的结果类型是 list[Detection2D]
        :param image:
        :return: list[Detections]
        """
        return self.detector(image, self.debug)  # pred_boxes, pred_classes, pred_masks, pred_scores