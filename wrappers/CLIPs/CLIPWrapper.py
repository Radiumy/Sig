import clip
import torch
class CLIP:
    def __init__(self,name:str, device:torch.device):
        print("===加载CLIP模型"+ name +"中===")
        self.device = device
        self.clip_model, self.clip_preprocess = clip.load(name, device=self.device)
        print("===加载完毕===")
        pass

    def __call__(self, content):
        """
        对内容提取clip特征
        :param content: str或者PIL的图片
        :return: (512, )的张量
        """
        if isinstance(content, str): # 对文本提取特征
            text_inputs = clip.tokenize([content]).to(self.device)
            with torch.no_grad():
                text_feature = self.clip_model.encode_text(text_inputs)
            feature = text_feature / text_feature.norm(dim=-1, keepdim=True)  # tensor (1, 512)

        else:  # 对图片
            roi_input = self.clip_preprocess(content).unsqueeze(0).to(self.device)
            # CLIP feature extraction
            with torch.no_grad():
                roi_feature = self.clip_model.encode_image(roi_input)
                # normalization
                feature = roi_feature / roi_feature.norm(dim=-1, keepdim=True)  # tensor (1, 512)

        return feature.squeeze(0) # tensor (512, )