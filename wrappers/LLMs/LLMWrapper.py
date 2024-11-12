from openai import OpenAI
from zhipuai import ZhipuAI


class LLM:
    def __init__(self,cfg):
        self.model = cfg.model
        if cfg.type == "GPT-4o":
            self.client = OpenAI(api_key=cfg.api_key,
                                     base_url=cfg.base_url)
        elif cfg.type == "GLM-4":
            self.client = ZhipuAI(api_key=cfg.api_key)


    def __call__(self, prompt:str ,question:str, image_str = None):
        if image_str is not None:
            completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt + question
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_str}"
                                }
                            }
                        ]
                    }
                ],
                model=self.model,
            )
            return completion.choices[0].message.content
        else:
            completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt + question
                            }
                        ]
                    }
                ],
                model=self.model,
            )
            return completion.choices[0].message.content