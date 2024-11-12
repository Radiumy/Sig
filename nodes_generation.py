import hydra
from omegaconf import DictConfig
from sig import SIG

@hydra.main(version_base=None, config_path="config", config_name="config1")  # 在这里修改实验的配置
def main(cfg: DictConfig):

    sig = SIG(cfg)
    # sig.save_nodes()

if __name__ == "__main__":
    main()


