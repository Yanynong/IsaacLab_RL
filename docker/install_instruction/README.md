# IsaacLab Robot Brain System 具身智能框架部署指南

1. 克隆 `isaaclab` 代码仓库并安装

    ```bash
    git clone https://github.com/SevenFo/IsaacLab.git
    cd IsaacLab
    git checkout dev_502_bg_sm_align_demo_v0
    参考代码仓库中的 README.md 进行安装 (本地路径为 `/home/ps/Projects/isaac-lab-workspace/IsaacLabLatest/IsaacLab/README.md`)
    ```

2. 下载并解压 `env.zip` 压缩包到 `env_assets` 目录，里面包含了所有使用到的数字资产。本地整理后，原始压缩包归档在 `achieved/assets_archive/env.zip`，运行时使用解压后的 `env_assets/`。
    - 文件名：env.zip
    - 下载链接：<https://bhpan.buaa.edu.cn/link/AA990B35D4B4A847FDABBA291FFEFB0C23>
    - 提取码：GVrJ

    ```bash
    mkdir env_assets
    unzip env.zip -d env_assets
    ```

3. 克隆 `Agibot-World` 代码仓库并安装（建议新建一个虚拟环境，与 IsaacLab 隔离，如果是在构造 docker 镜像，建议新建一个 docker 镜像，单独构建 Agibot-World 镜像）

    ```bash
    git clone https://github.com/SevenFo/AgiBot-World
    cd AgiBot-World
    git checkout dev-250930
    参考代码仓库中的 README.md 进行安装 (本地路径为 `/home/ps/Projects/AgiBot-World/README.md`)
    ```

    1. 部署 `VLA` 模型
        - 下载 [模型权重文件](https://bhpan.buaa.edu.cn/link/AAE006BFEA8DA849C4A7AD8DCB5FF75338)并解压，提取码：TvU6, 本地路径为 (`/data/shared_folder/go1model/ckpt.zip`)
        - 下载 [数据集状态文件](https://bhpan.buaa.edu.cn/link/AA72AAE55B905C4DB1BB43B0BA08707D79)并解压，提取码：7LoR, 本地路径为 (`/data/shared_folder/go1model/dataset_stats.zip`)
        - 运行部署脚本

            ```bash
            python evaluate/deploy.py --model_path ckpt/checkpoint-72200 --data_stats_path dataset_state/1014/dataset_stats.json --port 2000
            ```

4. 参考 [IsaacLab README.md](https://github.com/SevenFo/IsaacLab/blob/dev_502_bg_sm_align_demo_v0/README.md) 开始使用 Robot Brain System 具身智能框架
   1. 添加配置文件
       - 在 `robot_brain_system/conf` 下新建文件夹 `override`
       - 将下面的配置文件添加到 `override` 文件夹中的 `buaa.yaml` 文件中

            ```yaml
            # @package _global_
            defaults:
                - _self_
            
            simulator:
                headless: false
                num_envs: 1
                device: "cuda"

            brain:
                adapter:
                    model: "qwen-vl" # MiniCPM-V-4_5
                    adapter_type: "openai"
                    args:
                    api_key: "123"  
                    base_url: "http://0.0.0.0:8000/v1" # 注意修改成本地部署的 VLM 服务地址

            monitoring:
                log_level: "DEBUG"
            ```

   2. 本地部署 VLM 服务参考命令 (如果是 docker 部署，请直接利用 vllm 的 docker 镜像，模型路径为 `/quick_data/models/Qwen/Qwen3-VL-30B-A3B-Instruct-FP8/`)

        ```bash
        CUDA_VISIBLE_DEVICES=0,2 vllm serve /quick_data/models/Qwen/Qwen3-VL-30B-A3B-Instruct-FP8/   --tensor-parallel-size 2   --mm-encoder-tp-mode data   --enable-expert-parallel   --async-scheduling  --limit-mm-per-prompt.video 0 --max-model-len 24000
        ```
