# 部署方案
## 第一部分：安装虚拟环境
1. 安装anaconda:<br>
    从官网下载anaconda: [https://www.anaconda.com/download](https://www.anaconda.com/download)
2. 打开“Anaconda Prompt”或 PowerShell，创建环境并激活：<br>
    `conda create -n union-assistant python=3.10 -y`<br>
     `conda activate union-assistant`
3. 安装 PyTorch:<br>
`python -m pip install --upgrade pip `<br>
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
4. 安装通用依赖<br>
`pip install "transformers==4.*" "peft==0.*" "sentence-transformers==2.*" accelerate datasets einops scipy pandas openpyxl
`
5. 安装 FAISS<br>
`conda install -y -c conda-forge faiss-cpu`
6. 安装 bitsandbytes<br>
`pip install bitsandbytes==0.48.1
`
## 第二部分：配置仓库
1. 克隆仓库:<br>
`git clone <你的GitHub仓库地址>`<br>`
cd <你的仓库目录>
`
2. 下载基座模型（base model）:<br>
- 前往 [https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
- 注册账号并申请访问，等待访问被批准后
- 进入[https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)建立一个新的token
- 打开你想要保存文件的那个和目录 `cd D:\Projects\YourRepo\modelRaw`
- 使用Hugging Face CLI 命令 
  - `pip install huggingface_hub`
  - `huggingface-cli login  # 输入刚刚建立的token`
  - `huggingface-cli download meta-llama/Meta-Llama-3-8B-Instruct --include "original/*" --local-dir Meta-Llama-3-8B-Instruct`
  - 等待下载完成，你应该会看到保存目录中存在一下结构![img.png](img.png)
3. 确认项目结构完好：
```
<repo_root>/
├─ modelRaw/                # ← 放基座模型（transformers 权重 + 分词器）
├─ union-lora-final/        # ← 放 LoRA 适配器
└─ data/
   └─ unionIndex/           # ← 放 RAG 索引（faiss.index / store.jsonl / positions.jsonl）
        └─ faiss.index
        └─ meta.json
        └─ positions.jsonl
        └─ store.jsonl
```
4. 运行：
- 运行fine-tuning模型：
`python final.py --q "If I encounter an event which I believe violates the CA, is there a deadline to file a grievance?" `
引号中可以修改问题
- 运行单纯RAG+基座模型：
`python quary.py --q "deadline to file a grievance?" `