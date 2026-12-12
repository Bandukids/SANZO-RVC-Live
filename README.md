# 声屿 · RVC-Livetime

Windows 实时变声器。支持本地音效、RVC 音色转换、四秒录音对比、耳机监听，以及通过虚拟声卡向 YY 语音输出。提供中文桌面界面、浏览器界面和经典版。

## 快速开始

使用 64 位 Windows、Python 3.11–3.13（含 Tk）和 PowerShell。在仓库根目录运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如需 NVIDIA 加速或训练，请先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)为这个虚拟环境安装适配显卡的 CUDA 版本。

1. 双击 **一键配置.cmd** 获取 HuBERT 和示例音色，或自行导入可信且有权使用的模型。离线音效可跳过模型配置。
2. 双击 **启动变声器.cmd**，选择实体麦克风和耳机。先录 4 秒，切换音色后点击重听。
3. 如需语音软件接入，安装 [VB-CABLE](https://vb-audio.com/Cable/) 并重启。变声器输出选 CABLE Input，YY 麦克风选 CABLE Output，扬声器选耳机。先在 YY 试麦，避免选错设备传出原声。可用环境变量 `YY_EXE` 指定 YY.exe 路径。

桌面模式需要 WebView2 Runtime、.NET Framework 编译器及配套的 WebView2 Core、WinForms 和 x64 Loader DLL。可将匹配的 DLL 放在 WebView2SDK 目录，程序也会检查部分 Office 和 Logi 安装目录。缺少组件时自动尝试本机浏览器，再回退到经典版。也可直接启动 **浏览器版.cmd** 或 **经典版.cmd**。浏览器入口仅供本机访问，不要分享启动地址。

## 训练与数据管理

桌面或浏览器版点击 **训练**，添加本人或获授权的单人干声，建议约 10 分钟。先用 100 步快速档试听。录音清单只引用本地文件，移除条目不删除原件。输出在 `models/trained/`。

实验性微调以固定的 youzhanv2-xi 模型为起点，更新说话人嵌入和部分解码器层。可能残留起始音色。未实现完整对抗训练、检索索引和断点续训。训练需要 NVIDIA CUDA。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest -q test_voice test_connection test_training
```

更多操作与故障排查见 [使用说明](使用说明.txt)。仓库不含模型、用户录音、驱动和第三方运行时。

## 来源与使用

推理组件来自 [RVC-Project 2.2.231006](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/2.2.231006)，保留 [上游 MIT 许可证](infer/LICENSE)。示例文件来源为 [licyk/rvc-model](https://huggingface.co/licyk/rvc-model)。请分别核实所用模型与数据的授权范围。项目与 YY 官方无关联。
