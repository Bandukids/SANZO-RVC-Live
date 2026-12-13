# SANZO-RVC-Live

中文离线变声器，支持 Windows 和 Android。录音、推理和音频导出都在本机进行。

| 平台 | 下载 | 支持的功能 |
|---|---|---|
| Android 8.0+，ARM64 / x86_64 | [签名 APK](https://github.com/Bandukids/SANZO-RVC-Live/releases/download/v0.2.0/SANZO-RVC-Live-Android.apk) | 录音、导入 WAV、音效、RVC、耳机监听、导出 WAV |
| Windows 64 位 | [Windows 源码与启动脚本](https://github.com/Bandukids/SANZO-RVC-Live/releases/download/v0.2.0/SANZO-RVC-Live-Windows.zip) | 实时变声、四秒试听对比、虚拟声卡输出、训练和安卓音色导出 |

[版本说明与 SHA-256 校验文件](https://github.com/Bandukids/SANZO-RVC-Live/releases/tag/v0.2.0)

## Android 快速开始

安装 APK 后可直接录音或导入一段 0.5 至 30 秒的 WAV。选「明亮」「低沉」或「机甲」试听，无需下载模型。使用 AI 变声时，在电脑上运行 `导出安卓音色.cmd`，将转换好的 ONNX 文件复制到手机，点「RVC → 导入音色」。详见[安卓版使用说明](android/README.md)。

安卓端支持本机播放和耳机返听，无法直接替换同一部手机上 YY 的麦克风。需要通话变声时请使用 Windows 版和虚拟声卡。

## Windows 快速开始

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

## 音色库和实时推理

「极速」「低延迟」「均衡」「稳定」分别处理 40、80、100、160 毫秒的音频块。窗口底部显示单块处理耗时和块时长。实际听感延迟还受设备缓冲和模型前瞻影响。高负载下出现断续时请选均衡或稳定。

调节非零索引强度时复用已加载的索引，换音色时复用兼容的特征和音高模型。已有试听录音时可勾选「选用后自动重听」。录音被噪声门限挡住时，根据提示调低门限即可重听。

桌面与浏览器版提供 15 个女声、13 个男声、47 个原神角色、6 套 MyGO 音色和 4 个附加示例，可在「音色库」按需下载。文件保存在 `models/library/`，可续传并校验 SHA-256。点击「选用」后用同一段录音重听。男女声预设分别增减 8 个半音，可按实际听感调整。

「MyGO」包含 [Wanlau 发布的 MyGO!!!!! 音色](https://huggingface.co/Wanlau/RVC_BanGDream)。五位成员均有独立模型和配套索引，长崎爽世保留 Soyo0、Soyo1 两个版本。每套文件按中文名称配对，保存到 `models/library/MyGO/`。

「原神」分类使用 [ArkanDash 的日语配音 v2 模型包](https://huggingface.co/ArkanDash/rvc-genshin-impact/tree/main/prezipped/v2)，支持中英文名搜索。下载完成后自动解压并配对索引，已安装的角色优先显示。请保留对应目录内的 `.pth`、`.index` 和 `manifest.json`，并确认用途已获授权。

「音高与索引」可下载约 181 MB 的 RMVPE，自动模式在 CUDA 和权重就绪时启用，否则使用自相关。配套 FAISS 索引默认强度 40%，设为 0 关闭。自行导入的音色请手动选择可信索引。部分音色仅提供权重。声音断续时可选择稳定模式。

## 训练与数据管理

桌面或浏览器版点击 **训练**，添加本人或获授权的单人干声，建议约 10 分钟。先用 100 步快速档试听。录音清单只引用本地文件，移除条目不删除原件。输出在 `models/trained/`。

两种训练都需要 NVIDIA CUDA。轻量微调从 youzhanv2-xi 开始，可能残留起始音色。完整训练从 RVC v2 48 kHz 的预训练生成器和判别器开始，使用 HuBERT 和 RMVPE，导出推理权重及 768 维索引。每 500 步、主动停止和训练结束时保存约 1.3 GB 的断点。再次训练时使用相同名称和录音清单，勾选续训并选择目标总轮数。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -q
```

更多操作与故障排查见 [使用说明](使用说明.txt)。仓库不含模型、用户录音、驱动和第三方运行时。

## 来源与使用

推理、RMVPE 和训练参考 [RVC-Project 2.2.231006](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/2.2.231006)，保留 [上游 MIT 许可证](infer/LICENSE)。示例和底模来自 [licyk/rvc-model](https://huggingface.co/licyk/rvc-model)。男女声音色来自 [chaye741](https://huggingface.co/chaye741/RVC-Voice-Models) 及 [maotianchen](https://huggingface.co/maotianchen/maobailing_rvc)。请分别核实所用模型与数据的授权范围。项目与 YY 官方无关联。
