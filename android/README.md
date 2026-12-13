# SANZO-RVC-Live · Android 0.2.0

适用于 Android 8.0 及以上的 64 位 ARM 手机，也可安装在 x86_64 模拟器上。录音、变声和试听都在本机完成。应用只请求麦克风权限，文件读写通过系统选择器完成。手机端不含训练或数据管理功能。

## 第一次使用

1. 下载并安装 [SANZO-RVC-Live-Android.apk](https://github.com/Bandukids/SANZO-RVC-Live/releases/download/v0.2.0/SANZO-RVC-Live-Android.apk)。可在[发布页](https://github.com/Bandukids/SANZO-RVC-Live/releases/tag/v0.2.0)下载 SHA256SUMS 校验文件。
2. 点 **录音**，允许使用麦克风。说几秒钟后点 **完成录音**，再点 **试听**。可以在明亮、低沉、机甲和原声之间来回切换。先用这一步检查录音是否正常，无需安装模型。
3. 也可点 **导入 WAV** 打开已有音频，不需要麦克风权限。支持 0.5 至 30 秒、8 至 48 kHz、单声道或双声道的 16 位 PCM WAV。用音高、音量滑块微调，点 **导出 WAV** 保存 48 kHz 的结果。成功录音或导入会替换上一段，退出应用会丢失未导出的内容。
4. 用 **耳机监听** 听自己的变声，请先调低音量。优先使用有线耳机。切到后台会停止录音和监听。若声音无响应，检查系统麦克风开关、应用权限和其他通话应用的占用情况。

本版用于录音和耳机返听，无法直接替代同一部手机上 YY 的麦克风。如需在 YY 通话中使用，请用 [Windows 版的虚拟声卡方案](../README.md)。首次从旧调试版升级到正式签名版时可能提示签名冲突。请先导出需要的音频并保留原始模型，再卸载旧版。卸载会清除应用内的音色副本。

## 导入 RVC 音色

从电脑复制本项目导出的 `.onnx` 到手机「下载」目录。点 **RVC → 导入音色**，在系统文件选择器中选中该文件，等到试运行通过。应用会保存一个副本。导入失败时保留之前的音色。仅导入可信、已获授权的文件。

- 电脑端转换器支持带 F0 的 RVC v1 / v2 音色，采样率为 32、40 或 48 kHz，使用说话人 0。手机端音频统一为 48 kHz。暂不支持直接打开 `.pth`、训练存档、其他结构的 ONNX 或加载 `.index`。
- 示例音色转换后约 493 MB，建议手机至少预留 1.5 GB 存储空间。运行还需要足够的内存。导入文件上限为 750 MB。
- RVC 使用 CPU 和本机音高检测，每次推理约一秒音频，每段前进 0.8 秒。监听有明显延迟。连续两段处理超时将自动停止，请改用先录音再试听的方式。

### 在 Windows 上转换自己的音色

完成 [电脑版的环境配置](../README.md)，准备好 HuBERT 和推理音色。在仓库根目录用 PowerShell 执行

```powershell
.\.venv\Scripts\python.exe -m pip install onnx==1.20.1 onnxruntime==1.23.2
.\android\export.cmd
```

选择已获授权的 `.pth`。导出器会合并 HuBERT 和生成器，完成两次 CPU 试运行，再将结果保存到 `models\mobile`。重名文件会保留。也可以用命令行直接导出示例

```powershell
.\.venv\Scripts\python.exe android\export_android.py
```

## 开发与测试

使用 JDK 17、Gradle 8.9、Android SDK 35，在仓库根目录执行

```sh
gradle -p android testDebugUnitTest assembleDebug assembleRelease
```

调试 APK 位于 `android/app/build/outputs/apk/debug/app-debug.apk`。release 目录中的 APK 需要自行签名才能安装。运行设备测试前，先安装 Python 的 `onnx`，执行 `python android/tests/make_signal.py` 生成只含拼接算子的测试文件，再连接测试模拟器并执行 `gradle -p android connectedDebugAndroidTest`。测试会向测试应用授予麦克风权限。合成信号用于验证 Android 端的推理和音频接口，无法衡量真实音色质量或手机速度。
