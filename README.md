# ASMR Studio

本地中文 ASMR 制作与日语音声本地化工作台。台本页支持 LRC/SRT、参考音色、逐句生成和 AuK 编辑。时间轴支持并行声道、音效对位、空间运动、关键帧、混音和 REAPER 工程导出。

主程序在 [vendor/indextts2-studio](vendor/indextts2-studio/)。已配置好 Python 环境和模型的 Windows 工作区可运行 `start_longform_workbench.cmd`，访问 `http://127.0.0.1:7861/longform`。新机器请先参考[工作台环境说明](vendor/indextts2-studio/README.md)配置依赖与权重。Drama 3 使用本地 GGUF 权重和配套推理程序，AuK 需要另行准备其源码、模型和 Python 依赖。本仓库提供源码快照，个人工程、录音以及推理环境均在本地单独管理。

后续设计见[本地化实施规划](docs/ASMR_Localization_Implementation_Plan_v1.md)。工作台沿用 IndexTTS2 Studio 和全能音声工作台，第三方许可见 [IndexTTS2 许可](vendor/indextts2-studio/LICENSE)、[工作台许可](vendor/indextts2-longform-workbench/LICENSE)和[致谢](vendor/indextts2-longform-workbench/CREDITS.md)。

## 中文 ASMR 干声与双耳渲染对照

以下保留早期实验记录，其中的音频、试听索引和模型路径指向本机研究工作区。

目标是让模型连续生成指定音色的耳语、呼吸和口腔动作，另用空间渲染器控制方位。第一轮采用公开权重做零样本比较。试听入口在 [按效果排列的试听索引](results/试听索引.md)，本机播放器也可以打开 [跨模型播放列表](results/compare.m3u8)。

## 模型选择

2026-11-26 听评中，三款模型用同一段强降噪真人耳语参考和种子 2028 生成“闭上眼睛，听一听窗外的雨声。”用户更喜欢 VoxCPM2 原版。后续中文耳语实验优先采用 Vox，以这条输出作为听感基准。[Vox 基准样音](audio/whisper_followup/denoised/rain/vox_2028.wav) · [三模型等响度对照](audio/whisper_followup/denoised/rain/models_2028_matched.wav)

后续针对耳语真实性做了三种随机种子的对照，分别改变提示和参考音。试听与分项结果见 [耳语提示复测](results/耳语提示复测.md)。

| 本地目录 | 实验角色 | 决定是否继续投入的观察 |
|---|---|---|
| [models/nvv](models/nvv) | 以 VoxCPM2 为基座、带显式中文非语言标签的 NVVSpeech Track 2 权重 | 咂嘴和呼吸能否独立出现，改变词间标记后动作是否随之移动。[官方基线](https://github.com/NVVSpeech-Challenge/NVVSpeech-Challenge-Track2-Baseline) |
| [models/vox](models/vox) | 同架构原版，以自然语言描述发声 | 同一参考音下对比专项训练的收益，检查原版耳语和音色。[原版模型](https://huggingface.co/openbmb/VoxCPM2) |
| [models/fish](models/fish) | Fish Audio S2-Pro，以行内指令控制发声 | 比较耳语中的吸气和短促啧声，以及自由描述的口腔动作。该权重的研究许可要求商业使用另获授权。[模型卡](https://huggingface.co/fishaudio/s2-pro) · [权重许可](https://huggingface.co/fishaudio/s2-pro/blob/main/LICENSE.md) |

每个模型目录里的 `source.json` 记录仓库、完整提交号和逐文件校验值。VoxCPM2 与 NVV 共用内容相同的 AudioVAE 文件。DeepASMR 作者公布了训练配方和样音，未发布专项权重，这里用它校准对中英文耳语的听感预期。[论文与训练方案](https://github.com/vivian556123/DeepASMR) · [样音](https://vivian556123.github.io/deepasmr-demo/)

## 第一轮实验

三个模型均使用同一份 [合成参考人声](audio/reference/synthetic.wav)。它由 VoxCPM2 原版生成，正文是“夜已经深了，窗外很安静。你可以慢慢地闭上眼睛。”这一选择便于复现，但参考来自参评模型之一，音色相似度比较会受到参考来源影响。Vox 系列使用独立参考音接口，Fish 使用参考音及转写。

1. **发声方式。** 普通、轻声、耳语使用同一句“今天过得怎么样？”。听气流与声带振动的变化，记录是否仍有清楚的字音。
2. **事件位置。** 用全句耳语作无额外事件对照，先在“今天”之前请求呼吸，再移到“今天”之后。记下实际听到的位置，以及恢复说话时的音色和节奏。
3. **动作类别。** 在同一个词间分别请求咂嘴和舌击。NVV 明确训练了咂嘴；舌击使用自然语言描述。Fish 的 `[tsk]` 是啧声提示，`[lip smack]` 是开放描述。呼吸、吸气和倒吸气也有语义差异。比较的是每个模型实现同一表演目标的能力，具体提示以旁边的 JSON 为准。
4. **无正文发声。** 单独请求一次呼吸、一段缓慢呼气、两次短舌击或一次咂嘴。记录有没有念出指令、出现多余音节、重复或提前结束。

[audio/dry](audio/dry) 存放原采样率的单声道浮点 WAV。每条使用随机种子 2026，保留独立生成结果及原始幅度。同一文件名表达同一请求，每个文件旁的 JSON 含实际提示、参数、参考音哈希、输出哈希、时长、峰值和 RMS。一次采样适合筛查失败模式；稳定性比较需要扩展随机种子和参考说话人。

## 双耳渲染

[audio/spatial](audio/spatial) 为每个模型保留一条耳语耳机演示。使用同一次生成的干声，以水平面实测 HRIR 做连续插值卷积，从左 60° 经正前方到右 60°。采用 MIT KEMAR normal pinna，测量距离 1.4 m。这个版本验证移动方向，10 cm 近耳距离单独留给含多距离测量的近场 HRTF。音频数据来源为 Gardner 与 Martin（1995）。[MIT SOFA 数据](https://sofacoustics.org/data/database/mit/)

## 从试听到训练

| 阶段 | 做法与去向 |
|---|---|
| E0 表示重建 | 录制获得训练授权的无混响近讲样本，覆盖单次唇声、舌击、渐弱呼气、耳语转吸气。保留全带宽原音、编码器输入带宽对照和编码后重建三个版本。如果动作在输入或重建环节已经消失，先比较表示链路。VoxCPM2 的 16 kHz 参考输入与 48 kHz 输出尤其需要分开听。 |
| E1 事件与位置 | 先用本目录的成对样本筛查。正式评分时打乱模型顺序，对同句的整体播放响度做匹配，记录事件类别、词间落点、多余事件和衔接自然度。纯事件单列，避免语音可懂度掩盖失败。 |
| E2/E3 小数据适配 | 从听评中混淆最多的一对动作开始。优先录制同说话人、同文本、只换动作或落点的连续表演，另录少量孤立动作。固定约 5 小时录音量，比较零样本、仅转写微调、带事件标注微调。按录音场次留出验证集。 |
| 路线决策 | 事件准确、耳语质感弱时，比较 DeepASMR/CosyVoice2 的声学解码路线。耳语自然、事件落点弱时，优先改善事件定义和成对监督。只有在同等条件下孤立动作反复优于连续生成，才投入独立非语言生成器与编排的双模型对照。 |

## 本机复现

在本项目根目录执行以下 PowerShell 命令。已配置的 `.venv` 使用 Python 3.11，通过 `.venv/Lib/site-packages/local-cuda.pth` 引入本机既有的 CUDA 库，因此整个虚拟环境依赖这台机器上的目录。实际推理组合为 RTX 4090、PyTorch/torchaudio 2.9.1+cu128、VoxCPM 2.0.3、Transformers 4.51.3。Fish 使用保存在 [vendor/fish-speech](vendor/fish-speech) 的官方 v2.0.0-beta 源码，提交为 `3578e4e7099ee85464756dab27a3af86b5a21331`。模型文件来自固定的 Hugging Face 修订，下载脚本支持断点续传和上游内容校验。

NVV 的分词配置将额外标签保存为列表，本机 Transformers 4.x 使用 `additional_special_tokens` 字段。生成脚本在 `runtime/nvv-transformers4` 下生成兼容配置，通过硬链接读取原始权重，并检查“呼吸”和“咂嘴”的 token ID 是否与发布词表一致。

```powershell
python scripts/download_models.py vox nvv fish --endpoint https://hf-mirror.com --direct
$env:HF_HUB_OFFLINE = "1"
.venv/Scripts/python scripts/generate.py vox
.venv/Scripts/python scripts/generate.py nvv
.venv/Scripts/python scripts/generate.py fish
.venv/Scripts/python scripts/listening.py
```

单独生成某一条可以运行 `.venv/Scripts/python scripts/generate.py nvv --cases 05_breath_middle`，使用 `--seed 2027` 会写入另一个种子目录。默认试听索引固定为 2026，便于保持首轮样本对应关系。

## 声学检查

[首轮声学检查](results/声学检查.md) 汇总普通、轻声、耳语的响度和基频分析，以及无正文样本的自动转写。逐条记录保存在 [results/asr.json](results/asr.json)。自动转写适合发现疑似念词，事件位置和动作自然度需要戴耳机复核。本机可用已有的 Whisper 环境重新生成这部分结果。

这次 21 条有正文的样本，Whisper 都识别出了“今天过得怎么样”。从普通人声切换到耳语提示后，NVV 的整句 RMS 下降约 7.7 dB，VoxCPM2 下降约 2.5 dB，Fish 下降约 1.5 dB。三条耳语中，Praat 仍分别在约 60%、60%、74% 的分析帧里检出基频。建议先听 NVV 的强弱变化，同时留意耳语中是否仍有明显声带振动。Fish 的独立咂嘴样本只有 0.33 秒，Whisper 却返回一整句与任务无关的文本，这是很直观的识别幻觉例子，不能据此评判口腔音质量。

```powershell
& "$env:USERPROFILE/.conda/envs/whisper/python.exe" scripts/check_speech.py vox nvv fish --checkpoint "$env:USERPROFILE/.cache/whisper/large-v3.pt"
.venv/Scripts/python scripts/acoustic_report.py
```
