# 参考文献与外部资料

本文件是 `docs/DESIGN.md` 的引用清单，共 114 条，按主题分 12 组，编号 [1]-[114]；其中前 11 组（[1]-[112]）是 DESIGN.md 里直接链接引用的，第 12 组（[113]、[114]，开源仓库）是 "延伸阅读"（研究阶段读过、DESIGN.md 正文没有链接，列在这里只为留痕，不构成对任何论断的支撑）。

## 先读这一段：这份清单是怎么来的、可信到什么程度

- **每一条都来自研究阶段的核验记录。** 标题、作者、会议/期刊与年份、链接，逐字取自
  `.trellis/tasks/11-26-genrec-sid-recall/research/` 下七份研究文件的 "External References" 列表和 "Verification log"（核验日志）。
  其中论文类、在线服务类、数据集类条目的核验日期是 **2026-11-26**：当天逐条打开了对应页面（arXiv 摘要页、USENIX 页、官方文档页、Crossref 等），对照标题、第一作者、年份、会议和描述。
  - 七份研究文件是 `papers-semantic-id-quantization.md`、`papers-multimodal-fusion-contrastive.md`、`papers-llm-sft-decoding.md`、`serving-sync-async-patterns.md`、`oss-reference-implementations.md`、`installed-library-apis.md`、`dataset-amazon23.md`。
  - 日志只在前四份和 `dataset-amazon23.md`（"verified by fetching"）里有成表的核验记录；`oss-reference-implementations.md` 和 `installed-library-apis.md` 只有 "External References"（页面当时确实抓取过，但没有独立审计表），所以第 [109]-[114] 条（开源仓库）的核验强度弱一档，已在该组说明。
- **论文与开源代码要分开看。** DESIGN.md 里凡是 "训练脚本超参数、输入端 BatchNorm 默认配置、前缀哈希约束、`do_sample` 的坑" 这类说法，出处是仓库的代码与 README（[109]-[112]），不是论文正文；这些仓库的核验弱于论文。
- **论文表格里的数字只作量级参考。** DESIGN.md 转引了少数表格数字（Faithful Evaluation 的 20.42% / 1.24% / 8.21%–18.80%，OneRec 技术报告的 25.18% / 0.9963 / 0.9958 等）。它们取自研究记录的转录，而研究记录写明这些数字经页面摘要工具转述、尚未回 PDF 逐表核对（30.52% 与 103.36% 出自摘要）。TIGER 的非法 ID 百分比因论文正文与图注不一致，DESIGN.md 已不再引用具体数值。
- **会议/期刊只写页面上看得到的。** 页面没有显示会议的，一律写 "arXiv 预印本"，不凭记忆补会议名（例如 LoRA、VQ-VAE、SoundStream 都按预印本写）。
- **作者只写核验过的。** 只核验了第一作者的，写 "第一作者 等"；作者列表在研究文件里完整记录的，才写全。
- **有几条的核验强度更弱，已在条目里标明**：Crossref 只核验了书目元数据（Kuhn 1955、Jegou 2011、MMGCN）；Williams & Zipser 1989 只核验了书目记录，没读全文。
- **一个提醒**：研究阶段读论文正文时，部分页面经过小模型做文本摘要，所以正文里的具体数字（碰撞率、表格数值）不应只靠这份清单，需要回到 PDF 核对；本清单只保证 "这篇论文存在、标题作者年份会议正确、摘要层面的描述属实"。
- **本项目自己的设计不在这里找出处。** 可靠性（邻居一致性）估计、均值门控约束、"中心化 + RMS 缩放"、"Sinkhorn + 二值消歧 token" 的组合、"SID 预热 + 全参数 SFT" 的具体配方，研究记录明确写了没有找到直接来源，正文里按 "本项目自己的选择" 处理，并用本项目的消融/实测数字来支持，不借用文献背书。

---

## 一、数据集（3 条）

[1] **Bridging Language and Items for Retrieval and Recommendation**（arXiv 页面现题为 *Bridging Language and Items for Retrieval and Recommendation: Benchmarking LLMs as Semantic Encoders*）
Yupeng Hou 等（v2 页面作者：Yupeng Hou, Jiacheng Li, Xiangjun Fu, Zhankui He, An Yan, Xiusi Chen, Julian McAuley）。arXiv 2024（v1 2024-03-06；v2 页面备注 "ACL 2026"）。
链接：https://arxiv.org/abs/2403.03952
本项目借鉴了什么：Amazon Reviews 2023 数据集的出处（商品元数据、5-core 与留一法基准文件）。数据集主页引用的是旧的较短标题，所以正文同时给 arXiv 编号。用在 §1.5。

[2] **Amazon Reviews 2023 数据集主页**
McAuley Lab, UC San Diego，2024。
链接：https://amazon-reviews-2023.github.io/
本项目借鉴了什么：数据集规模、图片字段、0-core 与 5-core 文件说明。主页上没有找到任何许可条款（页脚只有版权声明），所以文档按 "仅限研究用途、不再分发数据与图片" 处理。用在 §1.5、§2.1。

[3] **Common Data Processing：5-core、last-out 与 timestamp 切分**（Amazon Reviews 2023 网站数据处理页）
McAuley Lab, UC San Diego。
链接：https://amazon-reviews-2023.github.io/data_processing/5core.html
本项目借鉴了什么：留一法定义（前 N-2 条训练、第 N-1 条验证、第 N 条测试）。该页没有写同时间戳的处理方式，本项目的 "同时间戳规则" 是自己补的并用实测验证。用在 §2.1。

## 二、多模态编码与对比学习（8 条）

[4] **SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features**
Michael Tschannen 等（共 14 位作者）。arXiv 预印本，2025（2025-02-20 提交）。
链接：https://arxiv.org/abs/2502.14786
本项目借鉴了什么：用它的冻结文本塔与图像塔抽取 256 维融合之前的两路原始向量；论文在 SigLIP 基础上加入描述生成预训练、自蒸馏、掩码预测。用在 §2.2、§2.3。

[5] **Sigmoid Loss for Language Image Pre-Training**（SigLIP）
Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer。ICCV 2023（页面备注 Oral）。
链接：https://arxiv.org/abs/2303.15343
本项目借鉴了什么：逐对 sigmoid 图文对比损失（不需要整批 softmax 归一化），是理解 "SigLIP 系列向量为什么图文对得上" 的背景；本项目自己的图文对齐监督是另一套损失。用在 §2.2、§2.3。

[6] **Learning Transferable Visual Models From Natural Language Supervision**（CLIP）
Alec Radford 等。arXiv 预印本，2021（页面未确认会议）。
链接：https://arxiv.org/abs/2103.00020
本项目借鉴了什么：图文对比预训练得到共享向量空间这一思路，作为 "为什么图文向量可以直接放在同一空间做融合" 的背景。用在 §2.2、§2.3。

[7] **Representation Learning with Contrastive Predictive Coding**（CPC / InfoNCE）
Aaron van den Oord 等。arXiv 预印本，2018。
链接：https://arxiv.org/abs/1807.03748
本项目借鉴了什么：InfoNCE 形式的对比目标与负采样，本项目 "行为对比学习" 的损失就是这一族。用在 §2.3。

[8] **A Simple Framework for Contrastive Learning of Visual Representations**（SimCLR）
Ting Chen 等。ICML 2020。
链接：https://arxiv.org/abs/2002.05709
本项目借鉴了什么：对比损失前加非线性投影头、批内负样本越多越有利这两条经验。用在 §2.3。

[9] **Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations**
Xinyang Yi 等（Google）。RecSys 2019（Google Research 页面；无 arXiv 编号）。
链接：https://research.google/pubs/pub48840/
本项目借鉴了什么：批内负样本的采样偏差需要按商品频率校正；本项目用行为图里的加权度近似频率，并在 logit 里减去 `log q`（后一步的具体写法依据采样 softmax 文献的通行做法，不是这篇页面核验过的内容；核验只确认了摘要里 "流式估计商品频率来校正批内采样偏差" 这一层）。用在 §2.3。

[10] **Item2Vec: Neural Item Embedding for Collaborative Filtering**
Oren Barkan, Noam Koenigstein。arXiv 预印本，2016（页面未显示会议）。
链接：https://arxiv.org/abs/1603.04259
本项目借鉴了什么：同一序列里共现的商品应有相近向量，对应行为图正样本的思想。用在 §2.3。

[11] **SigLIP2 — Transformers 文档（v5.24.1）**
Hugging Face 文档，2026-11-26 访问。
链接：https://huggingface.co/docs/transformers/model_doc/siglip2
本项目借鉴了什么：预处理细节——文本要小写、`padding="max_length"` 且 `max_length=64`（模型就是这样训练的）。这些细节来自库文档，不来自论文。用在 §2.2。

## 三、多模态融合与可靠性（22 条）

[12] **Gated Multimodal Units for Information Fusion**（GMU）
John Arevalo 等。arXiv 预印本，2017（工作坊版本，页面未显示会议）。
链接：https://arxiv.org/abs/1702.01992
本项目借鉴了什么：用乘性门控决定每个模态的影响，是 "门控融合" 这一形式的直接前人；本项目的差别是逐维残差形式并加了可靠性约束。用在 §2.3。

[13] **Highway Networks**
Rupesh Kumar Srivastava, Klaus Greff, Jürgen Schmidhuber。arXiv 2015（页面备注：ICML 2015 Deep Learning 工作坊；完整版为 arXiv 1507.06228）。
链接：https://arxiv.org/abs/1505.00387
本项目借鉴了什么：学出来的门控控制 "保留原值还是变换" 的写法，是残差式门控 `z = h_text + g·(h_image − h_text)` 的思想基础。用在 §2.3。

[14] **Squeeze-and-Excitation Networks**
Jie Hu 等。CVPR 2018 / TPAMI 期刊版（页面备注）。
链接：https://arxiv.org/abs/1709.01507
本项目借鉴了什么：按通道做 sigmoid 重加权，是 "逐维门控" 的先例。用在 §2.3。

[15] **Tensor Fusion Network for Multimodal Sentiment Analysis**
Amir Zadeh 等。EMNLP 2017。
链接：https://arxiv.org/abs/1707.07250
本项目借鉴了什么：外积融合，作为 "表达力更强但维度爆炸" 的替代方案放进 trade-off 对比。用在 §2.3。

[16] **Efficient Low-rank Multimodal Fusion with Modality-Specific Factors**（LMF）
Zhun Liu 等。ACL 2018。
链接：https://arxiv.org/abs/1806.00064
本项目借鉴了什么：低秩张量融合，避开张量融合的维度和计算量爆炸；作为替代方案对照。用在 §2.3。

[17] **What Makes Training Multi-Modal Classification Networks Hard?**（Gradient Blending）
Weiyao Wang 等。CVPR 2020。
链接：https://arxiv.org/abs/1905.12681
本项目借鉴了什么：多模态网络容易过拟合、各模态过拟合速度不同的诊断；本项目出于类似担心保留了单模态监督项（具体做法是本项目自己的）。用在 §2.3。

[18] **Balanced Multimodal Learning via On-the-fly Gradient Modulation**（OGM-GE）
Xiaokang Peng 等。CVPR 2022（Oral）。
链接：https://arxiv.org/abs/2203.15332
本项目借鉴了什么：按各模态贡献调节梯度，是 "改梯度而不是改结构" 的替代方案。用在 §2.3。

[19] **Trusted Multi-View Classification**（TMC）
Zongbo Han 等。ICLR 2021。
链接：https://arxiv.org/abs/2102.02051
本项目借鉴了什么：用 Dirichlet 证据 + Dempster-Shafer 逐样本估计视角可靠性，是 "可靠性" 这个概念的来源之一。本项目的可靠性是用训练期行为图的邻居一致性估计的，与它不同。用在 §2.3。

[20] **Provable Dynamic Fusion for Low-Quality Multimodal Data**（QMF）
Qingyang Zhang 等。ICML 2023。
链接：https://arxiv.org/abs/2306.02050
本项目借鉴了什么：基于不确定性的动态融合（质量感知融合），同属 "可靠性" 概念的来源。用在 §2.3。

[21] **Modality Reliability Guided Multimodal Recommendation**（MARGO）
Xue Dong 等。arXiv 预印本，2025（2025-04-23，页面未显示同行评审会议）。
链接：https://arxiv.org/abs/2504.16524
本项目借鉴了什么：用 BPR 派生的可靠性信号去监督模态权重，是和本项目 "可靠性步骤" 最接近的已验证前人；差别在于本项目用邻居一致性而不是 BPR 分数。用在 §2.3。

[22] **Modality-Balanced Learning for Multimedia Recommendation**
Jinghao Zhang 等。ACM Multimedia 2024（Oral）。
链接：https://arxiv.org/abs/2408.06360
本项目借鉴了什么：用反事实方法估计每个模态的作用并给单模态教师蒸馏重新加权，对照 "模态均衡" 的另一条路径。用在 §2.3。

[23] **VBPR: Visual Bayesian Personalized Ranking from Implicit Feedback**
Ruining He 等。AAAI 2016（页面备注）。
链接：https://arxiv.org/abs/1510.01784
本项目借鉴了什么：预训练 CNN 视觉特征加一个学出来的投影接入 BPR-MF，是 "视觉特征进推荐" 的早期做法。用在 §2.3。

[24] **MMGCN: Multi-modal Graph Convolution Network for Personalized Recommendation of Micro-video**
Yinwei Wei, Xiang Wang, Liqiang Nie, Xiangnan He, Richang Hong, Tat-Seng Chua。ACM Multimedia 2019（Proc. 27th ACM Int. Conf. on Multimedia，DOI 10.1145/3343031.3351034）。
链接：https://api.crossref.org/works/10.1145/3343031.3351034 （Crossref 记录；只核验了书目元数据，无 arXiv 编号）
本项目借鉴了什么：每个模态一张用户-商品图做消息传递，作为 "图方法" 路线的代表对照（本项目只在训练期用行为图估计可靠性）。用在 §2.3。

[25] **Mining Latent Structures for Multimedia Recommendation**（LATTICE）
Jinghao Zhang 等。ACM Multimedia 2021。
链接：https://arxiv.org/abs/2104.09036
本项目借鉴了什么：为每个模态学一张商品-商品图再合并，对照本项目 "用行为图只在训练期估计可靠性、推理时不依赖图" 的取舍。用在 §2.3。

[26] **A Tale of Two Graphs: Freezing and Denoising Graph Structures for Multimodal Recommendation**（FREEDOM）
Xin Zhou 等。ACM Multimedia 2023。
链接：https://arxiv.org/abs/2211.06924
本项目借鉴了什么：冻结商品-商品图并对用户-商品图按度做去噪，同属图方法路线对照。用在 §2.3。

[27] **Bootstrap Latent Representations for Multi-modal Recommendation**（BM3）
Xin Zhou 等。WWW 2023。
链接：https://arxiv.org/abs/2207.05969
本项目借鉴了什么：用 dropout 生成对比视角、不依赖负采样来对齐模态，作为 "无负采样的对比学习" 替代方案。用在 §2.3。

[28] **QARM: Quantitative Alignment Multi-Modal Recommendation at Kuaishou**
Xinchen Luo 等。arXiv 预印本，2024（2024-11-18，页面备注 "work in progress"）。
链接：https://arxiv.org/abs/2411.11739
本项目借鉴了什么：论证 "冻结的多模态向量必须先和用户-商品行为对齐，再去量化"，支撑本项目在量化前加入行为对比学习这一步。没有公开代码。用在 §2.3。

[29] **Beyond Unimodal Boundaries: Generative Recommendation with Multimodal Semantics**
Jing Zhu 等。arXiv 预印本，2025（2025-03-30，页面未显示会议）。
链接：https://arxiv.org/abs/2503.23333
本项目借鉴了什么：晚融合加对比模态对齐；论文指出模型对使用哪些模态很敏感，作为 "图文融合方式确实影响结果" 的动机，不作为数值证据。用在 §2.3。

[30] **Progressive Semantic Residual Quantization for Multimodal-Joint Interest Modeling in Music Recommendation**
Shijia Wang 等。arXiv 预印本，2025（2025-08-28）。
链接：https://arxiv.org/abs/2508.20359
本项目借鉴了什么：指出常见融合方式要么丢模态特有细节、要么丢跨模态相关，作为 "简单融合收益有限" 的动机性说明。用在 §2.3。

[31] **When Text-as-Vision Meets Semantic IDs in Generative Recommendation: An Empirical Study**
Shutong Qiao 等。arXiv 预印本，2026（2026-01-21）。
链接：https://arxiv.org/abs/2601.14697
本项目借鉴了什么：文本向量和图像向量的几何结构不匹配，会让融合变差、变不稳，作为 "为什么直接平均不够" 的动机；只作动机，不作数值证据。用在 §2.3。

[32] **FusID: Modality-Fused Semantic IDs for Generative Music Recommendation**
Haven Kim, Yupeng Hou, Julian McAuley。arXiv 预印本，2026（2026-01-13）。
链接：https://arxiv.org/abs/2601.08764
本项目借鉴了什么：先融合、再把共现商品拉近、再乘积量化并做到零 ID 冲突，是 "先融合再量化" 路线的相近做法。用在 §2.3。

[33] **Taming the Long Tail: Denoising Collaborative Information for Robust Semantic ID Generation**（ADC-SID）
Yi Xu 等。arXiv 预印本，2025（2025-10-29；v3 2026-03-11）。
链接：https://arxiv.org/abs/2510.25622
本项目借鉴了什么：调节行为-内容对齐强度，并给行为 SID 加权，是 "行为信号别压过内容信号" 的近似思路。用在 §2.3。

## 四、向量归一化（1 条）

正文没有引用任何直接证明 "中心化 + RMS 缩放" 的文献，研究记录也明确写了找不到来源：这是本项目自己的工程选择，用本项目的码本使用率数据来验证，下面这一条只是间接支持。

[34] **Vector-quantized Image Modeling with Improved VQGAN**（ViT-VQGAN）
Jiahui Yu 等。ICLR 2022。
链接：https://arxiv.org/abs/2110.04627
本项目借鉴了什么（间接）：对编码器输出和码本做 L2 归一化后，码本使用率在其消融中从 2% 升到 96%，说明量化前控制向量尺度会决定码本是否健康。用在 §2.4（归一化一节，同时作为 trade-off 中 L2 归一化方案的出处）。

## 五、量化与 Semantic ID（15 条）

[35] **Autoregressive Image Generation using Residual Quantization**（RQ-VAE / RQ-Transformer）
Doyup Lee 等。CVPR 2022。
链接：https://arxiv.org/abs/2203.01941
本项目借鉴了什么：残差量化的递推形式、把各层承诺损失加起来，是本项目三层 RQ-VAE 的结构来源。注意该论文各层共享一本码本，TIGER / LC-Rec 和本项目是每层一本，这一点本项目没有照搬。用在 §2.4。

[36] **SoundStream: An End-to-End Neural Audio Codec**
Neil Zeghidour 等。arXiv 预印本，2021（页面未列会议）。
链接：https://arxiv.org/abs/2107.03312
本项目借鉴了什么：残差向量量化器、第一个 batch 做 k-means 初始化、EMA 更新、死码替换。用在 §2.4。

[37] **Neural Discrete Representation Learning**（VQ-VAE）
Aaron van den Oord 等。arXiv 预印本，2017（页面未列会议）。
链接：https://arxiv.org/abs/1711.00937
本项目借鉴了什么：最近码本匹配、straight-through 估计、码本损失 + 承诺损失（β = 0.25）。用在 §2.4。

[38] **Jukebox: A Generative Model for Music**
Prafulla Dhariwal 等。arXiv 预印本，2020（页面未列会议）。
链接：https://arxiv.org/abs/2005.00341
本项目借鉴了什么："码本坍塌" 的定义和随机重启死码的做法；本项目的码本使用率诊断沿用这一概念。用在 §2.4。

[39] **Finite Scalar Quantization: VQ-VAE Made Simple**（FSQ）
Fabian Mentzer 等。arXiv 预印本，2023（页面未列会议）。
链接：https://arxiv.org/abs/2309.15505
本项目借鉴了什么：不要码本的标量量化，是向量量化的主要替代方案；论文称码本几乎被用满。用在 §2.4（替代方案对比）。

[40] **Product Quantization for Nearest Neighbor Search**（PQ）
H. Jegou, M. Douze, C. Schmid。IEEE TPAMI 33(1), 117-128, 2011（DOI 10.1109/TPAMI.2010.57）。
链接：https://api.crossref.org/works/10.1109/TPAMI.2010.57 （Crossref 记录；只核验了书目元数据，机制描述属通用知识，未回到论文原文确认）
本项目借鉴了什么：把空间拆成并行子空间分别量化，作为残差量化的替代方案。用在 §2.4（替代方案对比）。

[41] **Breaking the Hourglass Phenomenon of Residual Quantization: Enhancing the Upper Bound of Generative Retrieval**
Zhirui Kuai 等。arXiv 预印本，2024（页面未列会议）。
链接：https://arxiv.org/abs/2407.21488
本项目借鉴了什么：残差量化的中间层 token 容易过度集中（用熵、基尼系数、标准差衡量），并指出残差幅度不均匀会让某层围绕离群点聚集；本项目的 "码本使用率/熵" 诊断检查的就是这个现象。用在 §2.4、§2.5。

[42] **Learnable Item Tokenization for Generative Recommendation**（LETTER）
Wenjie Wang 等。CIKM 2024。
链接：https://arxiv.org/abs/2405.07314
本项目借鉴了什么：给 RQ-VAE 加协同对齐损失（用 SASRec 向量做 InfoNCE）和多样性损失，是 "量化时就融入行为信号" 的先例；其多样性损失针对的是 "码分配有偏"（作为本项目码使用诊断的动机，不是本项目的方法）。用在 §2.4、§2.5。

[43] **Multimodal Quantitative Language for Generative Recommendation**（MQL4GRec）
Jianyang Zhai 等。ICLR 2025（poster，据 iclr.cc 页面；arXiv 页面显示 2025-02-20 提交，编号前缀与日期未能对上，原样记录）。
链接：https://arxiv.org/abs/2504.05314
本项目借鉴了什么：文本、图像各自一套 RQ-VAE 的 "双 token 流" 方案，作为本项目 "融合后单一 SID" 的主要对照；以及基于距离的贪心冲突重分配，作为 Sinkhorn 的替代。用在 §2.3、§2.4。

[44] **MMQ: Multimodal Mixture-of-Quantization Tokenization for Semantic ID Generation and User Behavioral Adaptation**
Yi Xu 等。WSDM 2026（据 arXiv 页面 journal-ref）。
链接：https://arxiv.org/abs/2508.15281
本项目借鉴了什么：量化前用共享专家和模态专家加门控融合文本与图像，并有正交正则；用余弦距离查码。与本项目 "逐维门控" 最接近的量化侧前人之一。用在 §2.3、§2.4。

[45] **Multi-Aspect Cross-modal Quantization for Generative Recommendation**（MACRec）
Fuwei Zhang 等。AAAI 2026（oral，据 arXiv 页面）。
链接：https://arxiv.org/abs/2511.15122
本项目借鉴了什么：在残差量化内部做跨模态对比学习可以降低冲突率。用在 §2.3、§2.4。

[46] **Stop Treating Collisions Equally: Qualification-Aware Semantic ID Learning for Recommendation at Industrial Scale**（QuaSID）
Zheng Hu 等。arXiv 预印本，2026（页面未列会议）。
链接：https://arxiv.org/abs/2603.00632
本项目借鉴了什么：训练期的冲突补救（汉明距离引导的间隔排斥 + 冲突感知掩码），对照本项目 "训练后再处理冲突" 的取舍。用在 §2.4。

[47] **Faithful Evaluation of Semantic-ID Tokenizers for Generative Recommendation**
Qian Zhang 等。CIKM 2026（据 arXiv 页面）。
链接：https://arxiv.org/abs/2605.25330
本项目借鉴了什么：不同数据集上的 SID 冲突率（最高 30.52%）以及对 Hit@10 的虚高（103.36%）；评估要按商品层面校正冲突；提出对同前缀组做匈牙利匹配的零冲突重分配。这些数字来自摘要，且它用的是 2018 版 Amazon 数据，不是本项目的 2023 版，所以本项目的冲突数全部用自己的实测。用在 §2.4。

[48] **Learning Variable-Length Tokenization for Generative Recommendation**（VarLenRec）
Minhao Wang 等。arXiv 预印本，2026（页面未列会议）。
链接：https://arxiv.org/abs/2605.17779
本项目借鉴了什么：可变长 ID 作为 "固定四个 token" 的替代方案。只核验到摘要层面。用在 §2.4（替代方案对比）。

[49] **VaLiDRec: Variable-Length LLM-Aligned Semantic IDs for Generative Recommendation**
Shutong Qiao。arXiv 预印本，2026（页面未列会议）。
链接：https://arxiv.org/abs/2607.25209
本项目借鉴了什么：冲突感知的 ID 精修加可变长 ID，同样作为替代方案。只核验到摘要层面。用在 §2.4（替代方案对比）。

## 六、最优传输与冲突处理（4 条）

[50] **Sinkhorn Distances: Lightspeed Computation of Optimal Transportation Distances**
Marco Cuturi。NeurIPS 2013（NIPS 26, pp. 2292-2300）。
链接：https://arxiv.org/abs/1306.0895
本项目借鉴了什么：熵正则最优传输和 Sinkhorn-Knopp 缩放形式 `diag(u)·exp(−M/ε)·diag(v)`，本项目的冲突处理用的就是这一算法（配合自己的 "占用感知" 和成本矩阵压缩）。用在 §2.4。

[51] **Unsupervised Learning of Visual Features by Contrasting Cluster Assignments**（SwAV）
Mathilde Caron, Ishan Misra, Julien Mairal, Priya Goyal, Piotr Bojanowski, Armand Joulin。NeurIPS 2020。
链接：https://arxiv.org/abs/2006.09882
本项目借鉴了什么：用 Sinkhorn-Knopp 把一批样本等量分配到原型上（论文用 ε = 0.05、3 次迭代），LC-Rec 的均匀语义映射引用了它。注意其摘要本身没提 Sinkhorn，这一联系来自 LC-Rec 自己的引用列表。用在 §2.4。

[52] **Self-labelling via simultaneous clustering and representation learning**
Yuki Markus Asano 等。ICLR 2020。
链接：https://arxiv.org/abs/1911.05371
本项目借鉴了什么：把带等分约束的标签分配写成最优传输并用 Sinkhorn-Knopp 求解，说明 "让每个码被均匀使用" 可以表述成传输问题。用在 §2.4。

[53] **The Hungarian method for the assignment problem**
H. W. Kuhn。Naval Research Logistics Quarterly 2(1-2), 83-97, 1955（DOI 10.1002/nav.3800020109）。
链接：https://api.crossref.org/works/10.1002/nav.3800020109 （Crossref 记录；只核验了书目元数据）
本项目借鉴了什么：精确指派算法，作为 Sinkhorn 的替代方案；本项目的测试把它当精确最优分配的真值。用在 §2.4（替代方案对比）。

## 七、生成式检索/推荐与约束解码（10 条）

[54] **Recommender Systems with Generative Retrieval**（TIGER）
Shashank Rajput 等（共 13 位作者）。NeurIPS 2023（arXiv 页面 "to appear"）。
链接：https://arxiv.org/abs/2305.05065
本项目借鉴了什么：生成式检索的整体框架：RQ-VAE 产出三层 256 码的 Semantic ID（k-means 初始化），再追加第四个 token 解决冲突，用自回归生成预测下一个商品，并讨论非法 ID。本项目的 "消歧 token" 与它的第四 token 同一思路，但取值只有 0/1 两种。用在 §2.4、§2.5、§2.6。

[55] **Adapting Large Language Models by Integrating Collaborative Semantics for Recommendation**（LC-Rec）
Bowen Zheng, Yupeng Hou, Hongyu Lu, Yu Chen, Wayne Xin Zhao, Ming Chen, Ji-Rong Wen。ICDE 2024。
链接：https://arxiv.org/abs/2311.09049
本项目借鉴了什么：把索引 token 追加进 LLM 词表；在最后一层用 Sinkhorn-Knopp 做均匀语义映射处理冲突；只对回答 token 算损失；束搜索里让非法索引的概率为 0；AdamW + 余弦 + 预热。它的细节来自 ar5iv 渲染版（4 层、LLaMA-7B），不是 Qwen。用在 §2.4、§2.5、§2.6、§2.8。

[56] **MiniOneRec: An Open-Source Framework for Scaling Generative Recommendation**
Xiaoyu Kong 等。arXiv 预印本，2025（2025-10-28，技术报告，无会议）。
链接：https://arxiv.org/abs/2510.24431
本项目借鉴了什么：最接近本项目的开放配方：Qwen + 三层 RQ-VAE 的 SID、Amazon Industrial_and_Scientific 数据、SID token 加进词表、约束束搜索（不做长度归一化）。注意研究记录发现它附录里的数据表疑似有排版错误（如 "3,6259"），所以本项目不引用它的数据规模；DESIGN.md 里 "约 3.7k 商品" 只取自研究记录对其评测协议的转述，仅作量级参考。用在 §1.5、§2.4、§2.5、§2.6、§2.8。

[57] **Generative Recommendation with Semantic IDs: A Practitioner's Handbook**（GRID）
Clark Mingxuan Ju 等。arXiv 预印本，2025（页面未列会议）。
链接：https://arxiv.org/abs/2507.22224
本项目借鉴了什么：对 RK-Means / R-VQ / RQ-VAE 的受控对比（三层 × 256 最好）、去重位 vs 随机选的消融、约束与非约束束搜索的消融，当作检查清单而非代码来源。只核验到摘要层面。用在 §2.4、§2.6。

[58] **Transformer Memory as a Differentiable Search Index**（DSI）
Yi Tay 等。NeurIPS 2022。
链接：https://arxiv.org/abs/2202.06991
本项目借鉴了什么：让 Transformer 直接生成文档标识符的生成式检索，并研究标识符怎么设计（原子 vs 层次 k-means 结构化）。作为标识符设计这一维度的背景和替代方案对照。用在 §2.4、§2.5、§2.6。

[59] **Autoregressive Entity Retrieval**（GENRE）
Nicola De Cao 等。ICLR 2021（spotlight）。
链接：https://arxiv.org/abs/2010.00904
本项目借鉴了什么：用前缀树约束束搜索，只生成合法标识符，推理代价与语料大小无关（论文第 3.1 节）。本项目的合法 SID 前缀树约束解码来自这一做法。用在 §2.6。

[60] **Constrained Auto-Regressive Decoding Constrains Generative Retrieval**
Shiguang Wu 等。SIGIR 2025。
链接：https://arxiv.org/abs/2504.09935
本项目借鉴了什么：给出语料约束束搜索的理论局限（误差下界；基于边缘概率的束搜索可能次优），所以文档不把约束束搜索说成 "没有偏差"。用在 §2.5、§2.6。

[61] **TokenRec: Learning to Tokenize ID for LLM-based Generative Recommendation**
Haohao Qu 等。IEEE TKDE（据 arXiv 页面备注）。
链接：https://arxiv.org/abs/2406.10450
本项目借鉴了什么：一种避开自回归束搜索的检索式方法，作为解码方式的替代方案（更快或更多样，但没有精确的 top-K 保证）。用在 §2.6（替代方案对比）。

[62] **A Bi-Step Grounding Paradigm for Large Language Models in Recommendation Systems**（BIGRec）
Keqin Bao 等。arXiv 预印本，2023（页面未列会议；"BIGRec:" 前缀不是页面标题的一部分）。
链接：https://arxiv.org/abs/2308.08434
本项目借鉴了什么：先让 LLM 生成商品文字、再落地到真实商品的两步法，作为 "不加新 token" 的替代方案；并指出 LLM 只在有限程度上捕获流行度/协同统计。用在 §2.5。

[63] **Hugging Face Transformers 文档：文本生成（`GenerationMixin.generate`，v5.24.1）**
Hugging Face 文档，2026-11-26 访问。
链接：https://huggingface.co/docs/transformers/main_classes/text_generation
本项目借鉴了什么：`prefix_allowed_tokens_fn(batch_id, input_ids) -> list[int]` 可以约束束搜索，文档里引用了 GENRE；本项目的解码器自己实现了前缀树掩码，这页只用于说明参考实现的接口。用在 §2.6。

## 八、LLM 微调与新 token（21 条）

[64] **Qwen2.5 Technical Report**
An Yang 等（Qwen 团队）。arXiv 预印本，2024（v1 2024-12，v2 2025-01，页面无会议）。
链接：https://arxiv.org/abs/2412.15115
本项目借鉴了什么：Qwen2.5 模型族的出处；1.5B 的配置（28 层、12/2 头、共享词向量）。表格里的具体数值未再逐项核验，本项目用的数字全部读自模型自带的 `config.json`。用在 §2.5、§2.8。

[65] **OneRec-Think: In-Text Reasoning for Generative Recommendation**
Zhanyu Liu 等。arXiv 预印本，2025（2025-10，页面无会议）。
链接：https://arxiv.org/abs/2510.11639
本项目借鉴了什么：Token Warm-up 阶段（冻结骨干，只训新 SID token 的词向量，学习率 5e-4），然后全参数训练（3e-4）；1,024 个 SID token 加两个边界 token。这是 "SID 预热 + 全参数 SFT" 最接近的已验证做法。用在 §2.5、§2.8。

[66] **Grounded Token Initialization for New Vocabulary in LMs for Generative Recommendation**（GTI）
Daiwei Chen 等。arXiv 预印本，2026（2026-04，v2 2026-08，页面无会议）。
链接：https://arxiv.org/abs/2604.02324
本项目借鉴了什么：均值初始化会让新 SID token 塌缩到一个退化子空间；提出先冻结骨干只训新词向量（对共享矩阵做梯度掩码）、再做 SFT 的落地阶段。研究记录没有核对它报告的提升幅度，且该文对微调方式有前后不一致的描述，所以只引用 "冻结骨干的对齐阶段" 和 "塌缩诊断" 这两点。是 2026 年的新预印本，未经独立复现。用在 §2.5、§2.8。

[67] **Preserving Item Semantics for Free: Rethinking Token Initialization in LLM-Based Generative Recommendation**
Donald Loveland 等。arXiv 预印本，2026（2026-08，页面无会议）。
链接：https://arxiv.org/abs/2608.07816
本项目借鉴了什么：随机初始化的 SID 词向量会围绕流行度组织（用谱/R² 诊断），冻结骨干的继续预训练能部分修复。是新预印本，未经独立复现。用在 §2.5。

[68] **SPRec: Self-Play to Debias LLM-based Recommendation**
Chongming Gao 等。WWW 2025。
链接：https://arxiv.org/abs/2412.09243
本项目借鉴了什么：SFT 之后仍有轻微流行度偏置，DPO 会使流行度偏置大幅加重；作为本项目流行度 / 集中度诊断的动机，不直接证明 "预测集中于少数码"。用在 §2.5。

[69] **Initializing New Word Embeddings for Pretrained Language Models**
John Hewitt。博客笔记，2021-12-06（无会议）。
链接：https://www.cs.columbia.edu/~johnhew/vocab-expansion.html
本项目借鉴了什么：新 token 词向量用已有词向量的均值初始化，并给出 KL 上界 log(1 + 1/n)，另有按协方差采样的变体。这是 Transformers 的 `mean_resizing` 的出处。核验用的是哥伦比亚大学的这份副本；斯坦福的原始地址当时连接被拒（见 "未能核验" 一节）。用在 §2.5。

[70] **Hugging Face Transformers 文档：`PreTrainedModel.resize_token_embeddings`**
Hugging Face 文档，2026-11-26 访问。
链接：https://huggingface.co/docs/transformers/main/en/main_classes/model
本项目借鉴了什么：`mean_resizing=True` 默认从以旧词向量均值和协方差为参数的多元正态里采新行，并引用 Hewitt；本项目据此在代码里显式覆盖全部 770 个 SID 行的初始化（因为该函数只初始化词表之外新增的行）。用在 §2.5。

[71] **Hugging Face PEFT 文档：`LoraConfig` 参考**
Hugging Face 文档，2026-11-26 访问。
链接：https://huggingface.co/docs/peft/main/en/package_reference/lora
本项目借鉴了什么：`trainable_token_indices` 与 `modules_to_save`，说明 LoRA 基线如何同时只训选定 token 行。用在 §2.5。

[72] **Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution**（LP-FT）
Ananya Kumar 等。ICLR 2022（Oral）。
链接：https://arxiv.org/abs/2202.10054
本项目借鉴了什么：先单独训练新加的头、再整体微调（先线性探测再全参微调）；论文在 10 个数据集上约 +1%（分布内）和 +10%（分布外）。是 "先预热新参数再全量" 的理论依据。用在 §2.5。

[73] **Visual Instruction Tuning**（LLaVA）
Haotian Liu 等。NeurIPS 2023（Oral）。
链接：https://arxiv.org/abs/2304.08485
本项目借鉴了什么：两阶段训练：第一阶段冻结视觉编码器和 LLM 只训投影，第二阶段端到端训练（第 4.2 节），与 "先预热、再全参数" 同构。用在 §2.5。

[74] **Universal Language Model Fine-tuning for Text Classification**（ULMFiT）
Jeremy Howard 等。ACL 2018。
链接：https://arxiv.org/abs/1801.06146
本项目借鉴了什么：逐步解冻和差异化学习率，是分阶段微调的概念祖先。用在 §2.5。

[75] **LoRA: Low-Rank Adaptation of Large Language Models**
Edward J. Hu 等。arXiv 预印本，2021（抓取的页面未显示会议，常见的 ICLR 2022 标注未在页面上确认）。
链接：https://arxiv.org/abs/2106.09685
本项目借鉴了什么：低秩适配器的定义，推理没有额外延迟；本项目把 LoRA 作为本地小显存可行的基线。用在 §2.8。

[76] **LoRA Learns Less and Forgets Less**
Dan Biderman 等。TMLR 2024。
链接：https://arxiv.org/abs/2405.09673
本项目借鉴了什么：在标准低秩设置下 LoRA 比全参数微调学得少，全参数微调学到的扰动秩高 10-100 倍；LoRA 遗忘更少。用来解释 "为什么大幅度领域迁移时选全参数"。注意没有论文直接测过 "LoRA 在需要学很多新 token 时吃力"，这一点要靠本项目自己的基线来确认。用在 §2.5、§2.8。

[77] **TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation**
Keqin Bao 等。RecSys 2023。
链接：https://arxiv.org/abs/2305.00447
本项目借鉴了什么：LoRA 式指令微调的 LLM 推荐基线，作为本项目的 "LoRA 基线" 参照。用在 §2.8。

[78] **Decoupled Weight Decay Regularization**（AdamW）
Ilya Loshchilov, Frank Hutter。ICLR 2019。
链接：https://arxiv.org/abs/1711.05101
本项目借鉴了什么：优化器。用在 §2.5。

[79] **SGDR: Stochastic Gradient Descent with Warm Restarts**
Ilya Loshchilov, Frank Hutter。ICLR 2017。
链接：https://arxiv.org/abs/1608.03983
本项目借鉴了什么：余弦退火学习率（本项目只用一个余弦周期，不做重启）。用在 §2.5。

[80] **Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour**
Priya Goyal 等。arXiv 预印本，2017（技术报告）。
链接：https://arxiv.org/abs/1706.02677
本项目借鉴了什么：学习率逐步预热。用在 §2.5。

[81] **Instruction Tuning With Loss Over Instructions**
Zhengyan Shi 等。NeurIPS 2024。
链接：https://arxiv.org/abs/2405.14394
本项目借鉴了什么：对提示部分也算损失是一种消融，在提示长、数据少时有帮助；本项目只对目标 SID 的 4 个 token 算损失，这篇作为 "全序列损失" 替代方案的出处。用在 §2.5。

[82] **A Learning Algorithm for Continually Running Fully Recurrent Neural Networks**
Ronald J. Williams, David Zipser。Neural Computation 1(2): 270-280, 1989（DOI 10.1162/NECO.1989.1.2.270）。
链接：https://mlanthology.org/neco/1989/williams1989neco-learning （仅核验了书目索引页，没有读全文；"该文提出/普及了 teacher forcing 这个词" 一说来自搜索摘要转述，未对照原文确认）
本项目借鉴了什么：teacher forcing 的传统出处，用在 teacher forcing 诊断一节。用在 §2.5。

[83] **Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks**
Samy Bengio 等。arXiv 预印本，2015（页面未列会议）。
链接：https://arxiv.org/abs/1506.03099
本项目借鉴了什么：训练时用真实前缀、推理时用自己生成的前缀，这个落差会造成误差累积（暴露偏差）；本项目的 teacher-forced 与自由生成命中率对比就是在测这个。用在 §2.5。

[84] **Sequence Level Training with Recurrent Neural Networks**
Marc'Aurelio Ranzato 等。arXiv 预印本，2015（arXiv 页面未显示会议，ICLR 2016 的说法没能确认）。
链接：https://arxiv.org/abs/1511.06732
本项目借鉴了什么：同一条暴露偏差论证和序列级训练。用在 §2.5。

## 九、工业实践（3 条）

[85] **OneRec Technical Report**
Guorui Zhou 等（快手）。arXiv 预印本，2025（v1 2025-06-16，v4 2025-09-16）。
链接：https://arxiv.org/abs/2506.13695
本项目借鉴了什么：先对多模态商品向量做行为对齐、再做三层 RQ-Kmeans；对比 RQ-VAE 的使用率/熵/重建；观察到非法生成。服务侧：外部生成服务经消息队列喂数、候选缓存池应对降级流量（附录 B），支撑本项目 "实时 + 缓存" 的混合设计。其规模（超过 40 万 QPS、L20 机群、MoE 编码器-解码器）和本项目单副本 1.5B 解码器差很远，只借模式不借数字；文中推理 MFU 的数字前后不一致（28.8% 对 28.6%），不引用。用在 §2.4、§2.7。

[86] **Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations**（HSTU）
Jiaqi Zhai 等（Meta）。ICML 2024。
链接：https://arxiv.org/abs/2402.17152
本项目借鉴了什么：M-FALCON 的候选微批和跨前向的 KV 缓存复用来控制尾延迟（在 1024 / 16384 个候选时 QPS 提升 1.50 倍 / 2.99 倍）。这是排序阶段的技术，只作为工业先例引用，本项目没有采用。用在 §2.7。

[87] **Deep Neural Networks for YouTube Recommendations**
Paul Covington, Jay Adams, Emre Sargin。RecSys 2016。
链接：https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/
本项目借鉴了什么：先候选生成、再排序的两阶段结构，作为 "本系统只做召回、候选交给独立排序模型" 的架构框架。用在 §2.7。

## 十、在线服务与批处理（21 条）

[88] **Clipper: A Low-Latency Online Prediction Serving System**
Daniel Crankshaw, Xin Wang, Giulio Zhou, Michael J. Franklin, Joseph E. Gonzalez, Ion Stoica。NSDI 2017（USENIX 页面确认；arXiv 页面本身未列会议）。
链接：https://arxiv.org/abs/1612.03079
本项目借鉴了什么：每个模型一个自适应批处理队列；AIMD 调批大小（回退 10%）；类似 Nagle 算法的延迟批处理（2 毫秒延迟换 3.3 倍吞吐）；带 CLOCK/LRU 淘汰的预测缓存。用在 §2.7。

[89] **TensorFlow-Serving: Flexible, High-Performance ML Serving**
Christopher Olston 等。arXiv 预印本，2017（页面备注：NIPS 2017 Workshop on ML Systems）。
链接：https://arxiv.org/abs/1712.06139
本项目借鉴了什么：请求间批处理会把多个请求合并为一次，提升吞吐但要管理好以免伤害延迟；多个批处理队列轮流使用同一设备。摘要没提批处理，这些细节来自正文第 2.2.1 节；它那个实验性的批处理封装论文自己说 "尚未充分验证"。用在 §2.7。

[90] **Batchers**（NVIDIA Triton Inference Server 用户指南）
NVIDIA 文档，2026-11-26 访问。
链接：https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html
本项目借鉴了什么：`dynamic_batching` 与 `max_queue_delay_microseconds`、队列策略与超时处理、优先级、保序，以及 "适用于无状态模型"。用在 §2.7。

[91] **Dynamic Request Batching**（Ray Serve 文档）
Ray / Anyscale 文档，2026-11-26 访问。
链接：https://docs.ray.io/en/latest/serve/advanced-guides/dyn-req-batch.html
本项目借鉴了什么：`@serve.batch` 的语义（异步函数接收列表、返回等长列表）、默认值 `max_batch_size=10`、`batch_wait_timeout_s=0.01`、`max_concurrent_batches=1`，以及等待时间要远小于延迟预算的建议。用在 §2.7。

[92] **Efficient Memory Management for Large Language Model Serving with PagedAttention**
Woosuk Kwon 等。SOSP 2023。
链接：https://arxiv.org/abs/2309.06180
本项目借鉴了什么：KV 缓存碎片限制批大小；PagedAttention 近零浪费并支持序列间共享（相关于 50 条 beam 共享提示的 KV）；相对 FasterTransformer/Orca 吞吐高 2-4 倍。用来解释本项目 "当前不采用什么" 以及为什么。用在 §2.7。

[93] **Orca: A Distributed Serving System for Transformer-Based Generative Models**
Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun。OSDI 2022（pp. 521-538）。
链接：https://www.usenix.org/conference/osdi22/presentation/yu
本项目借鉴了什么：迭代级调度与选择性批处理；它在输出长度不一时才有明显收益，而本项目固定解码 4 步，所以不采用。没有 arXiv 编号，来源是 USENIX 页面。用在 §2.7。

[94] **Welcome to vLLM**
vLLM 项目文档，2026-11-26 访问。
链接：https://docs.vllm.ai/en/latest/
本项目借鉴了什么：只用来确认 "连续批处理（含分块预填充、前缀缓存）是 vLLM 的核心功能"；文中的 2-4 倍吞吐来自 PagedAttention 论文摘要，不来自这个文档页。用在 §2.7。

[95] **HTTP Semantics（RFC 9110）**
R. Fielding（编）, M. Nottingham（编）, J. Reschke（编）。IETF，2022-06，STD 97。
链接：https://www.rfc-editor.org/rfc/rfc9110.html
本项目借鉴了什么：202 Accepted 的含义（且协议没有 "稍后推送最终状态" 的机制，第 15.3.3 节）；503 + `Retry-After` 表示过载（第 15.6.4、10.2.3 节）；504 的定义（第 15.6.5 节）。只读过上述几句；429 不在 RFC 9110 里（在 RFC 6585，未核验），所以文档不从这里引 429。504 本是给网关/代理的，本项目在应用层超时时返回 504 只是实用约定。用在 §2.7。

[96] **Asynchronous Request-Reply Pattern**（Azure 架构中心）
Microsoft Learn，页面日期 2026-03-30。
链接：https://learn.microsoft.com/en-us/azure/architecture/patterns/asynchronous-request-reply
本项目借鉴了什么：202 + `Location` + `Retry-After`；独立的状态端点（status / createdAt / lastUpdatedAt / error）；完成时 303；结果保留策略；用 DELETE 取消；`Idempotency-Key`；以及何时不该轮询。是本项目异步任务接口的主要设计依据。用在 §2.7。

[97] **Cache-Aside Pattern**（Azure 架构中心）
Microsoft Learn，页面日期 2025-09-11。
链接：https://learn.microsoft.com/en-us/azure/architecture/patterns/cache-aside
本项目借鉴了什么：未命中时加载、先写存储再失效缓存、TTL/淘汰与容量估计；该模式不保证一致性，写入后有陈旧窗口，多实例本地缓存会不一致。用在 §2.7。

[98] **Concurrency and async / await**（FastAPI 文档）
FastAPI 官方文档。
链接：https://fastapi.tiangolo.com/async/
本项目借鉴了什么：普通 `def` 处理函数跑在线程池里；`async def` 只用于可等待代码；在 `async def` 里阻塞会堵住整个服务。用在 §2.7。

[99] **Lifespan Events**（FastAPI 文档）
FastAPI 官方文档。
链接：https://fastapi.tiangolo.com/advanced/events/
本项目借鉴了什么：在 `lifespan` 里加载模型并启动 worker，关闭时释放 GPU；不要和已废弃的 startup/shutdown 事件混用。用在 §2.7。

[100] **Background Tasks**（FastAPI 文档）
FastAPI 官方文档。
链接：https://fastapi.tiangolo.com/tutorial/background-tasks/
本项目借鉴了什么：`BackgroundTasks` 只适合共享应用状态的小任务；能放到进程外的重活应交给 Celery 之类更大的工具。用在 §2.7。

[101] **asyncio：事件循环**（Python 标准库文档）
Python 文档（站点当日提供的是 3.15.2 版）。
链接：https://docs.python.org/3/library/asyncio-eventloop.html
本项目借鉴了什么：用 `run_in_executor` 处理阻塞工作，CPU 密集型任务放进程池。本项目固定 Python 3.11，只使用 3.11 里也有的接口。用在 §2.7。

[102] **asyncio：队列**（Python 标准库文档）
Python 文档（站点当日提供的是 3.15.2 版）。
链接：https://docs.python.org/3/library/asyncio-queue.html
本项目借鉴了什么：`asyncio.Queue` 非线程安全；`put_nowait` 队满时抛 `QueueFull`，用于背压。页面里的 `Queue.shutdown` / `QueueShutDown` 是 3.13+ 的新接口，在 3.11 上不可用，本项目没有用。用在 §2.7。

[103] **Working with threads**（AnyIO 文档）
AnyIO 官方文档。
链接：https://anyio.readthedocs.io/en/stable/threads.html
本项目借鉴了什么：默认工作线程上限是 40，可通过 `current_default_thread_limiter().total_tokens` 调整。FastAPI 的同步处理函数是否恰好用这个限流器，研究中没有在页面上核验，属于通行做法。用在 §2.7。

[104] **Redis Streams**（Redis 文档）
Redis 官方文档。
链接：https://redis.io/docs/latest/develop/data-types/streams/
本项目借鉴了什么：消费者组与 `XREADGROUP` / `XACK` / `XPENDING` / `XAUTOCLAIM` 的确认与恢复机制，作为异步任务队列的替代实现。只读了页面前 10 万字符。用在 §2.7。

[105] **Introduction to Celery**（Celery 文档）
Celery 官方文档。
链接：https://docs.celeryq.dev/en/stable/getting-started/introduction.html
本项目借鉴了什么：broker / worker / 结果存储的模型，作为异步任务队列的替代实现。用在 §2.7。

[106] **Configuration and defaults**（Celery 文档）
Celery 官方文档。
链接：https://docs.celeryq.dev/en/stable/userguide/configuration.html
本项目借鉴了什么：`task_acks_late`、`task_reject_on_worker_lost`、`worker_prefetch_multiplier`（默认 4）、`result_expires`（默认 1 天）；默认情况下 acks_late 与 reject_on_worker_lost 都是关闭的。只读了页面前 10 万字符。用在 §2.7。

[107] **Introduction | Apache Kafka**
Apache Kafka 官方文档。
链接：https://kafka.apache.org/intro
本项目借鉴了什么：主题与分区、同一分区内按 key 保序、持久化的多副本保留、事件读完不删除；作为近线事件流的替代实现。用在 §2.7。

[108] **Qwen/Qwen2.5-1.5B `config.json`**
Hugging Face 模型仓库 `Qwen/Qwen2.5-1.5B`。
链接：https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json
本项目借鉴了什么：28 层、12 个注意力头、2 个 KV 头、隐藏维 1536、bfloat16，用于 KV 缓存显存的估算（头维 128 和字节数是本项目自己推导的）。用在 §2.7。

## 十一、开源实现（4 条，DESIGN.md 正文已链接）

这一组来自 `oss-reference-implementations.md` 的 "External References"。研究阶段读过这些仓库的代码（括号内是读取时的提交号），但该文件没有独立的核验日志表，核验强度弱于上面各组。DESIGN.md 在 2.4.7、2.5.9、2.6.6 里链接了这四个仓库，并写明 "这条来自代码与 README，不是论文正文"。**许可需注意：GRID 是非商用许可、MQL4GRec 没有许可声明，只能当参考，不得复制代码。**

[109] **LC-Rec 官方实现**（RUCAIBox/LC-Rec，提交 `e6f1b3b`）
对应论文见 [55]（ICDE 2024）。
链接：https://github.com/RUCAIBox/LC-Rec
本项目借鉴了什么：四层 256 码 RQ-VAE、最后一层的 Sinkhorn 均匀语义映射、`<a_i><b_j>…` 形式的索引 token、全参数 SFT 配方（lr 5e-5、batch 128）、训练脚本超参数、按碰撞率挑检查点、每个前缀位置一条样本。其解码约束是层级掩码而不是前缀树。该仓库是为 LLaMA 写的，路径是占位符，`prefix_allowed_tokens_fn` 写死了 BOS 的跳过；训练脚本用的 `evaluation_strategy` 和 `tokenizer=` 参数在 transformers 5.x 已改名，所以本项目没有照搬脚本。用在 §2.4、§2.5、§2.6。

[110] **MiniOneRec 官方实现**（AkaliKong/MiniOneRec，提交 `0cbd94d`）
对应论文见 [56]（arXiv 2025）。
链接：https://github.com/AkaliKong/MiniOneRec
本项目借鉴了什么：Qwen2.5 + 三层 256 码 SID、全参数 SFT 配方（lr 3e-4，出自 `sft.py` / `sft.sh`）、"只训 SID 词向量"（`freeze_LLM`）模式、基于前缀哈希的约束束搜索、`do_sample` 默认值会把约束束搜索变成采样的坑（README 建议改用基座模型）。arXiv 摘要页没有给代码链接，仓库地址由论文 PDF 元数据和仓库 README（回链到该 arXiv 编号）确认；研究记录还发现代码与论文有出入（早停耐心值、束宽默认值 50 对 16），所以本项目不拿代码默认值当论文结论。用在 §2.5、§2.6。

[111] **GRID**（snap-research/GRID，提交 `2fe3475`，非商用许可）
对应论文见 [57]（arXiv 2025）。
链接：https://github.com/snap-research/GRID
本项目借鉴了什么：只作证据不作代码：RK-Means 与 RQ-VAE 对比、TIGER 式去重消融、约束与自由束搜索消融、RQ-VAE 默认配置（含输入端 BatchNorm 加归一化，出自仓库的配置文件，不是论文正文）。用在 §2.4。

[112] **MQL4GRec 官方实现**（zhaijianyang/MQL4GRec，提交 `5ad9c27`，许可 "N/A"）
对应论文见 [43]（ICLR 2025）。
链接：https://github.com/zhaijianyang/MQL4GRec
本项目借鉴了什么：用 LLaMA 文本向量和 CLIP ViT-L/14 图像向量、按 LC-Rec 方式做 RQ-VAE 得到文本与图像各自的 SID，并有图文对齐任务；作为 "两路 token 流" 的对照。没有许可声明，不得复制代码。用在 §2.3、§2.4。

## 十二、延伸阅读（DESIGN.md 正文没有链接，只留痕）

下面两条在研究阶段读过，但 DESIGN.md 没有用链接引用它们，也不依赖它们支撑任何论断。

[113] **LETTER 官方实现**（HonghuiBao2000/LETTER，提交 `8d0154e`）
对应论文见 [42]（CIKM 2024）。
链接：https://github.com/HonghuiBao2000/LETTER
内容：RQ-VAE 训练里加批内 InfoNCE 协同对齐损失和码多样性损失（仓库里协同对齐权重为 0.01，论文推荐值为 0.02），可作 "行为对齐的分词" 的代码参考。

[114] **RQ-VAE Recommender**（软件，非论文）
Edoardo Botta。v1.0.1，2026（提交 `957d32b`，MIT）。
链接：https://github.com/EdoardoBotta/RQ-VAE-Recommender
内容：TIGER 式去重列和带前缀合法性掩码的束搜索的参考实现，可作后续复现 TIGER 时的代码参考。

---

## 未能核验、因此未引用

下面这些来源，研究记录里明确标注 "未核验" 或 "未打开"，所以正文不得引用，更不得用它们支撑数字或论断。

- **Netflix 技术博客 "System Architectures for Personalization and Recommendation"**（Xavier Amatriain 与 Justin Basilico，2013 年 3 月）。原文地址返回 301 后转到 medium 的 403，web.archive.org 被抓取工具屏蔽；作者与日期只来自第三方转载的搜索摘要。"在线 / 近线 / 离线" 三分法通常追溯到它，但本项目正文只说 "常被追溯到" 并说明原文打不开，不把它当作已核验引用。
- **John Hewitt 笔记的斯坦福地址**（https://nlp.stanford.edu/~johnhew/vocab-expansion.html）。连续两次抓取都被拒绝连接（`ECONNREFUSED`），所以这个地址本身未核验。这篇笔记本身已通过哥伦比亚大学的副本核验，见 [69]；引用时请用哥伦比亚地址。
- **Sentence-T5 与 SASRec 的论文**：`oss-reference-implementations.md` 的附注写明 "本次未核验" 且有意不放进外部引用，没有进入任何核验记录。
- **Williams & Zipser 1989 的 "提出 teacher forcing 一词" 之说**：只核验了书目记录，这一说法来自搜索摘要，未对照原文，见 [82]。
- **Ranzato 等的 ICLR 2016 会议归属**：arXiv 页面、OpenReview（被屏蔽）、DBLP（拒绝访问）都没能确认，故按 arXiv 预印本引用，见 [84]。
- **Sutskever 等 2014 年 seq2seq 论文**（arXiv 1409.3215）：抓取到了，但摘要页没有提到束搜索，所以没有用它来支撑束搜索的基础知识。
- **只在搜索摘要里看到的流行度偏置论文**（arXiv 2406.01285、2601.09478、2602.07442）：没有抓取，不引用。**RAGR（arXiv 2605.17267）** 抓取了，但摘要里没有 "SID 长度四个 token 最好" 的说法；**VarLenRec "冲突率 12.7% 降到 3.2%"** 只是搜索摘要里的数字。这两处都不当证据。
- **Starlette 线程池文档**（www.starlette.io）：域名解析失败，没有抓取；默认 40 个工作线程的限流说法只用 AnyIO 页面支撑，见 [103]。
- **RFC 6585（429 状态码）**：没有抓取，所以文档不从任何已核验来源引 429。
- **Amazon Reviews 2023 的许可/使用条款**：数据集卡和主页都没找到，GitHub 仓库 `hyp1231/AmazonReviews2023` 也没抓取，所以不声称任何许可；数据集的 5-core 统计数字（用户/商品/交互数）数据集页面也没有给出，本项目用自己的实测，不引用简历里的数字当作该页面的内容。
- **P5**（arXiv 2203.13366）：研究文件里有核验过的条目（只核验到摘要页，正文没读），但草稿没有引用它，所以不收录进上面的编号清单。
- **TIGER 的非法 ID 百分比**：抓取摘要工具自己标注了论文正文（top-10 约 0.1%-1.6%）与图注（约 0.3%-6%）前后不一致，所以 DESIGN.md 只写 "无约束生成会产生非法 ID"，不把任一数值当事实引用。
- **论文表格里的具体数字**（碰撞率、使用率、GRID 指标等）：研究记录说明它们经过页面摘要工具转述，需回到 PDF 核对后才可当作引文；本清单只担保论文存在及其书目信息。DESIGN.md 仍转引了其中少数几个（见开头的说明），并在 2.4.7 与附录 A 标明 "转录自研究记录、尚未回 PDF 核对、只作量级参考"。
- **安装命令里的 PyTorch wheel 索引地址**（`download.pytorch.org/whl/cu126`、`cuXYZ`）：DESIGN.md 的复现命令里出现，它们是 `pip --index-url` 的命令参数，不是文献，也不构成对任何论断的引用；所以不在编号清单里。
- **亚马逊商品图片地址**（`m.media-amazon.com/images/I/...`）：DESIGN.md 里只作为数据字段的一个示例值，不是引用。
