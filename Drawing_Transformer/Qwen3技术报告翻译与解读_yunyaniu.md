# 《Qwen3 Technical Report》翻译与解读（中英对照）

> 来源：CSDN《LLMs之Qwen：<Qwen3 Technical Report>翻译与解读》
> 作者：一个处女座的程序猿 · 2025-05-26
> 论文：[[2505.09388] Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)

---

## 导读

Qwen3 是 Qwen 系列最新的大型语言模型，通过集成思考和非思考模式、引入思考调度机制、扩展多语言支持以及采用强到弱的知识蒸馏等创新技术，在性能、效率和多语言能力方面都取得了显著提升。

### 背景痛点
- 一直追求实现通用人工智能（AGI）或人工超智能（ASI）。
- 现有模型通常需要在聊天优化模型和专门的推理模型之间切换，效率较低。

### 解决方案核心
- Qwen3 包含参数规模从 0.6 到 2350 亿不等的模型，包括密集模型和 MoE 架构。
- 核心创新：将思考模式（复杂多步推理）和非思考模式（快速响应）集成到统一框架。
- 引入"思考预算"，允许用户在推理时自适应分配计算资源。
- 通过利用旗舰模型知识，显著减少构建小规模模型的计算资源。
- 多语言支持从 29 种扩展到 119 种。

### 核心思路步骤
**预训练阶段：**
- 数据准备：Qwen2.5-VL 提取 PDF 文本，Qwen2.5-Math/Coder 生成合成数据。
- 三阶段训练：
  - 第一阶段（通用）：超 30 万亿 token，学习语言和通用知识。
  - 第二阶段（推理）：增加 STEM/编码/推理数据，提高推理能力。
  - 第三阶段（长上下文）：上下文从 4,096 扩展到 32,768 token。

**后训练阶段：**
- Long-CoT Cold Start：构建数学/代码/逻辑推理/STEM 数据集。
- 推理 RL：采用 GRPO 等方法优化推理能力。
- 思维模式融合：设计聊天模板动态切换思考模式。
- 通用 RL：建立覆盖 20+ 任务的奖励系统。
- 强到弱蒸馏：离策略 + 在策略知识转移。

---

## Abstract（摘要）

**英文原文：**

In this work, we present Qwen3, the latest version of the Qwen model family. Qwen3 comprises a series of large language models (LLMs) designed to advance performance, efficiency, and multilingual capabilities. The Qwen3 series includes models of both dense and Mixture-of-Expert (MoE) architectures, with parameter scales ranging from 0.6 to 235 billion. A key innovation in Qwen3 is the integration of thinking mode (for complex, multi-step reasoning) and non-thinking mode (for rapid, context-driven responses) into a unified framework. This eliminates the need to switch between different models--such as chat-optimized models (e.g., GPT-4o) and dedicated reasoning models (e.g., QwQ-32B)--and enables dynamic mode switching based on user queries or chat templates. Meanwhile, Qwen3 introduces a thinking budget mechanism, allowing users to allocate computational resources adaptively during inference, thereby balancing latency and performance based on task complexity. Moreover, by leveraging the knowledge from the flagship models, we significantly reduce the computational resources required to build smaller-scale models, while ensuring their highly competitive performance. Empirical evaluations demonstrate that Qwen3 achieves state-of-the-art results across diverse benchmarks, including tasks in code generation, mathematical reasoning, agent tasks, etc., competitive against larger MoE models and proprietary models. Compared to its predecessor Qwen2.5, Qwen3 expands multilingual support from 29 to 119 languages and dialects, enhancing global accessibility through improved cross-lingual understanding and generation capabilities. To facilitate reproducibility and community-driven research and development, all Qwen3 models are publicly accessible under Apache 2.0.

**中文翻译：**

在本研究中，我们推出了 Qwen3，这是 Qwen 模型系列的最新版本。Qwen3 包含一系列大型语言模型（LLM），旨在提升性能、效率和多语言能力。Qwen3 系列涵盖了密集型和专家混合（MoE）架构的模型，参数规模从 0.6 亿到 2350 亿不等。Qwen3 的一项关键创新在于将思考模式（用于复杂、多步骤推理）和非思考模式（用于快速、基于上下文的响应）整合到一个统一框架中。这消除了在诸如聊天优化模型（例如 GPT-4o）和专用推理模型（例如 QwQ-32B）之间切换的需要，并能够根据用户查询或聊天模板动态切换模式。同时，Qwen3 引入了思考预算机制，允许用户在推理过程中自适应地分配计算资源，从而根据任务复杂度平衡延迟和性能。此外，通过利用旗舰模型的知识，我们显著减少了构建较小规模模型所需的计算资源，同时确保其具有高度竞争力的性能。实证评估表明，Qwen3 在包括代码生成、数学推理、代理任务等在内的各种基准测试中均取得了最先进的成果，与更大的 MoE 模型和专有模型相比也毫不逊色。与前一代 Qwen2.5 相比，Qwen3 扩大了多语言支持，从 29 种语言和方言增加到 119 种，通过改进跨语言理解和生成能力，增强了全球可访问性。为了促进可重复性以及社区驱动的研究和开发，所有 Qwen3 模型均在 Apache 2.0 许可下公开可用。

---

## 1 Introduction（引言）

**英文原文：**

The pursuit of artificial general intelligence (AGI) or artificial super intelligence (ASI) has long been a goal for humanity. Recent advancements in large foundation models, e.g., GPT-4o (OpenAI, 2024), Claude 3.7 (Anthropic, 2025), Gemini 2.5 (DeepMind, 2025), DeepSeek-V3 (Liu et al., 2024a), Llama-4 (Meta-AI, 2025), and Qwen2.5 (Yang et al., 2024b), have demonstrated significant progress toward this objective. These models are trained on vast datasets spanning trillions of tokens across diverse domains and tasks, effectively distilling human knowledge and capabilities into their parameters. Furthermore, recent developments in reasoning models, optimized through reinforcement learning, highlight the potential for foundation models to enhance inference-time scaling and achieve higher levels of intelligence, e.g., o3 (OpenAI, 2025), DeepSeek-R1 (Guo et al., 2025). While most state-of-the-art models remain proprietary, the rapid growth of open-source communities has substantially reduced the performance gap between open-weight and closed-source models. Notably, an increasing number of top-tier models are now being released as open-source, fostering broader research and innovation in artificial intelligence.

In this work, we introduce Qwen3, the latest series in our foundation model family, Qwen. Qwen3 is a collection of open-weight large language models (LLMs) that achieve state-of-the-art performance across a wide variety of tasks and domains. We release both dense and Mixture-of-Experts (MoE) models, with the number of parameters ranging from 0.6 billion to 235 billion, to meet the needs of different downstream applications. Notably, the flagship model, Qwen3-235B-A22B, is an MoE model with a total of 235 billion parameters and 22 billion activated ones per token. This design ensures both high performance and efficient inference.

Qwen3 introduces several key advancements to enhance its functionality and usability. First, it integrates two distinct operating modes, thinking mode and non-thinking mode, into a single model. This allows users to switch between these modes without alternating between different models, e.g., switching from Qwen2.5 to QwQ. This flexibility ensures that developers and users can adapt the model's behavior to suit specific tasks efficiently. Additionally, Qwen3 incorporates thinking budgets, providing users with fine-grained control over the level of reasoning effort applied by the model during task execution. This capability is crucial to the optimization of computational resources and performance, tailoring the model's thinking behavior to meet varying complexity in real-world applications. Furthermore, Qwen3 has been pre-trained on 36 trillion tokens covering up to 119 languages and dialects, effectively enhancing its multilingual capabilities. This broadened language support amplifies its potential for deployment in global use cases and international applications. These advancements together establish Qwen3 as a cutting-edge open-source large language model family, capable of effectively addressing complex tasks across various domains and languages.

The pre-training process for Qwen3 utilizes a large-scale dataset consisting of approximately 36 trillion tokens, curated to ensure linguistic and domain diversity. To efficiently expand the training data, we employ a multi-modal approach: Qwen2.5-VL is finetuned to extract text from extensive PDF documents. We also generate synthetic data using domain-specific models: Qwen2.5-Math for mathematical content and Qwen2.5-Coder for code-related data. The pre-training process follows a three-stage strategy. In the first stage, the model is trained on about 30 trillion tokens to build a strong foundation of general knowledge. In the second stage, it is further trained on knowledge-intensive data to enhance reasoning abilities in areas like STEM and coding. Finally, in the third stage, the model is trained on long-context data to increase its maximum context length from 4,096 to 32,768 tokens.

To better align foundation models with human preferences and downstream applications, we employ a multi-stage post-training approach that empowers both thinking (reasoning) and non-thinking modes. In the first two stages, we focus on developing strong reasoning abilities through long chain-of-thought (CoT) cold-start finetuning and reinforcement learning focusing on mathematics and coding tasks. In the final two stages, we combine data with and without reasoning paths into a unified dataset for further fine-tuning, enabling the model to handle both types of input effectively, and we then apply general-domain reinforcement learning to improve performance across a wide range of downstream tasks. For smaller models, we use strong-to-weak distillation, leveraging both off-policy and on-policy knowledge transfer from larger models to enhance their capabilities. Distillation from advanced teacher models significantly outperforms reinforcement learning in performance and training efficiency.

We evaluate both pre-trained and post-trained versions of our models across a comprehensive set of benchmarks spanning multiple tasks and domains. Experimental results show that our base pre-trained models achieve state-of-the-art performance. The post-trained models, whether in thinking or non-thinking mode, perform competitively against leading proprietary models and large mixture-of-experts (MoE) models such as o1, o3-mini, and DeepSeek-V3. Notably, our models excel in coding, mathematics, and agent-related tasks. For example, the flagship model Qwen3-235B-A22B achieves 85.7 on AIME'24 and 81.5 on AIME'25, 70.7 on LiveCodeBench v5, 2,056 on CodeForces, and 70.8 on BFCL v3. In addition, other models in the Qwen3 series also show strong performance relative to their size. Furthermore, we observe that increasing the thinking budget for thinking tokens leads to a consistent improvement in the model's performance across various tasks.

In the following sections, we describe the design of the model architecture, provide details on its training procedures, present the experimental results of pre-trained and post-trained models, and finally, conclude this technical report by summarizing the key findings and outlining potential directions for future research.

**中文翻译（分段）：**

**第一段：** 长期以来，追求通用人工智能（AGI）或超级人工智能（ASI）一直是人类的目标。近期，大型基础模型（GPT-4o、Claude 3.7、Gemini 2.5、DeepSeek-V3、Llama-4、Qwen2.5）取得了显著进展，朝着这一目标迈进。这些模型在涵盖数万亿标记的海量数据集上训练，有效地将人类的知识和能力融入参数之中。此外，通过强化学习优化的推理模型（o3、DeepSeek-R1）的最新发展，突显了基础模型在推理时间扩展方面提升性能的潜力。尽管大多数最先进模型仍为专有，但开源社区的迅速发展已大幅缩小了开源与闭源模型之间的性能差距。越来越多的顶级模型正以开源形式发布，促进了更广泛的研究与创新。

**第二段：** 在本研究中，我们推出了 Qwen 系列的最新成员——Qwen3。Qwen3 是一系列开放权重的大语言模型（LLM），在众多任务和领域中均达到最先进的性能。我们发布了密集型和专家混合型（MoE）模型，参数数量从 6 亿到 2350 亿不等。旗舰模型 Qwen3-235B-A22B 是一个 MoE 模型，总参数量达 2350 亿，每标记激活参数量为 220 亿。这种设计既保证高性能，又实现高效推理。

**第三段：** Qwen3 引入了多项关键改进。首先，它将思考模式和非思考模式整合到一个模型中，使用户无需在不同模型间切换。此外，Qwen3 引入思考预算，让用户精细控制模型推理努力程度。Qwen3 在涵盖多达 119 种语言和方言的约 36 万亿标记数据集上进行了预训练，极大增强了多语言能力。

**第四段：** Qwen3 的预训练使用约 36 万亿标记的大规模数据集。为高效扩充训练数据，我们采用多模态方法：微调 Qwen2.5-VL 提取 PDF 文本；用 Qwen2.5-Math 和 Qwen2.5-Coder 生成合成数据。预训练遵循三阶段策略：第一阶段约 30 万亿标记构建通用知识；第二阶段在知识密集型数据上增强 STEM 和编码推理能力；第三阶段在长上下文数据上训练，将最大上下文长度从 4096 增至 32768 标记。

**第五段：** 为使基础模型更好契合人类偏好和下游应用，我们采用多阶段后期训练。前两阶段通过长链思维（CoT）冷启动微调和专注数学/编程的强化学习培养推理能力。后两阶段将有/无推理路径的数据合并统一微调，再应用通用领域强化学习。对于较小模型，采用强到弱蒸馏，利用离策略和在策略知识转移。来自先进教师模型的蒸馏在性能和训练效率上显著优于强化学习。

**第六段：** 我们对预训练和后期训练版本进行了全面评估。基础预训练模型达到 SOTA 性能。后训练模型（思考或非思考模式）与 o1、o3-mini、DeepSeek-V3 等领先模型竞争表现出色。旗舰模型 Qwen3-235B-A22B 在 AIME'24 得分 85.7、AIME'25 得分 81.5、LiveCodeBench v5 得分 70.7、CodeForces 得分 2056、BFCL v3 得分 70.8。此外，增加思考预算会持续提升模型性能。

**第七段：** 接下来的章节将描述模型架构设计、训练过程细节、实验评测结果，最后总结关键发现并概述未来研究方向。

### 文中图表说明
- **Table 1**：Qwen3 密集模型的模型架构。
- **Figure 1**：Qwen3 系列模型的后期训练流程。

---

## Conclusion（结论）

**英文原文：**

In this technical report, we introduce Qwen3, the latest version of the Qwen series. Qwen3 features both thinking mode and non-thinking mode, allowing users to dynamically manage the number of tokens used for complex thinking tasks. The model was pre-trained on an extensive dataset containing 36 trillion tokens, enabling it to understand and generate text in 119 languages and dialects. Through a series of comprehensive evaluations, Qwen3 has shown strong performance across a range of standard benchmarks for both pre-trained and post-trained models, including tasks related to code generation, mathematics, reasoning, and agents.

In the near future, our research will focus on several key areas. We will continue to scale up pretraining by using data that is both higher in quality and more diverse in content. At the same time, we will work on improving model architecture and training methods for the purposes of effective compression, scaling to extremely long contexts, etc. In addition, we plan to increase computational resources for reinforcement learning, with a particular emphasis on agent-based RL systems that learn from environmental feedback. This will allow us to build agents capable of tackling complex tasks that require inference time scaling.

**中文翻译：**

**第一段：** 在这份技术报告中，我们介绍了 Qwen 系列的最新版本 Qwen3。Qwen3 具备思考模式和非思考模式，用户能够动态管理用于复杂思考任务的标记数量。该模型在包含 36 万亿标记的大型数据集上进行了预训练，能够理解和生成 119 种语言和方言的文本。通过一系列全面的评估，Qwen3 在预训练和后训练模型的标准基准测试中均表现出色，包括代码生成、数学、推理和代理相关的任务。

**第二段：** 在不久的将来，我们的研究将集中在几个关键领域。我们将继续通过使用质量更高、内容更丰富的数据来扩大预训练规模。同时，我们将致力于改进模型架构和训练方法，以实现有效的压缩、扩展到极长的上下文等目标。此外，我们计划增加用于强化学习的计算资源，特别侧重于从环境反馈中学习的基于代理的强化学习系统。这将使我们能够构建出能够应对需要推理时间扩展的复杂任务的智能体。

---

## 附：两篇翻译的定位差异

| 维度 | 本篇（yunyaniu） | 另一篇（J_Xiong0117） |
|---|---|---|
| 形式 | 中英对照逐段翻译 | 纯中文逐节翻译 |
| 表格数据 | 未展开 Table 1/2/3/4/5 | 含完整 Table 1/2/3/4/5 数据 |
| 解读 | 有导读 + 背景痛点 + 思路步骤 | 无额外解读 |
| 适合场景 | 学英文原文 + 对照理解 | 快速查阅准确数据 |
