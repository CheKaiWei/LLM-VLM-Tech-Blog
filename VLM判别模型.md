## CLIP
**Purpose**
图文对齐器


**Pipeline**
CLIP 的核心思想是：把图像和文本分别编码到同一个向量空间中，让匹配的图文对更接近，不匹配的更远离。
伪代码分成 4 步：
1. 用 image_encoder 和 text_encoder 分别提取图像特征与文本特征；
2. 通过线性投影并做 L2 归一化，把两种模态映射到同一个嵌入空间；
3. 计算所有图文对之间的余弦相似度，并用温度参数缩放；
4. 用对称的对比学习损失，同时约束“图找文”和“文找图”两个方向。

因此，CLIP 本质上是一个双编码器（dual encoder）+ 对比学习（contrastive learning）框架。

```python
# image_encoder - ResNet or Vision Transformer
# text_encoder  - CBOW or Text Transformer
# I[n, h, w, c] - minibatch of aligned images
# T[n, l]       - minibatch of aligned texts
# W_i[d_i, d_e] - learned proj of image to embed
# W_t[d_t, d_e] - learned proj of text to embed
# t             - learned temperature parameter

# extract feature representations of each modality
I_f = image_encoder(I)   #[n, d_i]
T_f = text_encoder(T)    #[n, d_t]

# joint multimodal embedding [n, d_e]
I_e = l2_normalize(np.dot(I_f, W_i), axis=1)
T_e = l2_normalize(np.dot(T_f, W_t), axis=1)

# scaled pairwise cosine similarities [n, n]
logits = np.dot(I_e, T_e.T) * np.exp(t)

# symmetric loss function
labels = np.arange(n)
loss_i = cross_entropy_loss(logits, labels, axis=0)
loss_t = cross_entropy_loss(logits, labels, axis=1)
loss   = (loss_i + loss_t) / 2

```

**Limitation**
- 它输出的是 matching score / embedding，不是长文本答案
- 图像通常被压成全局向量或少量 pooled 表征
- 没有“生成时逐 token 查看图像证据”的机制
- 很适合检索/分类，不天然适合 VQA / OCR / grounding / multi-turn chat


## BLIP 

**Purpose**
相对 [[CLIP pipeline]] 只做图文对齐，BLIP 是一个统一图文理解与生成的预训练器：既要保留 CLIP 式图文对齐能力，也要显式学会图文匹配判别和基于图像的文本生成。

**Pipeline**
BLIP 的核心思想是：不把学习停在 CLIP 的“共享 embedding + 对比学习”上，而是用 `MED (Multimodal Mixture of Encoder-Decoder)` 同时优化对齐、精匹配和生成。
伪代码分成 5 步：
1. 和 CLIP 一样，用 image encoder / text encoder 提取图像和文本特征；
2. 像 CLIP 一样做投影、归一化和 batch 内相似度计算，优化 `ITC`；
3. 比 CLIP 多一步，用 image-grounded encoder 融合图文并做 `ITM` 二分类；
4. 这是 CLIP 没有的，用 image-grounded decoder 做自回归 `LM`，从图像生成文本；
5. 将 `ITC + ITM + LM` 联合训练，使同一模型同时覆盖 retrieval、captioning、VQA 等任务。

因此，BLIP 本质上是一个 `CLIP-style contrastive alignment + multimodal matching + image-conditioned generation` 的统一视觉语言预训练框架。

```python
# image_encoder  - ViT
# text_encoder   - unimodal text encoder in MED
# fusion_encoder - image-grounded text encoder in MED
# text_decoder   - image-grounded text decoder in MED
# I[n, h, w, c]  - minibatch of images
# T[n, l]        - minibatch of aligned texts

# 1) image features
V = image_encoder(I)                                   #[n, m, d_v]

# 2) CLIP-like image-text contrastive learning (ITC)
T_u = text_encoder(T)                                  #[n, l, d]
I_e = l2_normalize(proj_i(cls_pool(V)), axis=1)        #[n, d_e]
T_e = l2_normalize(proj_t(cls_pool(T_u)), axis=1)      #[n, d_e]
logits = np.dot(I_e, T_e.T) * np.exp(t)
labels = np.arange(n)
loss_itc = 0.5 * (
    cross_entropy_loss(logits, labels, axis=0) +
    cross_entropy_loss(logits, labels, axis=1)
)

# 3) unlike CLIP, BLIP explicitly classifies matched vs. mismatched pairs (ITM)
pairs, y_match = build_itm_pairs(I, T, logits)
H_itm = fusion_encoder(pairs.images, pairs.texts)
p_match = sigmoid(match_head(cls_pool(H_itm)))
loss_itm = binary_cross_entropy(p_match, y_match)

# 4) unlike CLIP, BLIP also learns image-conditioned language modeling (LM)
H_lm = text_decoder(T[:, :-1], encoder_hidden_states=V)
loss_lm = token_cross_entropy(H_lm, T[:, 1:])

# 5) unified training
loss = loss_itc + loss_itm + loss_lm
```

具体来说，
Image-grounded text encoder：精细图文匹配这里文本 encoder 不再是纯文本编码，而是在每个 transformer block 中加入 cross-attention，让文本 token 读取图像 token。

设跨模态编码后的 `[Encode]` token 表示为
$$
m_{ij}\in\mathbb R^{d},
$$
它表示图像 $x_i$ 与文本 $t_j$ 的联合表示。

然后通过一个二分类头判断是否匹配：
$$
p_{ij}
=
\sigma(w_{\text{itm}}^\top m_{ij}).
$$

这一支负责 image-text matching，而不是像 CLIP 那样只靠全局 cosine similarity。




其他部分：

CapFilt：BLIP 不只改模型，还改“文本监督”的质量

这是 BLIP 和 CLIP 的另一个大差异。CLIP 非常依赖大规模 web 图文对，但原始 alt-text 质量不稳定。BLIP 认为：

**数据规模大不代表监督就好。**

于是它提出 `Captioning and Filtering (CapFilt)`。

Captioner：先给 web 图像重写一段更像样的描述

用预训练好的 MED 微调一个 captioner：
$$
\hat t = C_\psi(x),
$$
其中 $\hat t$ 是对 web 图像 $x$ 生成的 synthetic caption。

比如原始 web 文本可能是：

```text
blue sky bakery in sunset park
```

这更像搜索关键字，不像对图像内容的准确描述。

captioner 可能改写成：

```text
chocolate cake with cream frosting and chocolate sprinkles on top
```

这就是更适合视觉学习的监督信号。

---

Filter：再把原始文本和合成文本一起筛一遍

再训练一个 filter，判断文本是否和图像真正匹配：
$$
q(x,t)=\sigma(h^\top m(x,t)).
$$

若
$$
q(x,t)>\gamma,
$$
则保留该文本，否则丢弃。

所以最终保留下来的不是只有原始 web 文本，也不是只有合成 caption，而是二者的高质量子集。

可以把 bootstrapped 数据集写成：
$$
\mathcal D_{\text{boot}}
=
\mathcal D_{\text{human}}
\cup
\{(x,t)\in\mathcal D_{\text{web}}:q(x,t)>\gamma\}
\cup
\{(x,\hat t):q(x,\hat t)>\gamma\}.
$$


## Flamingo (2022)
**Purpose**
LLM + cross-attention + 图像
1. 用 Perceiver Resampler 把大量视觉特征压成固定数量 visual tokens
2. 在冻结的语言模型层之间，插入新的 gated cross-attention 模块
3. 训练  Perceiver Resampler以及gated cross-attention

**Pipeline**
它的本质是：
- 语言 hidden states 做 Q
- 视觉 tokens 做 K,V
- 每一层语言 token 都可以去查询视觉记忆
- 然后继续做 next-token prediction

也就是：
Attn(Q = text states, K = V = visual tokens)

为什么这一步重要？
- 可以处理 interleaved image-text，即图文交错序列
- 可以做 open-ended generation
- 可以 few-shot prompt 多个图文例子
- 视觉不再只是“给一个全局语义”，而是变成 LLM 可持续访问的外部记忆

```python
# frozen_vision_encoder  - pretrained visual backbone (e.g. NFNet / ViT)
# perceiver_resampler    - trainable module that compresses visual features
# flamingo_lm            - frozen causal LM with inserted gated cross-attn blocks
# V[n_v, h, w, c]        - minibatch of visual inputs (images or sampled video frames)
# T[n, l]                - minibatch of interleaved text tokens with <image> / <video> markers
# Y[n, l]                - next-token targets for language modeling

# 1) unlike CLIP / BLIP / BLIP-2, Flamingo keeps a frozen vision encoder
F = frozen_vision_encoder(V)                              #[n_v, m, d_v]

# 2) unlike CLIP, Flamingo does not project visual inputs into a shared cosine embedding space
#    instead, it compresses each visual input into a fixed number of media tokens
M = perceiver_resampler(F)                                #[n_v, n_m, d]

# 3) unlike BLIP / BLIP-2, Flamingo does not use ITC or ITM
#    it conditions a frozen causal LM on interleaved media via gated cross-attention
H = flamingo_lm.embed_text(T)                             #[n, l, d]

for block in flamingo_lm.blocks:
    H = block.self_attn(H)

    if block.has_gated_xattn:
        H = H + tanh(block.alpha_xattn) * masked_cross_attn(
            query=H,
            media_tokens=M,
            media_mask="each text position attends to its latest preceding visual input"
        )
        H = H + tanh(block.alpha_ffn) * block.adapter_ffn(H)

    H = block.ffn(H)

# 4) like BLIP language modeling and BLIP-2 stage-2 generation, Flamingo is trained with LM loss
logits = flamingo_lm.lm_head(H)                           #[n, l, vocab_size]
loss_lm = causal_cross_entropy(logits[:, :-1], Y[:, 1:])

# 5) unified training
loss = loss_lm

```



## BLIP-2 (2023)
用 Q-Former 做更高效的桥接，降低训练成本

BLIP-2（2023）很关键，它没有像 Flamingo 那样把 cross-attn 大量插进 LLM 里，而是先训练一个轻量 Q-Former：

BLIP-2 的重点则是：
- 冻结 image encoder
- 冻结 LLM
- 第一阶段只训练 Q-Former 学“该抽什么视觉信息”
- 第二阶段再把 Q-Former 输出接到 frozen LLM

它的代表性思想是：
- `充分复用已有基础模型`
- `最小化可训练参数`

所以从研究路线看，BLIP 更像 `pre-train a multimodal model`，  
BLIP-2 更像 `pre-train a multimodal interface to an LLM`。

它的思想是：

**不要让整个 LLM 到处 cross-attend 图像，而是先在前面做一个会“压缩和筛选视觉信息”的桥。**

```python
# frozen_image_encoder - CLIP / EVA-CLIP ViT
# QFormer             - trainable querying transformer
# frozen_LLM          - OPT / FlanT5
# I[n, h, w, c]       - minibatch of aligned images
# T[n, l]             - minibatch of aligned texts / targets
# Q0[N_q, d_q]        - learned query tokens
# W_q[d_q, d_e]       - learned proj of query to embed
# W_t[d_q, d_e]       - learned proj of text to embed
# W_p[d_q, d_llm]     - learned proj of query to LLM space
# t                   - learned temperature parameter

# 1) image features from a frozen vision encoder
V = frozen_image_encoder(I)                               #[n, m, d_v]

# 2) unlike BLIP, BLIP-2 first compresses image features into a small set of query tokens
Q = repeat(Q0, n)                                         #[n, N_q, d_q]
Z = QFormer.query_image(Q, V)                             #[n, N_q, d_q]

# -------------------------
# stage 1: Q-Former pretraining
# -------------------------

# 3) CLIP-like image-text contrastive learning (ITC)
T_u = QFormer.text_encoder(T)                             #[n, l, d_q]
I_e = l2_normalize(np.dot(Z, W_q), axis=2)                #[n, N_q, d_e]
T_e = l2_normalize(np.dot(cls_pool(T_u), W_t), axis=1)    #[n, d_e]

# each image-text similarity is the best-matching query-text pair
query_text_sims = np.einsum('nqd,md->nqm', I_e, T_e)      #[n, N_q, n]
logits = query_text_sims.max(axis=1) * np.exp(t)          #[n, n]

labels = np.arange(n)
loss_itc = 0.5 * (
    cross_entropy_loss(logits, labels, axis=0) +
    cross_entropy_loss(logits, labels, axis=1)
)

# 4) like BLIP, BLIP-2 also classifies matched vs. mismatched pairs (ITM)
pairs, y_match = build_itm_pairs(V, T, logits)
Q_itm = repeat(Q0, len(pairs.image_features))             #[n_itm, N_q, d_q]
Z_itm = QFormer.fusion(Q_itm, pairs.image_features, pairs.texts)
p_match = sigmoid(match_head(mean(Z_itm, axis=1)))
loss_itm = binary_cross_entropy(p_match, y_match)

# 5) unlike CLIP, BLIP-2 also learns image-grounded text generation (ITG / LM)
H_itg = QFormer.text_decoder(T[:, :-1], query_tokens=Q, encoder_hidden_states=V)
loss_itg = token_cross_entropy(H_itg, T[:, 1:])

# 6) stage-1 training objective
loss_stage1 = loss_itc + loss_itm + loss_itg

# -------------------------
# stage 2: bridge Q-Former to a frozen LLM
# -------------------------

# 7) project query tokens into the frozen LLM input space
Z = QFormer.query_image(Q, V)                             #[n, N_q, d_q]
P = np.dot(Z, W_p)                                        #[n, N_q, d_llm]

# 8) train the visual prefix with a frozen LLM
Y = frozen_LLM(prefix=P, text=T[:, :-1])
loss_stage2 = token_cross_entropy(Y, T[:, 1:])

```


## LLaVA
证明简单 projector + instruction tuning 也能做强 assistant


- 用预训练 CLIP ViT-L/14
- 接一个简单 projection matrix
- 再接 Vicuna
- 两阶段：先对齐 projector，再做视觉指令微调

- **stage 1**：caption-style alignment，只训 projector
- **stage 2**：multimodal SFT，用 GPT-4 合成的图文指令数据训练 projector + LLM


```python
# frozen_image_encoder - CLIP ViT-L/14
# projector            - trainable visual-to-LLM connector
# LLM                  - Vicuna
# I[n, h, w, c]        - minibatch of images
# C[n, l_c]            - brief captions for alignment stage
# Q[n, l_q]            - user instructions
# A[n, l_a]            - assistant answers

# 1) CLIP-like visual features, but no CLIP-style text encoder or similarity matrix, project把视觉特征投到 LLM 的词向量空间
V = frozen_image_encoder(I)                               #[n, m, d_v]
H_v = projector(V)                                        #[n, m, d_llm]

# stage 1: feature alignment (train projector only)
Q_brief = repeat("Describe the image concisely.", n)
seq_align = build_multimodal_prompt(H_v, Q_brief, C[:, :-1])
loss_align = token_cross_entropy(
    LLM(seq_align),
    targets=C[:, 1:],
    mask=assistant_tokens(seq_align)
) # 目标是子回归似然，与自回归任务一样。这一步可以理解成训练一个 compatible visual tokenizer。把图像按照语言格式tokenizer。

# stage 2: visual instruction tuning (train projector + LLM) 本质是SFT过程
dialog_seq = build_dialogue(
    system_prompt,
    H_v,
    Q,
    A[:, :-1],
)
logits = LLM(dialog_seq)

# unlike CLIP, supervision is next-token prediction on assistant answers
loss_inst = token_cross_entropy(
    logits,
    targets=shift_left(dialog_seq),
    mask=assistant_answer_tokens(dialog_seq)
)

# training is sequential, not joint:
# first optimize loss_align, then optimize loss_inst
```


## Qwen-VL

**Pipeline**

把 OpenCLIP 视觉底座、Qwen 语言模型、cross-attention 桥接、multilingual + grounding + OCR 训练整合成一个通用视觉语言助手


官方 repo 对它的描述很直接：

- LLM 初始化用 Qwen-7B
- 视觉编码器初始化用 OpenCLIP ViT-bigG
- 中间用一个随机初始化的 cross-attention layer 连接

这句话其实已经把它和 CLIP 的关系说明白了：

**Qwen-VL 不是丢掉 CLIP，而是把 CLIP/OpenCLIP 当成视觉底座，再用 cross-attention 把它接进 Qwen 语言模型。**

所以 Qwen-VL 的结构直观上是：

1. 图像先过 OpenCLIP ViT-bigG
2. 得到一串视觉特征
3. 语言模型在生成文本时，通过 cross-attention 读取这些视觉特征
4. 最终按自回归方式输出回答、框、引用片段等

这比 CLIP 多了一个非常关键的能力：

**文本 token 可以在生成过程中反复访问图像 token，而不是只拿一个静态 embedding。**