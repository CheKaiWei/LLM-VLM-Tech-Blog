## 2020_DDPM

**Paper**
- DDPM / Denoising Diffusion Probabilistic Models (2020)

**Core**
- Purpose: 无条件 diffusion 图像生成器。
- Pipeline: DDPM 的核心思想是：先定义一个固定前向加噪过程，把干净图像逐步破坏成高斯噪声；再训练一个神经网络在任意时间步预测噪声，从而学习反向去噪生成链。
- Difference: 相对更早的 GAN / VAE / autoregressive 生成模型，DDPM 不再直接学习一次性生成映射，而是把生成拆成一条长的逐步去噪马尔可夫链。
- 注意，这里生成图大多是无条件diffusion

**Pseudocode**
```python
# x0[b, 3, h, w]   - clean training image
# xt[b, 3, h, w]   - noisy image at timestep t
# eps              - sampled Gaussian noise
# eps_hat          - predicted noise
# denoiser         - U-Net-like network with timestep embedding
# beta[1:T]        - variance schedule

# Step 1. Sample a timestep and noise the clean image
t = sample_uniform_t()
eps = randn_like(x0)
xt = sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * eps

# Step 2. Predict the injected noise
eps_hat = denoiser(xt, t)

# Step 3. Optimize the simplified diffusion objective
loss = mse_loss(eps_hat, eps)

# Step 4. Reverse diffusion sampling from pure Gaussian noise
xt = randn_like(x0)                          # this is x_T
for t in reversed(range(T)):
    eps_hat = denoiser(xt, t)
    xt = reverse_step(xt, eps_hat, t, beta, alpha_bar)
x_hat = xt                                   # final x_0 sample
```


## 2021_DALLE

**Paper**
- DALL·E (2021): Zero-Shot Text-to-Image Generation

**Core**
- Purpose: 零样本文生图自回归生成器。
- Pipeline: DALL·E 的核心思想是：先把图像压成离散 visual tokens，再把文本 token 和图像 token 拼成同一个序列，用一个大 Transformer 做联合自回归建模。
- Difference: 相对更早依赖专用结构先验或额外标注的文生图方法，DALL·E 首次把图像离散化并统一成大模型自回归序列建模问题。

**Pseudocode**
```python
# c                - raw text prompt / caption
# c_tok[b, n_txt]  - tokenized text sequence
# x0[b, h, w, 3]   - clean training image
# z0[b, n_img]     - discrete image-token sequence
# s[b, n_txt+n_img]- joint text-image sequence
# ar_transformer - autoregressive prior over s

# Step 1. Convert the clean image into discrete image tokens
z0 = dvae_encoder(x0)                         # [n_img]

# Step 2. Tokenize the text and build one joint sequence
c_tok = text_tokenizer(c)                     # [n_txt]
s = concat(c_tok, z0)                         # [n_txt + n_img]

# Step 3. Standard causal next-token prediction over the joint sequence
logits = ar_transformer(s[:-1])               # [n_txt + n_img - 1, vocab_size]
loss = causal_cross_entropy(logits, s[1:])

# Step 4. Sample image tokens conditioned on the text prefix
c_tok = text_tokenizer(c)
z_hat = autoregressive_sample(
    ar_transformer,
    prefix=c_tok,
    steps=n_img
)
x_hat = dvae_decoder(z_hat)
```


## 2021_DiffusionBeatGANs

**Paper**
- Diffusion Models Beat GANs on Image Synthesis (2021)

**Core**
- Purpose: 高保真扩散图像生成器，用 diffusion 正式超过 GAN。
- Pipeline: 这篇工作的核心思想是：前向不断给图像加噪，反向训练一个网络预测噪声并逐步去噪；在条件生成里，再通过 classifier guidance 把采样推向目标类别。
- Difference: 相对 DALL·E 的离散 token 自回归生成，这里改成连续空间里的多步去噪生成，核心目标从序列建模转向高保真图像恢复。

对比原来的diffusion：
1. **更强的模型与训练配置**
    - 更大的 U-Net
    - 更合理的架构细节
    - 更强的训练规模
2. **改进的 diffusion parameterization / variance learning**
    - 很多基础其实接在 Improved DDPM 路线之后
    - 不是只用最原始的 DDPM 配方
3. **classifier guidance**
    - 用分类器梯度把采样往目标类别推
    - 显著提高 conditional generation 的保真度
    - 本质上是“采样时引导”，不是 diffusion 训练目标本身

**Pseudocode**
```python
# c[b]             - optional class condition
# x0[b, 3, h, w]   - clean training image
# xt[b, 3, h, w]   - noisy image at timestep t
# eps            - sampled Gaussian noise
# eps_hat        - predicted noise
# eps_model      - diffusion denoiser
# cls_model      - classifier used only for guided sampling

# Step 1. Sample a timestep and noise the clean image
t = sample_uniform_t()
eps = randn_like(x0)
xt = sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * eps

# Step 2. Predict the noise from the noisy image
eps_hat = eps_model(xt, t, c)

# Step 3. Optimize the diffusion objective
loss_simple = mse_loss(eps_hat, eps)
loss_var = variance_term_if_learned(xt, t, c)
loss = loss_simple + lambda_var * loss_var

# train cls model using noise image
t = sample_uniform_t()
eps = randn_like(x0)
xt = sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * eps

logits = cls_model(xt, t)
loss_cls = cross_entropy(logits, c)
update(cls_model)


# Step 4. Reverse diffusion sampling with optional classifier guidance
xt = randn_like(x0)
for t in reversed(range(T)):
    eps_hat = eps_model(xt, t, c=None)
    if use_classifier_guidance:
        g = grad_x(log_prob(cls_model(xt, t), c))
        xt = guided_reverse_step(xt, eps_hat, g, t, scale=s)
    else:
        xt = reverse_step(xt, eps_hat, t)
x_hat = xt
```



它需要训练一个**专门的 noisy classifier**，输入不是干净图，而是：

\[ x_t, t \]

因为采样过程中的每一步图像都是带噪的。  
如果 classifier 只会认干净图，它没法给中间噪声状态提供有效梯度。

所以更准确地说：

- **要训练 classifier**
- **不用重新训练 denoiser 的目标**
- **guidance 本身不是一个新的 diffusion loss**


## 2021_GLIDE

**Paper**
- GLIDE (2021/2022): Text-Guided Diffusion

**Core**
- Purpose: 文本条件扩散文生图与图像编辑器。
- Pipeline: GLIDE 的核心思想是：保留 diffusion 的逐步去噪框架，但把文本表示作为条件输入，同时用 classifier-free guidance 强化 prompt 对齐。
- Difference: 相对上一代以类别条件为主的 diffusion，GLIDE 把条件扩展到自由文本，并把 guidance 内生化到 conditional / unconditional 去噪差值里。

**Pseudocode**
```python
# c                - raw text prompt
# h                - encoded text condition
# x0[b, 3, h, w]   - clean training image
# xt[b, 3, h, w]   - noisy image at timestep t
# eps              - sampled Gaussian noise
# eps_hat          - predicted noise
# diffusion_model  - text-conditional denoiser

# Step 1. Encode the text condition
h = text_encoder(c)

# Step 2. Noise the clean image at a random timestep
t = sample_uniform_t()
eps = randn_like(x0)
xt = sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * eps

# Step 3. Train conditional and unconditional denoising in one model
h_drop = NULL if bernoulli(p_uncond) else h
eps_hat = diffusion_model(xt, t, h_drop)
loss = mse_loss(eps_hat, eps)




# Step 4. Sample with classifier-free guidance
xt = randn_like(x0)
for t in reversed(range(T)):
    eps_cond = diffusion_model(xt, t, h)
    eps_uncond = diffusion_model(xt, t, NULL)
    eps_hat = eps_uncond + w * (eps_cond - eps_uncond)
    xt = reverse_step(xt, eps_hat, t)
x_hat = xt
```

## 2022_LDM

**Paper**
- Latent Diffusion Models (2022): High-Resolution Image Synthesis with Latent Diffusion Models

**Core**
- Purpose: 高效 latent-space diffusion 文生图生成器。
- Pipeline: LDM 的核心思想是：先把像素压到信息足够保真的 latent 空间，再只在 latent 上做 diffusion，并通过 cross-attention 接收文本条件。
- Difference: 相对 Imagen 在像素级级联 diffusion 上追求质量上限，LDM 把扩散过程搬到 latent 空间，核心目标是显著降低训练和采样成本。

**Pseudocode**
```python
# c                    - raw text prompt
# h                    - encoded text condition
# x0[b, 3, h, w]       - clean training image
# z0[b, c_z, h_z, w_z] - clean latent
# zt               - noisy latent at timestep t
# eps / eps_hat    - latent noise / predicted latent noise

# Step 1. Encode the clean image into latent space
z0 = encoder(x0)                            # [b, c_z, h_z, w_z]
h = text_encoder(c)                         # [b, l, d]

# Step 2. Noise the latent instead of the pixel image
t = sample_uniform_t()
eps = randn_like(z0)
zt = sqrt(alpha_bar[t]) * z0 + sqrt(1 - alpha_bar[t]) * eps

# Step 3. Predict latent noise with text conditioning
eps_hat = latent_unet(zt, t, h)             # cross-attends to text
loss = mse_loss(eps_hat, eps)

# Step 4. Reverse diffuse in latent space and decode to pixels
zt = randn_like(z0)
for t in reversed(range(T)):
    eps_hat = latent_unet(zt, t, h)
    zt = reverse_step(zt, eps_hat, t)
x_hat = decoder(zt)
```




## 2022_DALLE2_CLIPLatents

**Paper**
- DALL·E 2 (2022): Hierarchical Text-Conditional Image Generation with CLIP Latents

**Core**
- Purpose: 通过 CLIP 语义中间层做分层文生图生成器。
- Pipeline: DALL·E 2 的核心思想是：不直接从文本映射到像素，而是先从文本生成 CLIP image embedding，再从这个 embedding 解码出图像。
- Difference: 相对 GLIDE 直接从文本条件生成像素图像，DALL·E 2 引入了显式的 CLIP 语义中间层，先生成语义表示再生成图像。


**因此你可以这样记：**

- DiffusionBeatGANs：diffusion model + external classifier guidance
- GLIDE：one text-conditioned diffusion model + classifier-free guidance


**Pseudocode**
```python
# c                  - raw text prompt
# h                  - CLIP text embedding
# x0[b, 3, h, w]     - clean training image
# z0[b, d]           - clean CLIP image embedding
# zt[b, d]           - noisy CLIP image embedding
# xt[b, 3, h, w]     - noisy image
# eps / eps_hat      - diffusion noise / predicted noise

# Step 1. Build CLIP semantic targets with frozen encoders
h = clip_text_encoder(c)                      # [b, d]
z0 = clip_image_encoder(x0)                  # [b, d]

# Step 2. Train the latent prior p(z0 | h)
t = sample_uniform_t()
eps = randn_like(z0)
zt = sqrt(alpha_bar[t]) * z0 + sqrt(1 - alpha_bar[t]) * eps
eps_hat = prior_model(zt, t, h)
loss_prior = mse_loss(eps_hat, eps)

# Step 3. Train the image decoder p(x0 | z0, h)
t = sample_uniform_t()
eps = randn_like(x0)
xt = sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * eps
eps_hat = decoder_model(xt, t, z0, h)
loss_decoder = mse_loss(eps_hat, eps)

# Step 4. Sample text -> CLIP image embedding -> image
h = clip_text_encoder(c)
z_hat = sample_diffusion_prior(prior_model, cond=h)
x_hat = sample_diffusion_decoder(decoder_model, cond=(z_hat, h))
```

## 2023_DiT

**Paper**
- DiT (2023): Scalable Diffusion Models with Transformers

**Core**
- Purpose: 用 Transformer backbone 做可扩展 diffusion 的图像生成器。
- Pipeline: DiT 的核心思想是：保留 latent diffusion 的训练目标，但把 U-Net backbone 换成处理 latent patches 的 Transformer，并利用其更好的 scaling 性质。
- Difference: 相对 Parti 继续沿用自回归生成，DiT 回到 diffusion 主线，但把 backbone 从 U-Net 系推进到 Transformer 系。

**Pseudocode**
```python
# c[b]                 - optional class condition
# x0[b, 3, h, w]       - clean training image
# z0[b, c_z, h_z, w_z] - clean latent map
# zt               - noisy latent map at timestep t
# eps / eps_hat    - latent noise / predicted latent noise

# Step 1. Encode the clean image into latent space
z0 = vae_encoder(x0)                        # [b, c_z, h_z, w_z]

# Step 2. Noise the latent
t = sample_uniform_t()
eps = randn_like(z0)
zt = sqrt(alpha_bar[t]) * z0 + sqrt(1 - alpha_bar[t]) * eps

# Step 3. Patchify the latent and denoise with a Transformer
u = patchify(zt)                            # [b, n_patch, d]
eps_hat = dit_model(u, t, c)                # predicts latent noise / patch residual
loss = mse_loss(eps_hat, patchify(eps))

# Step 4. Reverse diffuse in latent space
zt = randn_like(z0)
for t in reversed(range(T)):
    u = patchify(zt)
    eps_hat = dit_model(u, t, c)
    zt = reverse_step(zt, unpatchify(eps_hat), t)
x_hat = vae_decoder(zt)
```