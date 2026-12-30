import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel


class MiniVLM(nn.Module):
    def __init__(
        self,
        vision_model_id: str = "google/siglip-base-patch16-224",
        llm_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
        freeze_vision: bool = True,
        freeze_llm: bool = True,  # Stage 1 对齐阶段冻结 LLM，只训 Projector
    ):
        super().__init__()
        # 1. 视觉编码器 (SigLIP-base: 224x224, patch=16 -> 14x14=196个patch, 维度768)
        self.vision_encoder = SiglipVisionModel.from_pretrained(vision_model_id)
        vision_dim = self.vision_encoder.config.hidden_size  # 768

        # 2. 语言模型 (Qwen2.5-0.5B: 隐藏层维度 896)
        self.llm = AutoModelForCausalLM.from_pretrained(llm_model_id)
        llm_dim = self.llm.config.hidden_size  # 896

        # 3. 连接器 Projector (经典 LLaVA 两层 MLP: 768 -> 896 -> 896)
        self.projector = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

        # 冻结权重控制
        if freeze_vision:
            for p in self.vision_encoder.parameters():
                p.requires_grad = False
        if freeze_llm:
            for p in self.llm.parameters():
                p.requires_grad = False

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        pixel_values: [B, 3, 224, 224]
        return:       [B, 196, 896]
        """
        # 冻结视觉编码器时用 no_grad 省显存
        with torch.no_grad():
            vision_outputs = self.vision_encoder(pixel_values=pixel_values)
            # 注意: SigLIP 没有 [CLS] token，last_hidden_state 全是有效 patch
            image_features = vision_outputs.last_hidden_state  # [B, 196, 768]

        # 映射到 LLM 语义空间
        image_embeds = self.projector(image_features)  # [B, 196, 896]
        return image_embeds

    def forward(
        self,
        pixel_values: torch.Tensor,    # [B, 3, 224, 224]
        input_ids: torch.Tensor,       # [B, L_text]
        attention_mask: torch.Tensor,  # [B, L_text]
        labels: torch.Tensor = None,   # [B, L_text] (Prompt和Pad位置已设为 -100)
    ):
        B = pixel_values.shape[0]
        device = pixel_values.device

        # Step 1: 提取并投影图像特征
        image_embeds = self.encode_image(pixel_values)  # [B, N_img, 896], N_img=196
        N_img = image_embeds.shape[1]

        # Step 2: 获取文本 Embedding
        text_embeds = self.llm.get_input_embeddings()(input_ids)  # [B, L_text, 896]

        # Step 3: 序列维度拼接 -> [图像 Token, 文本 Token]
        # 形状变化: [B, 196, 896] + [B, L_text, 896] -> [B, 196 + L_text, 896]
        inputs_embeds = torch.cat([image_embeds, text_embeds], dim=1)

        # Step 4: 同步拼接 Attention Mask (图像 Token 全部可见，设为 1)
        image_mask = torch.ones((B, N_img), dtype=attention_mask.dtype, device=device)
        full_attention_mask = torch.cat([image_mask, attention_mask], dim=1)  # [B, 196 + L_text]

        # Step 5: 同步拼接 Labels (图像 Token 不参与预测，全部设为 -100 忽略 Loss)
        full_labels = None
        if labels is not None:
            image_labels = torch.full((B, N_img), -100, dtype=labels.dtype, device=device)
            full_labels = torch.cat([image_labels, labels], dim=1)  # [B, 196 + L_text]

        # # Step 6: 送入 LLM 计算自回归 Loss (HuggingFace 内部会自动做 shift-by-1)
        # outputs = self.llm(
        #     inputs_embeds=inputs_embeds,
        #     attention_mask=full_attention_mask,
        #     labels=full_labels,
        # )
        # return outputs

        hidden_states = self.llm.get_decoder()(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
        ).last_hidden_state  # [B, L, 896]

        if full_labels is not None:
            # 1. 手动做 shift-by-1（用第 t 个位置预测第 t+1 个 token）
            shift_hidden = hidden_states[:, :-1, :]
            shift_labels = full_labels[:, 1:]

            # 2. 只挑出 label != -100 的有效回答位置，扔掉前面 200 多个无效位置
            valid_mask = shift_labels != -100
            valid_hidden = shift_hidden[valid_mask]   # [N_valid, 896]
            valid_labels = shift_labels[valid_mask]   # [N_valid]

            # 3. 只对有效位置过 15 万词表的 lm_head（显存和计算量直接砍掉 80%+）
            logits = self.llm.lm_head(valid_hidden)   # [N_valid, 151936]
            loss = nn.functional.cross_entropy(logits.float(), valid_labels)
            return type("Out", (), {"loss": loss})()

    @torch.no_grad()
    def generate(self, pixel_values, input_ids, attention_mask, max_new_tokens=50, use_cache=False):
        #get_input_embeddings获取模型内部的词嵌入层nn.Embedding
        text_embeds = self.llm.get_input_embeddings()(input_ids)# [B, text_token_count, embedding_dim]

        if pixel_values is not None:
            image_embeds = self.encode_image(pixel_values) #[B, img_token_count, embedding_dim]
            inputs_embeds = torch.cat([image_embeds, text_embeds], dim=1)
            # [B,img_token_count]
            image_mask = torch.ones(
                (pixel_values.shape[0], image_embeds.shape[1]),
                dtype=attention_mask.dtype,
                device=pixel_values.device,
            ) 
            # [B,img_token_count+text_token_count]  全为1
            full_attention_mask = torch.cat([image_mask, attention_mask], dim=1)
        else:
            # 纯文本模式：直接跳过视觉分支，退化为原生 LLM
            inputs_embeds = text_embeds
            full_attention_mask = attention_mask
        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            max_new_tokens=max_new_tokens,
            use_cache = use_cache
        )
        

    # 手动实现贪心解码，每次只取最大概率的token
    @torch.no_grad()
    def generate_my(self, pixel_values, input_ids, attention_mask, max_new_tokens=50):

        # 1. 获取文本 Embedding
        embedding_layer = self.llm.get_input_embeddings()
        text_embeds = embedding_layer(input_ids)

        if pixel_values is not None:
            # 2. 获取图像 Embedding
            image_embeds = self.encode_image(pixel_values)
            # 3. 拼接图像和文本
            inputs_embeds = torch.cat([image_embeds, text_embeds], dim=1)

            image_mask = attention_mask.new_ones(image_embeds.shape[:2])
            attention_mask = torch.cat([image_mask, attention_mask], dim=1)
        else:
            inputs_embeds=text_embeds

        generated_ids = []
        for _ in range(max_new_tokens):
            # 4. 前向传播
            outputs = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )
            #inputs_embeds: torch.Size([1, 232, 896]),outputs:torch.Size([1, 232, 151936])
            # 5. 只取最后一个位置的预测结果, [1, 151936]
            next_token_logits = outputs.logits[:, -1, :]

            # 6. 选择概率最大的 Token, [1,1]
            next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)
            generated_ids.append(next_token_id.item())

            # 7. 如果生成结束符，则停止
            if next_token_id.item() == self.llm.config.eos_token_id:
                break

            # 8. 将新生成的 Token 转换成 Embedding [1, 1, 896]
            next_embed = embedding_layer(next_token_id)

            # 9. 拼接到原始输入末尾
            inputs_embeds = torch.cat(
                [inputs_embeds, next_embed], dim=1
            )

            # 10. 同步更新 Attention Mask
            attention_mask = torch.cat(
                [attention_mask, torch.ones_like(next_token_id)], dim=1
            )

        return input_ids.new_tensor([generated_ids])  # [1, num_generated_tokens]

# ==================== 快速验证脚本 (模拟单步训练) ====================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    model = MiniVLM().to(device=device, dtype=dtype)

    # 1. 构造一条模拟的“提问 + 回答”样本，演示 Label Mask 逻辑
    prompt = "User: Describe this image.\nAssistant: "
    answer = "A cute cat sitting on a wooden table." + tokenizer.eos_token

    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    answer_ids = tokenizer(answer, add_special_tokens=False).input_ids

    # 拼接完整文本序列
    input_ids = torch.tensor([prompt_ids + answer_ids], device=device)  # [1, L_text]
    attention_mask = torch.ones_like(input_ids)

    # 核心：Prompt 部分全部设为 -100，只对 Answer 部分计算 CrossEntropyLoss
    labels = torch.tensor(
        [[-100] * len(prompt_ids) + answer_ids], device=device
    )

    # 2. 构造模拟图像 Tensor [1, 3, 224, 224]
    dummy_image = torch.randn(1, 3, 224, 224, device=device, dtype=dtype)

    # 3. 前向传播 + 反向传播验证
    outputs = model(
        pixel_values=dummy_image,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
    )
    print(f"Forward 成功! Loss: {outputs.loss.item():.4f}")

    outputs.loss.backward()
    # 验证只有 Projector 有梯度
    grad_norm = model.projector[0].weight.grad.norm().item()
    print(f"Backward 成功! Projector 第一层梯度范数: {grad_norm:.4f}")