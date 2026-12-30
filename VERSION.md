# Version

| Date | Content |
|------|------|
| 2026-05-10 | Init |
| 2026-05-12 | Init 3rd_party |
| 2026-08-15 | add token encode |
| 2026-08-15 | add token decode |
| 2026-09-08 | add minja |
| 2026-09-16 | load model; layers 0.1 |
| 2026-09-18 | load qwen3 model |
| 2026-09-21 | add embd &amp; input layer norm &amp; self attn |
| 2026-09-22 | add decoder layer |
| 2026-09-22 | add rotary embedding |
| 2026-09-22 | add attention_mask &amp; model |
| 2026-09-22 | add lm_head |
| 2026-09-23 | add runner |
| 2026-09-28 | add kv cache |
| 2026-09-29 | libtorch openblas =&gt; intel mkl, performance exceeds transformers(eager) |
| 2026-09-30 | use gpu |
| 2026-10-08 | use gpu half |
| 2026-10-14 | support 910b |
| 2026-10-21 | 支持多个模型文件; 修改评测方法为teacher force, 以便处理翻转下的评测 |
| 2026-10-21 | 增加warmup，decode拿掉了logits回cpu做eval，修复之前ttft没有sync导致的计算不准的问题 |
| 2026-10-22 | 大幅加快Qwen3ForCausalLM的构造速度 |
| 2026-11-10 | 部分融合操作 |
| 2026-11-11 | 融合: 当前层mlp和下层input_layernorm |
| 2026-11-11 | 融合: qkv融合的拷贝 |
| 2026-11-23 | kv形状固定 |
| 2026-11-23 | rope取消cpu-&gt;npu搬运 |
| 2026-11-24 | decode支持graph |
| 2026-11-24 | 增加model runner |
| 2026-11-25 | 增加model engine和服务 |
| 2026-11-26 | 增加profile |
| 2026-11-27 | scatter_优化为npu_scatter_nd_update_ |
| 2026-11-30 | qwen3计算层增加batch>1支持(等长) |
| 2026-12-01 | batch>1支持不等长(padding,eager) |
| 2026-12-01 | 网络请求改为异步返回 |
| 2026-12-01 | 增加性能日志 |
| 2026-12-01 | 修复"cann 9.0.0反复开启profiling后core"的问题 |
| 2026-12-02 | runner/engine支持batch>1合并(eager,调度不均衡:8并发执行,Run/Wait交替等待) |
| 2026-12-02 | batch>1支持graph |
| 2026-12-02 | 拆分单元测试范围 |
| 2026-12-03 | engine中prompt->ids改为submit时执行 |
| 2026-12-03 | tokenizer的槽位支持动态设置 |
| 2026-12-04 | continuous batching V1: prefill/decode分队列执行,先对新请求执行prefill(max_batch_size不够就排队),再对活跃请求执行decode |
| 2026-12-07 | model_utils基础类支持按rank分配module |
| 2026-12-08 | mlp支持tp(仅基础组件,多线程模式) |
| 2026-12-08 | attention支持tp 0.1(仅基础组件,多线程模式,不支持kv cache,batch=1) |
| 2026-12-08 | attention支持tp 0.2(仅基础组件,多线程模式,不支持kv cache) |
| 2026-12-09 | attention支持tp 0.3(仅基础组件,多线程模式,mlp+attention+kv cache) |
| 2026-12-09 | tp服务0.1(不支持graph和profile) |
| 2026-12-10 | tp服务0.2(支持profile(含hccl)) |
| 2026-12-10 | tp服务0.3(加载模型时仅加载一次,预热) |
| 2026-12-10 | tp服务0.4(多线程读取模型,单线程加载) |
| 2026-12-11 | tp服务0.5(支持graph) |
| 2026-12-11 | tp服务0.6(argmax放到graph中,仅rank 0返回并复制token) |
| 2026-12-14 | 将qwen3支持抽象为统一接口,便于支持其他模型 |
| 2026-12-14 | Tokenizer支持qwen3.8 |
| 2026-12-16 | Qwen3.8-27B: emb, input_layernorm/gdn(layer0) |
|            | 支持hip版torch |
|            | 支持mac版torch(cpu) |
| 2026-12-16 | qwen3.8: self attn(layer0) |
| 2026-12-16 | qwen3.8: mlp+layer(layer0/3) |
| 2026-12-17 | qwen3.8: rotary embedding |
| 2026-12-17 | qwen3.8: attention mask |
| 2026-12-18 | qwen3.8: model + lm |
| 2026-12-18 | qwen3.8: lm_head last logits |
| 2026-12-18 | qwen3.8: self attn增加kv cache |
| 2026-12-19 | qwen3.8: gdn增加conv state |
|            | 支持ppu(SAIL) |
| 2026-12-19 | qwen3.8: gdn增加recurrent state |
| 2026-12-21 | qwen3.8: gdn增量支持layer/model/lm |
| 2026-12-21 | qwen3.8: 增加runner(无graph/batch) |
| 2026-12-22 | qwen3.8: 支持batch |
| 2026-12-22 | qwen3.8: 支持graph |
|            | qwen3.8: MLP Gate/Up 融合 |
|            | qwen3.8: self attn QKV 融合 |
|            | qwen3.8: rms融合 |
| 2026-12-22 | qwen3.8: gdn算子替换 |
| 2026-12-23 | qwen3.8: 使用FA |
| 2026-12-23 | qwen3.8: GDN RMSNormGated融合 |
| 2026-12-23 | qwen3.8: GDN QKVZ投影融合 |
| 2026-12-23 | qwen3.8: MLP SiLUAndMul融合 |
| 2026-12-23 | qwen3.8: GDN CausalConv1d 融合 |
| 2026-12-23 | qwen3.8: 使用DeepGEMM(ppu) |
| 2026-12-23 | qwen3.8: Add+RMSNorm融合 |
| 2026-12-23 | qwen3.8: qk norm+rope+gate+kv融合 |
| 2026-12-24 | qwen3.8: gdn a/b融合 |
| 2026-12-24 | qwen3.8: hipBLASLt gemm(amd) |
| 2026-12-25 | qwen3.8: qkvzab融合(ppu) |
| 2026-12-25 | qwen3.8: Add+RMSNorm改为__restrict__(ppu) |
| 2026-12-25 | 输出返回不在推理线程中执行 |
| 2026-12-30 | Qwen3.6-35B-A3B: 加载+router |
