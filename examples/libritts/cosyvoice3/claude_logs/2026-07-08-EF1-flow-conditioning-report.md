# E-F1 终版报告:flow 侧噪音条件化 + 三方归因(2026-07-08)

> 设计:BEATs 768d → 零初始化 MLP(768→256→80) → 加到 `spks` 全局条件向量
> (与说话人同通路,DiT 每去噪步、每帧消费)。只训 flow 侧 adapter 0.22M,
> base flow 冻结(零初始化保证 none 条件逐位等于原版 flow)。
> 训练:GPU4-6 3 卡,100 epoch(~3min/ep,~5h),CFM CV loss 无趋势(0.565-0.587,
> 符合预期——该指标对 adapter 残差不敏感,成败以声学评测为准)。
> ckpt: exp/cosyvoice3_noise_flow/flow/epoch_99_whole.pt。
> 评测:eval_lombard_suite 同协议(A/B 各 100 文本 × 16 条件 × 4 音色)。
> 明细:eval_out/lombard_suite/{flowonly_ep99, lmflow_ep99}/report.md。

## 1. 三方归因总表(Δratio,A 集 / B 集)

| | V1 flow 单独¹ | V3 LM 单独(k4_ep98) | **V2 双侧(新最佳)** |
|---|---|---|---|
| rms_db | 0.21 / 0.25 | 0.36 / 0.54 | **0.56 / 0.84** |
| f0_mean | −0.05 / −0.13 | 0.46 / 0.75 | **0.50 / 0.91** |
| centroid | 0.07 / 0.12 | 0.32 / 0.90 | **0.39 / 0.99** |
| hf_ratio | 0.10 / 0.15 | 0.89 / 0.97 | 1.00 / 1.18² |
| dur | 0.00³ / 0.00 | 0.93 / −0.33 | 0.93 / −0.33 |
| Direction rms | — | 0.67 / 0.71 | **0.72 / 0.78** |
| CER(条件合成) | 0.029 / 0.071⁴ | 0.012 / 0.051 | **0.0075 / 0.034** |
| bad>20% | 0.050 / 0.108 | 0.013 / 0.074 | **0.001 / 0.029** |
| SIM gap | ≈0⁴ | +0.078 / +0.071 | +0.073 / +0.066 |

¹ V1 = LM 无条件 + flow 条件(token 跨条件复用)。
² B 集 hf 轻微过冲(1.18),听感确认前不视为问题。
³ V1 token 复用 → dur 恒等于 0,内建 sanity check 通过。
⁴ V1 的 CER/SIM 偏高/偏低是因为其 token 来自不稳定的 none 生成
  (base CER 0.051/0.086),flow 条件反而略微修复了它(0.029/0.071)。

## 2. 结论

1. **V2(LM K=4 + flow 条件)成为当前最佳配置**:B 集 muted Lombard 基本解决
   (rms 0.84 / f0 0.91 / centroid 0.99),A 集显著缓解(rms 0.36→0.56);
   方向命中率同步提升;**CER 不仅无损还降了**(A 0.012→0.0075,bad>20% 降到
   0.1%),SIM 持平。
2. **归因清晰**:能量(rms)上两条通路近似**线性可加**(A: 0.36+0.21≈0.56;
   B: 0.54+0.25≈0.84);F0 上 flow 单独无贡献(≈0)但与 LM 条件**协同**
   (B 0.75→0.91)——flow adapter 学到的是"放大 token 已携带的 Lombard 韵律的
   声学实现",不是凭空造 F0。这与架构直觉一致:F0 由 token(内容/韵律)与
   flow(实现)共同决定。
3. spks 通路注入 + 零初始化 + 冻结 base 的设计全部按预期工作:0.22M 参数、
   5 小时训练拿下之前最顽固的 rms/F0 幅度短板,且无内容/音色代价。

## 3. 工程记录

- 新增:cosyvoice/flow/flow_noise.py(CausalMaskedDiffWithDiTNoise)、
  conf/cosyvoice3_noise_flow.yaml、processor_noise.align_feat_to_token
  (修 offline token × online mel 的 1-2 帧长度错位,DiT concat 崩溃的根因)、
  run_noise_train.sh flow 变体、eval_lombard_suite synth 的
  --flow_config/--flow_ckpt/--flow_noise/--no_lm_noise 组合开关。
- 上游文件零改动;所有 base 权重冻结(LM/flow/hift/BEATs)。
- 坑:训练进程曾被 SIGTERM 连带终止(用户打断会话操作时),重启即可;
  flow 训练 CV loss 无信息量,勿用于选型(与 K=8 教训同源)。

## 4. 残余短板与下一步候选

- A 集 rms(0.56)/centroid(0.39)仍偏 muted;f0_std 两集均未学到;
  B 集 dur 方向仍错(继承自 LM 侧 token)。
- 候选:① flow 侧显式 level 通路或 mu 逐帧残差(E-F2);② LM 侧 K=4 +
  read 语料合并重训(文本域×2);③ noise_dropout 退火/条件对比正则;
  ④ hf 过冲与整体强度的听感校准(主观听测)。
